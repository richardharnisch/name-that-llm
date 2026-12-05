"""Batched scoring and generation.

Scoring reads the next-token distribution at the end of each prompt. Sequences are padded on
the right, and the logits are read at each sequence's own last token. The layers are causal,
so padding after a sequence cannot change it. The output layer runs on these positions only;
a full [batch, length, vocabulary] logit tensor would need about 1 GB per passage.
"""

import re

import numpy as np
import torch
import torch.nn.functional as F
from transformers import GenerationConfig

from ntl_llm.labels import LABELS
from ntl_llm.models import base_model
from ntl_llm.sampling import SAMPLING_GRID, sampling_key


def length_batches(lengths: list[int], max_tokens: int, max_rows: int) -> list[np.ndarray]:
    """Group rows of similar length so that rows x longest length stays within max_tokens."""
    order = np.argsort(-np.asarray(lengths), kind="stable")
    batches, current = [], []
    for row in order:
        longest = lengths[current[0]] if current else lengths[row]
        if current and ((len(current) + 1) * longest > max_tokens or len(current) == max_rows):
            batches.append(np.asarray(current))
            current = []
        current.append(row)
    if current:
        batches.append(np.asarray(current))
    return batches


def pad(sequences: list[list[int]], pad_id: int, device: str, left: bool = False):
    longest = max(map(len, sequences))
    ids = torch.full((len(sequences), longest), pad_id, dtype=torch.long)
    mask = torch.zeros((len(sequences), longest), dtype=torch.long)
    for row, sequence in enumerate(sequences):
        span = slice(longest - len(sequence), longest) if left else slice(0, len(sequence))
        ids[row, span] = torch.tensor(sequence)
        mask[row, span] = 1
    return ids.to(device), mask.to(device)


def last_token_logits(
    model, sequences: list[list[int]], pad_id: int, device: str, *, classification: bool = False
) -> torch.Tensor:
    """Score the last unpadded hidden state with the class head or vocabulary head."""
    ids, mask = pad(sequences, pad_id, device)
    base = base_model(model)
    hidden = base.get_decoder()(input_ids=ids, attention_mask=mask, use_cache=False)[0]
    last = torch.tensor([len(s) - 1 for s in sequences], device=hidden.device)
    hidden = hidden[torch.arange(len(sequences), device=hidden.device), last]
    if classification:
        return base.classification_head(hidden.float()).float()
    logits = base.get_output_embeddings()(hidden).float()
    softcap = getattr(base.config, "final_logit_softcapping", None)
    return torch.tanh(logits / softcap) * softcap if softcap else logits


def nucleus(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    """Keep the smallest set of most probable tokens with total probability >= top_p."""
    if top_p >= 1:
        return probs
    sorted_probs, order = probs.sort(dim=-1, descending=True)
    keep = sorted_probs.cumsum(dim=-1) - sorted_probs < top_p
    kept = torch.zeros_like(probs).scatter(-1, order, sorted_probs * keep)
    return kept / kept.sum(dim=-1, keepdim=True)


def label_mass(probs: torch.Tensor, option_ids: list[list[int]]) -> torch.Tensor:
    return torch.stack([probs[:, ids].sum(dim=-1) for ids in option_ids], dim=-1)


@torch.no_grad()
def score_letters(
    model,
    sequences: list[list[int]],
    gold: np.ndarray,
    option_ids: list[list[int]],
    pad_id: int,
    device: str,
    max_tokens: int,
    max_rows: int,
) -> dict[str, np.ndarray]:
    """Score the 18 answer letters for each prompt.

    Returns, per row:
    - log_probs: log-probabilities of the 18 labels, renormalised over the letters;
    - option_mass: the share of the full next-token distribution on the 18 letters;
    - greedy: the label of the most probable token over the full vocabulary, -1 if that
      token is not an answer letter (what unconstrained greedy decoding would answer);
    - p_correct@<setting> and p_valid@<setting>: for each sampling setting, the exact
      probability that one sampled token is the correct letter, or any letter.
    """
    token_label = {token: label for label, ids in enumerate(option_ids) for token in ids}
    lengths = [len(s) for s in sequences]
    out = {
        "log_probs": np.zeros((len(sequences), len(option_ids)), dtype=np.float32),
        "option_mass": np.zeros(len(sequences), dtype=np.float32),
        "greedy": np.zeros(len(sequences), dtype=np.int64),
    }
    for t, p in SAMPLING_GRID:
        for kind in ("p_correct", "p_valid"):
            out[f"{kind}@{sampling_key(t, p)}"] = np.zeros(len(sequences), dtype=np.float32)
    for rows in length_batches(lengths, max_tokens, max_rows):
        logits = last_token_logits(model, [sequences[i] for i in rows], pad_id, device)
        log_probs = F.log_softmax(logits, dim=-1)
        option_logp = torch.stack(
            [torch.logsumexp(log_probs[:, ids], dim=-1) for ids in option_ids], dim=-1
        )
        total = torch.logsumexp(option_logp, dim=-1)
        out["log_probs"][rows] = (option_logp - total[:, None]).cpu().numpy()
        out["option_mass"][rows] = total.exp().cpu().numpy()
        out["greedy"][rows] = [token_label.get(t, -1) for t in logits.argmax(dim=-1).tolist()]
        targets = torch.as_tensor(gold[rows], device=logits.device)
        for t, p in SAMPLING_GRID:
            mass = label_mass(nucleus(torch.softmax(logits / t, dim=-1), p), option_ids)
            key = sampling_key(t, p)
            out[f"p_correct@{key}"][rows] = (
                mass.gather(1, targets[:, None]).squeeze(1).cpu().numpy()
            )
            out[f"p_valid@{key}"][rows] = mass.sum(dim=-1).cpu().numpy()
    return out


@torch.no_grad()
def score_classes(
    model, sequences: list[list[int]], pad_id: int, device: str, max_tokens: int, max_rows: int
) -> np.ndarray:
    """Return log-probabilities in the standard label order."""
    scores = np.empty((len(sequences), len(LABELS)), dtype=np.float32)
    for rows in length_batches(list(map(len, sequences)), max_tokens, max_rows):
        logits = last_token_logits(
            model, [sequences[i] for i in rows], pad_id, device, classification=True
        )
        scores[rows] = F.log_softmax(logits, dim=-1).cpu().numpy()
    return scores


@torch.no_grad()
def generate(
    model,
    tokenizer,
    sequences: list[list[int]],
    config: GenerationConfig,
    device: str,
    max_tokens: int,
    max_rows: int,
    seed: int,
) -> list[str]:
    """Generate an answer for each prompt (left padding, as `generate` needs)."""
    torch.manual_seed(seed)
    texts = [""] * len(sequences)
    for rows in length_batches([len(s) for s in sequences], max_tokens, max_rows):
        ids, mask = pad([sequences[i] for i in rows], tokenizer.pad_token_id, device, left=True)
        output = model.generate(input_ids=ids, attention_mask=mask, generation_config=config)
        decoded = tokenizer.batch_decode(output[:, ids.shape[1] :], skip_special_tokens=True)
        for row, text in zip(rows, decoded, strict=True):
            texts[row] = text
    return texts


_NAME_PATTERNS = [
    (index, re.compile(rf"(?<![\w.-]){re.escape(label)}(?![\w-]|\.\d)"))
    for index, label in enumerate(LABELS)
]


def parse_name(text: str) -> int:
    """The label index named in a generated answer, or -1 if no single label is named.

    "glm-5.3" inside "glm-5.3-flash" does not count as a mention of glm-5.3.
    """
    cleaned = text.strip().strip("`'\"*. ").lower()
    if cleaned in LABELS:
        return LABELS.index(cleaned)
    found = {index for index, pattern in _NAME_PATTERNS if pattern.search(text.lower())}
    return found.pop() if len(found) == 1 else -1
