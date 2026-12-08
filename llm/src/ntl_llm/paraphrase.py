"""Paraphrase validation passages with DIPPER, and measure the paraphrases.

DIPPER (Krishna et al., 2023, https://arxiv.org/abs/2303.13408) is a T5-XXL model that rewrites
a window of sentences given the text before it. Its authors built it to test whether
paraphrasing hides AI-written text from detectors, which is close to our question. Note that a
paraphrase is partly DIPPER's text: when the label changes, the model may follow DIPPER's style,
so a lower consistency is the expected result, not only a weakness of the classifier.

The algorithm follows the authors' reference code (also in the course tutorial,
`nlp1-student/part3/utils/paraphrase.py`), with two changes: passages are processed in batches,
one sentence window at a time, and the model runs in bfloat16 (T5 v1.1 overflows in float16).
"""

import re

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoModelForSeq2SeqLM, AutoTokenizer

DIPPER = ("kalpeshk2011/dipper-paraphraser-xxl", "c1fbf7a958a2aab022e9e6f81f7a3139f9e6ee3c")
T5_TOKENIZER = ("google/t5-v1_1-xxl", "3db67ab1af984cf10548a73467f0e5bca2aaaeb2")
SIMILARITY_MODEL = (
    "sentence-transformers/all-mpnet-base-v2",
    "e8c3b32edf5434bc2275fc9bab85f82640a19130",
)
DIVERSITY_VALUES = (0, 20, 40, 60, 80, 100)
WORD = re.compile(r"[a-z0-9']+")


def sentences(text: str) -> list[str]:
    from nltk.tokenize import sent_tokenize

    try:
        return sent_tokenize(" ".join(text.split()))
    except LookupError as error:
        raise LookupError(
            "NLTK sentence data is missing. Run: uv run python -m nltk.downloader punkt_tab"
        ) from error


class Dipper:
    def __init__(self, device: str):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(T5_TOKENIZER[0], revision=T5_TOKENIZER[1])
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model = (
            AutoModelForSeq2SeqLM.from_pretrained(DIPPER[0], revision=DIPPER[1], dtype=dtype)
            .to(device)
            .eval()
        )

    @torch.no_grad()
    def paraphrase(
        self,
        texts: list[str],
        lex_diversity: int = 40,
        order_diversity: int = 20,
        sentence_window: int = 3,
        top_p: float = 0.75,
        max_new_tokens: int = 512,
        seed: int = 0,
    ) -> list[str]:
        """Rewrite each text window by window; each window sees the rewritten text before it."""
        if lex_diversity not in DIVERSITY_VALUES or order_diversity not in DIVERSITY_VALUES:
            raise ValueError(f"Diversity values must be one of {DIVERSITY_VALUES}.")
        torch.manual_seed(seed)
        codes = f"lexical = {100 - lex_diversity}, order = {100 - order_diversity}"
        windows = [
            [" ".join(s[i : i + sentence_window]) for i in range(0, len(s), sentence_window)]
            for s in map(sentences, texts)
        ]
        outputs = [""] * len(texts)
        for step in range(max(map(len, windows))):
            active = [i for i, w in enumerate(windows) if step < len(w)]
            inputs = [
                f"{codes} {outputs[i].strip()} <sent> {windows[i][step]} </sent>".replace("  ", " ")
                for i in active
            ]
            batch = self.tokenizer(inputs, return_tensors="pt", padding=True).to(self.device)
            generated = self.model.generate(
                **batch, do_sample=True, top_p=top_p, top_k=None, max_new_tokens=max_new_tokens
            )
            decoded = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
            for i, text in zip(active, decoded, strict=True):
                outputs[i] += " " + text.strip()
        return [" ".join(o.split()) for o in outputs]


def word_jaccard(a: str, b: str) -> float:
    x, y = set(WORD.findall(a.lower())), set(WORD.findall(b.lower()))
    return len(x & y) / len(x | y) if x | y else 1.0


@torch.no_grad()
def semantic_similarity(
    a: list[str], b: list[str], device: str, batch_size: int = 64
) -> np.ndarray:
    """Cosine similarity of mean-pooled all-mpnet-base-v2 embeddings (a sentence-BERT model)."""
    tokenizer = AutoTokenizer.from_pretrained(SIMILARITY_MODEL[0], revision=SIMILARITY_MODEL[1])
    model = (
        AutoModel.from_pretrained(SIMILARITY_MODEL[0], revision=SIMILARITY_MODEL[1])
        .to(device)
        .eval()
    )

    def embed(texts: list[str]) -> torch.Tensor:
        parts = []
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=384,
                return_tensors="pt",
            ).to(device)
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            parts.append(
                torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1)
            )
        return torch.cat(parts)

    return (embed(a) * embed(b)).sum(-1).float().cpu().numpy()


def quality(original: pd.Series, paraphrase: pd.Series, device: str) -> pd.DataFrame:
    words = original.str.split().str.len()
    para_words = paraphrase.str.split().str.len()
    return pd.DataFrame(
        {
            "words": words.to_numpy(),
            "paraphrase_words": para_words.to_numpy(),
            "length_ratio": (para_words / words).to_numpy(),
            "word_jaccard": [word_jaccard(a, b) for a, b in zip(original, paraphrase, strict=True)],
            "semantic_similarity": semantic_similarity(
                original.tolist(), paraphrase.tolist(), device
            ),
            "em_dash_before": original.str.contains("—").to_numpy(),
            "em_dash_after": paraphrase.str.contains("—").to_numpy(),
        }
    )
