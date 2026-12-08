"""The two classifiers, Qwen3.5-0.8B and Qwen3.5-4B, and how to load them.

Both come from one family. They share the tokenizer, the chat template, the layer layout and
the post-training recipe, so a score difference between them comes from size. Each layer group
has 3 Gated DeltaNet (linear attention) layers and then 1 full-attention layer. The checkpoints
also hold a vision encoder and a multi-token-prediction head. `AutoModelForCausalLM` loads the
text model only and skips those weights.

The 0.8B model answers without thinking by default, but the 4B model thinks by default.
`enable_thinking=False` makes both answer directly; the prompt then ends with an empty
`<think></think>` block.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from ntl_llm.labels import LABELS, LETTERS

# LoRA target sets. Module names come from transformers' modeling_qwen3_5.py.
FULL_ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")  # only every 4th layer has these
DELTANET = ("in_proj_qkv", "in_proj_z", "out_proj")  # the other 3 of every 4 layers
MLP = ("gate_proj", "up_proj", "down_proj")
LORA_TARGETS = {
    # The course tutorial's choice. On Qwen3.5 it adapts the token mixing of 6 of 24 layers.
    "full-attention": FULL_ATTENTION,
    "attention": FULL_ATTENTION + DELTANET,  # the token mixing of every layer
    "all": FULL_ATTENTION + DELTANET + MLP,
}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo: str
    revision: str  # pinned Hugging Face commit, for reproducibility
    language_model_parameters: str  # without the vision encoder and the MTP head
    template_kwargs: tuple[tuple[str, object], ...] = (("enable_thinking", False),)


MODELS = {
    spec.key: spec
    for spec in (
        ModelSpec(
            "qwen3.5-0.8b", "Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17", "0.75B"
        ),
        ModelSpec(
            "qwen3.5-4b", "Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", "4.21B"
        ),
    )
}


def model_spec(key: str) -> ModelSpec:
    if key not in MODELS:
        raise ValueError(f"Unknown model {key!r}. Use one of {sorted(MODELS)}.")
    return MODELS[key]


def resolve_dtype(name: str, device: str) -> torch.dtype:
    if name == "auto":
        return torch.bfloat16 if device.startswith("cuda") else torch.float32
    return {"bfloat16": torch.bfloat16, "float32": torch.float32}[name]


def load_tokenizer(spec: ModelSpec) -> PreTrainedTokenizerBase:
    tokenizer = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(
    spec: ModelSpec,
    device: str,
    dtype: torch.dtype,
    adapter: Path | None = None,
    *,
    classification: bool = False,
) -> torch.nn.Module:
    model = AutoModelForCausalLM.from_pretrained(spec.repo, revision=spec.revision, dtype=dtype)
    if classification:
        model.classification_head = torch.nn.Linear(
            model.config.get_text_config().hidden_size, len(LABELS)
        )
    model.to(device)
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    return model.eval()


def base_model(model: torch.nn.Module) -> torch.nn.Module:
    """The transformers model under a PEFT wrapper. LoRA layers stay inside its modules."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def prompt_ids(
    tokenizer: PreTrainedTokenizerBase, spec: ModelSpec, messages: list[dict[str, str]]
) -> list[int]:
    """Token IDs of the chat, up to and including the start of the assistant's answer."""
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **dict(spec.template_kwargs)
    )
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def answer_token_ids(tokenizer: PreTrainedTokenizerBase) -> list[int]:
    """The token of each bare answer letter, A to R: the fine-tuning targets."""
    return [ids[0] for ids in letter_token_ids(tokenizer)]


def letter_token_ids(
    tokenizer: PreTrainedTokenizerBase, letters: tuple[str, ...] = LETTERS
) -> list[list[int]]:
    """For each label, the token IDs that start its answer: the bare letter first.

    Each letter is one token, and so are " A" and "(A" in the Qwen vocabulary, for all 18
    letters. The options are listed as "(A) name", and Qwen3.5-0.8B puts about 45% of its
    next-token probability on "(A"-style tokens. We add the probability of all three forms,
    so an answer in the option format is not counted as choosing nothing.
    """
    options = []
    for letter in letters:
        ids = []
        for variant in (letter, f" {letter}", f"({letter}"):
            tokens = tokenizer.encode(variant, add_special_tokens=False)
            if len(tokens) == 1 and tokens[0] not in ids:
                ids.append(tokens[0])
            elif variant == letter:
                raise ValueError(f"The answer letter {letter!r} is not a single token.")
        if len(ids) != 3:
            raise ValueError(f"Expected 3 single-token forms of {letter!r}, found {len(ids)}.")
        options.append(ids)
    flat = [token for ids in options for token in ids]
    if len(flat) != len(set(flat)):
        raise ValueError("Two answer letters share a token.")
    return options
