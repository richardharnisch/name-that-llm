"""The 18 labels, in the order of `name_that_llm.utils.data.LABELS`.

This component has its own environment, so it cannot import the Part 1 package. Keep this
tuple identical to the Part 1 tuple: the column order of saved log-probabilities and the
label indices depend on it. `ntl_llm.data.load_folds` checks the label set at load time.
"""

import re

LABELS = (
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max",
)
LABEL_IDS = {label: index for index, label in enumerate(LABELS)}
# One answer letter for each label, in label order: A = claude-fable-5, ..., R = qwen3.8-max.
LETTERS = tuple("ABCDEFGHIJKLMNOPQR")
INVALID = "invalid"  # The prediction when a generated answer names no single label.


def family(label: str) -> str:
    """The model family: claude, gemini, glm, gpt, kimi or qwen."""
    return re.match(r"[a-z]+", label).group()
