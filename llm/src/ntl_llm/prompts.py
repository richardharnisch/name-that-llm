"""Turn a passage into chat messages for the classifier.

Two framings:
- `letter`: a multiple-choice question. The options are (A) to (R), and the answer is one
  letter. We read the probability of each letter from one forward pass, so every passage gets
  a full probability distribution over the 18 labels and no answer is unparseable.
- `name`: the model writes the label name, and we parse the text. This is the
  "generate the label" framing. Answers that name no single label count as wrong.

Demonstrations come from the training part of the fold only, so the passage to classify and
its prompt never appear among them.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ntl_llm.labels import LABEL_IDS, LABELS, LETTERS

INSTRUCTIONS = {
    "minimal": "Which language model wrote the passage?\n\n{options}\n\n{rule}",
    "basic": (
        "You will read a passage that a large language model wrote. "
        "Decide which model wrote it.\n\nThe options are:\n{options}\n\n{rule}"
    ),
    "detailed": (
        "You are an expert in the writing styles of large language models. You will read a "
        "passage of 40 to 250 words that one of the models below wrote in answer to a short "
        "writing prompt. All models answered the same prompts, so the topic tells you almost "
        "nothing. Use the style instead: punctuation (for example em dashes, and curly or "
        "straight quotes), sentence length and rhythm, word choice, and how the passage "
        "starts and ends.\n\nThe models come from six families: Claude (Anthropic), Gemini "
        "(Google), GLM (Zhipu AI), GPT (OpenAI), Kimi (Moonshot AI) and Qwen (Alibaba).\n\n"
        "The options are:\n{options}\n\n{rule}"
    ),
}
FRAMINGS = ("letter", "name")
DEMO_ORDERS = ("grouped", "shuffled")
DEMO_FORMATS = ("turns", "inline")
RULES = {
    "letter": "Answer with the letter of one option (A to R) and nothing else.",
    "name": "Answer with the exact name of one option and nothing else.",
}


@dataclass(frozen=True)
class PromptConfig:
    instruction: str = "basic"
    framing: str = "letter"
    shots: int = 0  # Demonstrations for each label; 0 is zero-shot.
    demo_order: str = "grouped"  # "grouped": label order A to R; "shuffled": random order.
    demo_format: str = "turns"  # "turns": one user/assistant turn pair for each demonstration.
    demo_seed: int = 0  # Selects which training passages become demonstrations.
    nested_shots: bool = False

    def __post_init__(self):
        if self.instruction not in INSTRUCTIONS:
            raise ValueError(
                f"Unknown instruction {self.instruction!r}: use {sorted(INSTRUCTIONS)}"
            )
        if self.framing not in FRAMINGS:
            raise ValueError(f"Unknown framing {self.framing!r}: use {FRAMINGS}")
        if self.demo_order not in DEMO_ORDERS or self.demo_format not in DEMO_FORMATS:
            raise ValueError(f"Use demo_order in {DEMO_ORDERS} and demo_format in {DEMO_FORMATS}.")
        if self.shots < 0:
            raise ValueError("shots must not be negative.")


def answer(label: str, framing: str) -> str:
    return LETTERS[LABEL_IDS[label]] if framing == "letter" else label


def system_prompt(config: PromptConfig) -> str:
    if config.framing == "letter":
        pairs = zip(LETTERS, LABELS, strict=True)
        options = "\n".join(f"({letter}) {label}" for letter, label in pairs)
    else:
        options = "\n".join(f"- {label}" for label in LABELS)
    return INSTRUCTIONS[config.instruction].format(options=options, rule=RULES[config.framing])


def user_turn(text: str) -> str:
    return f"Passage:\n{text}\n\nAnswer:"


def select_demonstrations(train: pd.DataFrame, config: PromptConfig) -> pd.DataFrame:
    """Draw `shots` training passages for each label, in the configured order."""
    if config.shots == 0:
        return train.iloc[:0]
    rng = np.random.default_rng(config.demo_seed)
    parts = []
    for label in LABELS:
        rows = train[train["model"] == label].sort_values("id")
        if len(rows) < config.shots:
            raise ValueError(f"{label} has only {len(rows)} training passages.")
        if config.nested_shots:
            # Shuffle once per label. Each shot count takes a prefix of that same order.
            indices = rng.permutation(len(rows))[:config.shots]
        else:
            indices = np.sort(rng.choice(len(rows), config.shots, replace=False))
        parts.append(rows.iloc[indices])
    demos = pd.concat(parts, ignore_index=True)
    if config.demo_order == "shuffled":
        demos = demos.iloc[rng.permutation(len(demos))].reset_index(drop=True)
    return demos


def messages(text: str, config: PromptConfig, demos: pd.DataFrame) -> list[dict[str, str]]:
    system = system_prompt(config)
    turns: list[dict[str, str]] = []
    if len(demos) and config.demo_format == "inline":
        examples = "\n\n".join(
            f"{user_turn(row.text)} {answer(row.model, config.framing)}"
            for row in demos.itertuples()
        )
        system += f"\n\nHere are examples with their correct answers:\n\n{examples}"
    elif len(demos):
        for row in demos.itertuples():
            turns.append({"role": "user", "content": user_turn(row.text)})
            turns.append({"role": "assistant", "content": answer(row.model, config.framing)})
    return [
        {"role": "system", "content": system},
        *turns,
        {"role": "user", "content": user_turn(text)},
    ]
