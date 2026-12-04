"""Write one example of every prompt variant to examples/<name>.txt, for reading.

Every example classifies the same passage (the first validation passage of fold 0, by
claude-opus-4-6, so the answer is K), and every file holds only that one prompt, with
each chat message under its role (SYSTEM, USER, ASSISTANT). Few-shot variants use 2
shots so the order of the examples is easy to see.

Run from the project root: uv run python "prompt creation/write_examples.py"
"""

from pathlib import Path

import make_prompts

PASSAGE = "g002__claude-opus-4-6__a0"
OUTPUT = Path(__file__).resolve().parent / "examples"
VARIANTS = (
    ("zero-shot",),
    ("zero-shot-expert",),
    ("zero-shot-mcq",),
    ("zero-shot-reasoning",),
    ("agent-notes",),
    ("few-shot", "--order", "grouped", "--shots", "2"),
    ("few-shot", "--order", "interleaved", "--shots", "2"),
    ("few-shot", "--order", "random", "--shots", "2"),
    ("few-shot-xml", "--order", "interleaved", "--shots", "2"),
    ("few-shot-chat", "--order", "interleaved", "--shots", "2"),
    ("few-shot-named", "--order", "interleaved", "--shots", "2"),
    ("agent-notes-few-shot", "--order", "interleaved", "--shots", "2"),
    ("1star-shot", "--order", "grouped"),
    ("claude-prompt-1", "--shots", "1"),
    ("claude-prompt-2",),
    ("claude-prompt-3", "--shots", "2"),
)

if __name__ == "__main__":
    for variant in VARIANTS:
        make_prompts.main([*variant, "--passage", PASSAGE, "--txt", str(OUTPUT)])
