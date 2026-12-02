"""Text perturbations for the third stress test.

`typography` removes surface marks that differ strongly between model families: em dashes
(in 63-82% of the Claude, GLM and Kimi passages, but 8-29% of the Gemini, GPT and Qwen
passages), curly quotes (absent from Claude and GLM passages) and Markdown emphasis. A text
editor, a web form or a person who wants to hide the source can make these changes without
changing the content. `truncate-N` keeps the first N words, as in a short quoted snippet.
"""

import re
from collections.abc import Callable

TYPOGRAPHY = str.maketrans(
    {
        "—": " - ",  # em dash
        "–": "-",  # en dash
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "…": "...",
        " ": " ",
    }
)
# *word*, **word**, _word_ and __word__, but not 2*3*4 or snake_case.
EMPHASIS = re.compile(r"(?<![\w*])(\*\*|\*|__|_)(?=\S)(.+?)(?<=\S)\1(?![\w*])")
SPACES = re.compile(r"[ \t]{2,}")


def scrub_typography(text: str) -> str:
    text = EMPHASIS.sub(r"\2", text.translate(TYPOGRAPHY))
    return SPACES.sub(" ", text).strip()


def truncate_words(text: str, n_words: int) -> str | None:
    """The first n_words words, or None if the passage is not longer than that."""
    words = text.split()
    return " ".join(words[:n_words]) if len(words) > n_words else None


PERTURBATIONS: dict[str, Callable[[str], str | None]] = {
    "typography": scrub_typography,
    "truncate-50": lambda text: truncate_words(text, 50),
    "truncate-25": lambda text: truncate_words(text, 25),
}
