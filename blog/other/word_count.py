"""Print the word count of the blog post.

Usage: python blog/other/word_count.py [path/to/post.md]

Not counted: the front matter, HTML comments, code blocks, Liquid tags,
image tags, link URLs, \cite{...} placeholders, and the AI use disclosure section (the course
excludes it from the limit). Headings and references are counted.
"""

import re
import sys
from pathlib import Path

DEFAULT_POST = (
    Path(__file__).resolve().parent.parent
    / "submission/_posts/2026/2026-12-11-group32.md"
)
EXCLUDED_SECTIONS = ("ai use disclosure",)


def clean(text):
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)  # front matter
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)  # HTML comments
    text = re.sub(r"```.*?```", "", text, flags=re.S)  # fenced code
    text = re.sub(r"\{%.*?%\}|\{\{.*?\}\}", "", text, flags=re.S)  # Liquid
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)  # images
    text = re.sub(r"<img[^>]*>", "", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)  # links -> text
    text = re.sub(r"<[^>]+>", "", text)  # other HTML tags
    text = re.sub(r"\\cite\{[^}]*\}", "", text)  # citation placeholders
    return text


def count_words(text):
    return len([w for w in text.split() if re.search(r"\w", w)])


def sections(text):
    """Split into (heading, body) pairs; text before the first heading comes first."""
    parts = re.split(r"^(#{1,6} .*)$", text, flags=re.M)
    result = [("", parts[0])]
    for i in range(1, len(parts), 2):
        heading = parts[i].lstrip("#").strip()
        result.append((heading, parts[i] + "\n" + parts[i + 1]))
    return result


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_POST
    text = clean(path.read_text(encoding="utf-8"))
    total = sum(
        count_words(body)
        for heading, body in sections(text)
        if not heading.lower().startswith(EXCLUDED_SECTIONS)
    )
    print(f"word count: {total}")


if __name__ == "__main__":
    main()
