"""Build chat prompts that ask an LLM which of the 18 models wrote a passage.

Zero-shot prompts (no example passages):

- ``zero-shot``: the assignment prompt.
- ``zero-shot-expert``: a forensic-linguist instruction that names the style cues to
  compare, the passage in XML tags, and the question with the options after the passage.
- ``zero-shot-mcq``: a multiple-choice question in the format of benchmarks such as MMLU.
- ``zero-shot-reasoning``: options grouped by company; the model first describes the
  style, then names the company and the model, and ends with "Answer: <letter>".
- ``agent-notes``: the assignment prompt plus notes on each model's style, written by
  Claude after reading ten passages by every model (see ``agent_observations.py``).

Few-shot prompts (``--shots`` passages per model, arranged by ``--order``):

- ``few-shot``: the assignment prompt.
- ``few-shot-xml``: ``zero-shot-expert`` with the examples in XML tags before the passage.
- ``few-shot-chat``: each example is a user turn with the passage and an assistant turn
  with its letter, then the passage to classify as the last user turn.
- ``few-shot-named``: numbered examples whose answers give the letter and the model name,
  sections marked with ``###``, and the options repeated just before the answer.
- ``agent-notes-few-shot``: ``agent-notes`` followed by the few-shot examples.
- ``1star-shot``: the assignment few-shot prompt with one hand-picked passage per model,
  the one Claude judged most typical of that model ("1*": one shot, but a good one).

Claude's own designs:

- ``claude-prompt-1`` (same-request lineup): ``--shots`` writing requests from the
  training folds, each followed by the answer of all 18 models, so only style differs.
- ``claude-prompt-2`` (style fingerprints): measured style profiles of every model and of
  the input; the model names the company first and then the model.
- ``claude-prompt-3`` (nearest neighbours): for every input, the ``--shots`` training
  passages of each model closest to it in character n-grams, the closest last.

Orders (``--order``): ``grouped`` (all passages of A, then B, ... R), ``interleaved``
(passage 1 of A to R, then passage 2 of A to R, ...) or ``random``. With one ``--seed``,
every order and every few-shot wording shows the same passages, and fewer shots are the
first passages of more shots, so a sweep changes one thing at a time.

For fold ``k`` the prompts are built for the validation passages (``fold == k``). Random
examples and measured statistics come from the other folds only, and whole writing
requests stay in one fold. The agent notes and ``1star-shot`` passages come from the
``train_regen`` split, which is in no fold at all.

Each output line is one JSON object with the passage ``id``, ``fold``, gold ``label``
and ``letter``, and the chat ``messages`` to pass to ``tokenizer.apply_chat_template``.
Use ``parse_answer`` to turn a generated reply into a label.

Run from the project root, for example:

    uv run python "prompt creation/make_prompts.py" few-shot --order interleaved --shots 3
    uv run python "prompt creation/make_prompts.py" few-shot-chat --order random --preview
    uv run python "prompt creation/make_prompts.py" agent-notes --folds 0 --txt examples
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer

from ntl_llm.prompt_variants.agent_observations import FAMILY_NOTES, MODEL_NOTES, STAR_EXEMPLARS

ROOT = Path(__file__).resolve().parents[4]
RAW = ROOT / "data" / "raw" / "extended-v7"
DEFAULT_DATA = ROOT / "data" / "folds.csv"
DEFAULT_REQUESTS = RAW / "prompts.csv"
DEFAULT_CLEAN = RAW / "passages_clean.csv"
DEFAULT_OUTPUT = ROOT / "prompt creation" / "prompts"

# Letter order of the options: by company, as in the assignment prompt.
OPTIONS = (
    ("gpt-5.5", "OpenAI"),
    ("gpt-5.6-luna", "OpenAI"),
    ("gpt-5.6-sol", "OpenAI"),
    ("gpt-5.6-terra", "OpenAI"),
    ("gpt-6-astra", "OpenAI"),
    ("gemini-3.1-pro-preview", "Google"),
    ("gemini-3.6-flash", "Google"),
    ("gemini-3.7-flash", "Google"),
    ("gemini-3.8-flash", "Google"),
    ("claude-fable-5", "Anthropic"),
    ("claude-opus-4-6", "Anthropic"),
    ("claude-opus-4-8", "Anthropic"),
    ("claude-opus-5", "Anthropic"),
    ("claude-sonnet-5", "Anthropic"),
    ("qwen3.8-max", "Qwen"),
    ("glm-5.3", "ZAI"),
    ("glm-5.3-flash", "ZAI"),
    ("kimi-k3", "Moonshot AI"),
)
LETTERS = "ABCDEFGHIJKLMNOPQR"
LETTER_OF = {label: LETTERS[i] for i, (label, _) in enumerate(OPTIONS)}
LABEL_OF = {letter: label for label, letter in LETTER_OF.items()}
COMPANY_OF = dict(OPTIONS)
COMPANIES: dict[str, list[str]] = {}
for _label, _company in OPTIONS:
    COMPANIES.setdefault(_company, []).append(_label)

ZERO_SHOT = ("zero-shot", "zero-shot-expert", "zero-shot-mcq", "zero-shot-reasoning", "agent-notes")
FEW_SHOT = (
    "few-shot", "few-shot-xml", "few-shot-chat", "few-shot-named", "agent-notes-few-shot",
    "1star-shot",
)
CLAUDE = ("claude-prompt-1", "claude-prompt-2", "claude-prompt-3")
PROMPTS = ZERO_SHOT + FEW_SHOT + CLAUDE
ORDERS = ("grouped", "interleaved", "random")
USES_ORDER = set(FEW_SHOT)
USES_SHOTS = (set(FEW_SHOT) - {"1star-shot"}) | {"claude-prompt-1", "claude-prompt-3"}
# Prompts whose passages are drawn at random with --seed.
SAMPLED = (set(FEW_SHOT) - {"1star-shot"}) | {"claude-prompt-1"}

Message = dict[str, str]
Builder = Callable[[pd.Series], list[Message]]


@dataclass(frozen=True)
class Settings:
    prompt: str
    shots: int = 3
    order: str = "grouped"
    seed: int = 0
    requests: Path = DEFAULT_REQUESTS
    clean: Path = DEFAULT_CLEAN

    @property
    def uses_seed(self) -> bool:
        return self.prompt in SAMPLED or (self.prompt in USES_ORDER and self.order == "random")

    @property
    def name(self) -> str:
        """Names the prompt and every setting it uses, e.g. few-shot_interleaved_3shot_seed0."""
        parts = [self.prompt]
        if self.prompt in USES_ORDER:
            parts.append(self.order)
        if self.prompt in USES_SHOTS:
            parts.append(f"{self.shots}shot")
        if self.uses_seed:
            parts.append(f"seed{self.seed}")
        return "_".join(parts)


def system(content: str) -> Message:
    return {"role": "system", "content": content}


def user(content: str) -> Message:
    return {"role": "user", "content": content}


def parse_answer(reply: str, *, require_answer_line: bool = False) -> str | None:
    """Return the label a reply names, or None.

    Accepts "Answer: C" (the last one wins, so a model that corrects itself is read at
    its final choice), "the answer is C", and a reply that starts with the letter ("C",
    "C.", "(C) gpt-5.6-sol", "C (gpt-5.6-sol)").
    """
    if require_answer_line:
        answers = re.findall(r"^\s*Answer:[ \t]*\(?([A-R])\)?[. \t]*$", reply, re.MULTILINE)
        return LABEL_OF[answers[-1]] if answers else None
    answers = re.findall(r"Answer:\s*\(?([A-R])\)?(?![A-Za-z])", reply)
    if answers:
        return LABEL_OF[answers[-1]]
    stated = re.search(r"answer is:?\s*\(?([A-R])\)?(?![A-Za-z])", reply, re.IGNORECASE)
    if stated:
        return LABEL_OF[stated.group(1)]
    start = re.match(r"\s*\(?([A-R])\)?(?![A-Za-z])", reply)
    return LABEL_OF[start.group(1)] if start else None


# The assignment's prompts, kept character for character: each option ends with a space,
# and the last option runs into "Just respond ...".

ZERO_SHOT_SYSTEM = (
    "You are a bot that predicts which LLM generated this text. The options are: \n"
    + "\n".join(f"({LETTER_OF[label]}) {label} [{company}] " for label, company in OPTIONS)
    + "Just respond with the letter of the category (A-R)."
)
EXAMPLES_HEADER = "\n\nHere are some examples of inputs and outputs:\n"
OPTION_LIST = "\n".join(f"({LETTER_OF[label]}) {label} [{company}]" for label, company in OPTIONS)


def assignment_user(text: str) -> Message:
    return user(f"Input: {text}\nAnswer: ")


def demonstrations(examples: pd.DataFrame) -> str:
    return "\n".join(
        f"Input: {row.text}\nAnswer: {LETTER_OF[row.model]}" for row in examples.itertuples()
    )


# Other wordings. See README.md for the research behind each one.

EXPERT_SYSTEM = (
    "You are a forensic linguist. You identify which AI language model wrote a passage from "
    "its writing style, not its topic: punctuation and typography, sentence length and "
    "rhythm, word choice and register, imagery, and how the passage opens and closes."
)


def expert_question(text: str, which: str = "the passage") -> str:
    return (
        f"<passage>\n{text}\n</passage>\n\n"
        f"Which model wrote {which}? The options are:\n{OPTION_LIST}\n\n"
        "Respond with only the letter of the model (A-R)."
    )


MCQ_SYSTEM = "You answer multiple-choice questions with the letter of the correct option."


def mcq_question(text: str) -> str:
    options = "\n".join(f"{LETTER_OF[label]}. {label} ({company})" for label, company in OPTIONS)
    return (
        f'Passage:\n"""\n{text}\n"""\n\nQuestion: Which AI model wrote this passage?\n'
        f"{options}\n\nAnswer with the letter only.\nAnswer:"
    )


COMPANY_LINES = "\n".join(
    f"{company}: " + ", ".join(f"({LETTER_OF[label]}) {label}" for label in labels)
    for company, labels in COMPANIES.items()
)
REASONING_SYSTEM = (
    "You identify which AI model wrote a passage. The candidates, grouped by company:\n"
    + COMPANY_LINES
    + "\n\nThink before you answer. First describe the passage's style in one or two "
    "sentences: punctuation and typography, sentence length, word choice and tone. Then say "
    "which company's models write like that, and then which of its models. End with a "
    'final line of the form "Answer: <letter>".'
)

CHAT_SYSTEM = (
    "You identify which AI model wrote a passage. The options are:\n"
    + OPTION_LIST
    + "\n\nEach user message is one passage. Reply with only the letter of the model that "
    "wrote it (A-R)."
)

NAMED_SYSTEM = (
    "### Task\nDecide which of 18 AI models wrote a passage. The models differ in style "
    "rather than topic, so compare the passage with the labelled examples on punctuation, "
    "sentence rhythm, word choice and tone.\n\n### Options\n" + OPTION_LIST
)
OPTION_REMINDER = ", ".join(f"{LETTER_OF[label]} = {label}" for label, _ in OPTIONS)


def notes_block() -> str:
    lines = [
        "Notes on how each model writes, from a careful reading of ten passages by each "
        "model. They describe tendencies, so a single passage may not show all of them."
    ]
    for company, labels in COMPANIES.items():
        # A company with one model has no family note; its model's line says it all.
        span = f"{LETTER_OF[labels[0]]}-{LETTER_OF[labels[-1]]}"
        family = FAMILY_NOTES.get(company)
        lines.append(f"\n{company} ({span}): {family}" if family else "")
        lines += [f"({LETTER_OF[label]}) {label}: {MODEL_NOTES[label]}" for label in labels]
    return "\n".join(lines)


AGENT_NOTES_SYSTEM = ZERO_SHOT_SYSTEM + "\n\n" + notes_block()

ZERO_SHOT_BUILDERS: dict[str, Builder] = {
    "zero-shot": lambda row: [system(ZERO_SHOT_SYSTEM), assignment_user(row.text)],
    "zero-shot-expert": lambda row: [system(EXPERT_SYSTEM), user(expert_question(row.text))],
    "zero-shot-mcq": lambda row: [system(MCQ_SYSTEM), user(mcq_question(row.text))],
    "zero-shot-reasoning": lambda row: [system(REASONING_SYSTEM), user(f"Passage:\n{row.text}")],
    "agent-notes": lambda row: [system(AGENT_NOTES_SYSTEM), assignment_user(row.text)],
}


# Few-shot examples: which passages, in which order, in which wording.


def choose_examples(
    training: pd.DataFrame, shots: int, rng: np.random.Generator
) -> list[pd.DataFrame]:
    """``shots`` training passages of every model, each answering a different request.

    Every model's passages are shuffled once and the first ``shots`` are taken, so with
    one seed fewer shots are the first passages of more shots.
    """
    return [
        training[training.model == label]
        .sample(frac=1, random_state=rng)
        .drop_duplicates("prompt_id")
        .head(shots)
        for label, _ in OPTIONS
    ]


def arrange(per_model: list[pd.DataFrame], order: str, rng: np.random.Generator) -> pd.DataFrame:
    """Put the examples of every model (in letter order) into one sequence."""
    if order == "grouped":
        return pd.concat(per_model)
    if order == "interleaved":
        rounds = max(len(frame) for frame in per_model)
        return pd.concat(
            [frame.iloc[[i]] for i in range(rounds) for frame in per_model if i < len(frame)]
        )
    if order == "random":
        return pd.concat(per_model).sample(frac=1, random_state=rng)
    raise ValueError(f"Unknown order {order!r}; use one of {ORDERS}.")


def star_examples(path: Path) -> list[pd.DataFrame]:
    """The hand-picked passage of every model, from the train_regen split."""
    if not path.is_file():
        raise SystemExit(f"1star-shot needs the passages in {path}.")
    passages = pd.read_csv(path, keep_default_na=False).set_index("id", drop=False)
    missing = set(STAR_EXEMPLARS.values()) - set(passages.index)
    if missing:
        raise SystemExit(f"{path} lacks the 1star-shot passages {sorted(missing)}.")
    chosen = []
    for label, _ in OPTIONS:
        row = passages.loc[[STAR_EXEMPLARS[label]], ["id", "prompt_id", "text", "model"]]
        if row.model.iloc[0] != label:
            raise SystemExit(f"{STAR_EXEMPLARS[label]} was written by {row.model.iloc[0]}.")
        chosen.append(row)
    return chosen


def few_shot_builder(prompt: str, examples: pd.DataFrame) -> Builder:
    if prompt in ("few-shot", "1star-shot", "agent-notes-few-shot"):
        head = AGENT_NOTES_SYSTEM if prompt == "agent-notes-few-shot" else ZERO_SHOT_SYSTEM
        content = head + EXAMPLES_HEADER + demonstrations(examples)
        return lambda row: [system(content), assignment_user(row.text)]
    if prompt == "few-shot-xml":
        shown = "\n".join(
            f"<example>\n<passage>\n{row.text}\n</passage>\n<model>{LETTER_OF[row.model]}</model>"
            "\n</example>"
            for row in examples.itertuples()
        )
        intro = f"Labelled passages by the candidate models:\n<examples>\n{shown}\n</examples>\n\n"
        return lambda row: [
            system(EXPERT_SYSTEM),
            user(intro + "Passage to classify:\n" + expert_question(row.text, "this passage")),
        ]
    if prompt == "few-shot-chat":
        turns = []
        for row in examples.itertuples():
            answer = {"role": "assistant", "content": LETTER_OF[row.model]}
            turns += [user(f"Passage: {row.text}"), answer]
        return lambda row: [system(CHAT_SYSTEM), *turns, user(f"Passage: {row.text}")]
    if prompt == "few-shot-named":
        shown = "\n\n".join(
            f"Example {number}\nPassage: {row.text}\nAnswer: {LETTER_OF[row.model]} ({row.model})"
            for number, row in enumerate(examples.itertuples(), 1)
        )
        content = NAMED_SYSTEM + "\n\n### Labelled examples\n" + shown
        return lambda row: [
            system(content),
            user(
                f"### Passage to classify\n{row.text}\n\n### Answer\nOptions: {OPTION_REMINDER}."
                "\nReply with the letter and the model name, as in the examples.\nAnswer:"
            ),
        ]
    raise ValueError(f"{prompt} is not a few-shot prompt.")


# claude-prompt-1: same-request lineup.


def same_request_lineup(
    training: pd.DataFrame, shots: int, rng: np.random.Generator, requests: pd.Series
) -> Builder:
    complete = training.groupby("prompt_id").model.nunique()
    complete = complete[complete == len(OPTIONS)].index.to_numpy()
    if len(complete) < shots:
        raise ValueError(f"Only {len(complete)} training requests were answered by all models.")
    blocks = []
    for number, prompt_id in enumerate(rng.choice(complete, size=shots, replace=False), 1):
        answers = training[training.prompt_id == prompt_id].set_index("model").text
        lines = [f'=== Request {number}: "{requests[prompt_id]}" ===']
        lines += [
            f"({LETTER_OF[label]}) {label} [{company}]:\n{answers[label]}\n"
            for label, company in OPTIONS
        ]
        blocks.append("\n".join(lines))
    content = (
        "You are an expert at telling AI models apart by their writing. Every model has "
        "habits that show even when the topic is fixed: how it opens, how long its sentences "
        "run, its favourite words and images, its punctuation, how it closes.\n\n"
        f"Below, {shots} writing request{'s were' if shots > 1 else ' was'} given to each of "
        "the 18 candidate models. All models answered the same request, so the differences "
        "between their answers are differences of style, not of topic. Study them side by "
        "side.\n\n"
        + "\n\n".join(blocks)
        + "\n\nA new passage follows. It answers a different request, and one of the same 18 "
        "models wrote it. Compare its style with the answers above. The options are:\n"
        + OPTION_LIST
        + "\nJust respond with the letter of the model (A-R)."
    )
    return lambda row: [system(content), assignment_user(row.text)]


# claude-prompt-2: style fingerprints.

WORD = re.compile(r"[A-Za-z][A-Za-z'’-]*")
MARKS = {"commas": ",", "em-dashes": "—", "semicolons": ";", "colons": ":", "brackets": "("}


def style(text: str) -> dict[str, float]:
    words = max(len(WORD.findall(text)), 1)
    sentences = max(len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]), 1)
    measured = {"words": words, "sentence": words / sentences}
    measured.update({name: 100 * text.count(mark) / words for name, mark in MARKS.items()})
    return measured


def describe(measured: dict[str, float]) -> str:
    marks = ", ".join(f"{measured[name]:.1f} {name}" for name in MARKS)
    return f"sentences of {measured['sentence']:.0f} words; per 100 words: {marks}"


def characteristic_words(training: pd.DataFrame, top: int = 8) -> dict[str, list[str]]:
    """Words each model uses more than the others: log-odds with a Dirichlet prior.

    Every request is answered by (nearly) all models, so these reflect word choice more
    than topic. Stop words are left out because they make poor descriptions.
    """
    vectorizer = CountVectorizer(
        lowercase=True, token_pattern=r"(?u)\b[a-z][a-z'’-]+\b", min_df=10,
        stop_words=list(ENGLISH_STOP_WORDS),
    )
    counts = vectorizer.fit_transform(training.text)
    vocabulary = vectorizer.get_feature_names_out()
    total = np.asarray(counts.sum(axis=0)).ravel()
    prior_size = 500.0
    prior = prior_size * total / total.sum()
    words = {}
    for label, _ in OPTIONS:
        own = np.asarray(counts[(training.model == label).to_numpy()].sum(axis=0)).ravel()
        rest = total - own
        log_odds = np.log((own + prior) / (own.sum() + prior_size - own - prior)) - np.log(
            (rest + prior) / (rest.sum() + prior_size - rest - prior)
        )
        z = log_odds / np.sqrt(1 / (own + prior) + 1 / (rest + prior))
        z[own < 5] = -np.inf
        words[label] = [vocabulary[i] for i in np.argsort(-z)[:top]]
    return words


def style_fingerprints(training: pd.DataFrame) -> Builder:
    measured = pd.DataFrame([style(text) for text in training.text], index=training.index)
    words = characteristic_words(training)
    cards = []
    for label, company in OPTIONS:
        own = measured[training.model == label]
        low, high = own.words.quantile([0.25, 0.75])
        cards.append(
            f"({LETTER_OF[label]}) {label} [{company}]: usually {low:.0f}-{high:.0f} words; "
            f"{describe(own.mean())}; characteristic words: {', '.join(words[label])}."
        )
    family_list = "; ".join(
        f"{company} ({LETTER_OF[labels[0]]}-{LETTER_OF[labels[-1]]})"
        if len(labels) > 1 else f"{company} ({LETTER_OF[labels[0]]})"
        for company, labels in COMPANIES.items()
    )
    content = (
        "You are a forensic linguist who identifies which AI model wrote a passage. You have "
        "measured the style of many passages by each of 18 models. Here is the profile of "
        "each model (averages, so a single passage can differ):\n\n"
        + "\n".join(cards)
        + "\n\nThe user gives you a passage together with the same measurements for it. Work "
        "in two steps. First decide which company's models wrote it, from these families: "
        f"{family_list}. Then choose the model within that family whose profile fits best. "
        "Reply in exactly this format and nothing else:\nFamily: <company>\nAnswer: <letter>"
    )

    def build(row: pd.Series) -> list[Message]:
        measured_input = style(row.text)
        return [
            system(content),
            user(
                f"Input: {row.text}\n\nMeasured: {measured_input['words']} words; "
                f"{describe(measured_input)}."
            ),
        ]

    return build


# claude-prompt-3: nearest neighbours.


class NearestNeighbours:
    """For each input, the closest training passages of every model by character n-grams."""

    def __init__(self, training: pd.DataFrame, validation: pd.DataFrame, shots: int):
        self.training = training.reset_index(drop=True)
        self.shots = shots
        # Fitted on the training folds only; all inputs of the fold are compared at once.
        vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=2
        )
        matrix = vectorizer.fit_transform(self.training.text)
        self.similarity = (vectorizer.transform(validation.text) @ matrix.T).toarray()
        keys = zip(validation.id, validation.text, strict=True)
        self.position = {key: i for i, key in enumerate(keys)}
        self.rows_of = {
            label: np.flatnonzero(self.training.model.to_numpy() == label) for label, _ in OPTIONS
        }
        self.head = (
            "You are a bot that predicts which LLM generated this text. The options are:\n"
            + OPTION_LIST
            + "\n\nFor this input, the reference passages below were picked from labelled data "
            f"because their character-level style is the closest to it: the {shots} closest "
            f"passage{'s' if shots > 1 else ''} of every model, ordered from least to most "
            "similar, so the last ones resemble the input most. A close match is a strong hint "
            "but not proof, so weigh the overall style as well. Just respond with the letter "
            "of the model (A-R).\n\nReference passages:\n"
        )

    def __call__(self, row: pd.Series) -> list[Message]:
        similarity = self.similarity[self.position[row.id, row.text]]
        chosen = np.concatenate(
            [rows[np.argsort(-similarity[rows])[: self.shots]] for rows in self.rows_of.values()]
        )
        chosen = chosen[np.argsort(similarity[chosen], kind="stable")]
        return [
            system(self.head + demonstrations(self.training.iloc[chosen])),
            assignment_user(row.text),
        ]


# Building prompts for a fold.


def load_passages(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Run `uv run python scripts/download_data.py` first.")
    frame = pd.read_csv(path, keep_default_na=False)
    missing = {"id", "prompt_id", "text", "model", "fold"} - set(frame.columns)
    if missing:
        raise SystemExit(f"{path} lacks the columns {sorted(missing)}.")
    unknown = set(frame.model) - set(LETTER_OF)
    if unknown:
        raise SystemExit(f"{path} has labels that are not options: {sorted(unknown)}.")
    return frame.astype({"fold": int})


def load_requests(path: Path) -> pd.Series:
    if not path.is_file():
        raise SystemExit(f"claude-prompt-1 needs the writing requests in {path}.")
    return pd.read_csv(path, keep_default_na=False).set_index("prompt_id").prompt_body


def builder_for(
    settings: Settings, training: pd.DataFrame, validation: pd.DataFrame, fold: int
) -> Builder:
    prompt = settings.prompt
    if prompt in ZERO_SHOT_BUILDERS:
        return ZERO_SHOT_BUILDERS[prompt]
    # Separate streams, so the order never changes which passages are chosen.
    choose_rng = np.random.default_rng([settings.seed, fold])
    order_rng = np.random.default_rng([settings.seed, fold, 1])
    if prompt == "1star-shot":
        per_model = star_examples(settings.clean)
        shared = {row.id for frame in per_model for row in frame.itertuples()} & (
            set(training.id) | set(validation.id)
        )
        if shared:
            raise SystemExit(f"1star-shot passages are also in the folds: {sorted(shared)}")
        return few_shot_builder(prompt, arrange(per_model, settings.order, order_rng))
    if prompt in FEW_SHOT:
        per_model = choose_examples(training, settings.shots, choose_rng)
        return few_shot_builder(prompt, arrange(per_model, settings.order, order_rng))
    if prompt == "claude-prompt-1":
        requests = load_requests(settings.requests)
        return same_request_lineup(training, settings.shots, choose_rng, requests)
    if prompt == "claude-prompt-2":
        return style_fingerprints(training)
    if prompt == "claude-prompt-3":
        return NearestNeighbours(training, validation, settings.shots)
    raise ValueError(f"Unknown prompt {prompt!r}; use one of {PROMPTS}.")


def records(
    frame: pd.DataFrame, settings: Settings, fold: int, limit: int | None = None,
    passage: str | None = None,
) -> Iterator[dict]:
    """The prompt of every validation passage of ``fold``, in ID order."""
    training = frame[frame.fold != fold]
    validation = frame[frame.fold == fold].sort_values("id")
    if passage is not None:
        validation = validation[validation.id == passage]
    elif limit is not None and limit < len(validation):
        validation = validation.sample(n=limit, random_state=settings.seed).sort_values("id")
    build = builder_for(settings, training, validation, fold)
    for row in validation.itertuples():
        yield {
            "id": row.id,
            "fold": fold,
            "label": row.model,
            "letter": LETTER_OF[row.model],
            "prompt": settings.name,
            "messages": build(row),
        }


def render(messages: list[Message]) -> str:
    return "\n\n".join(f"{m['role'].upper()}\n{m['content']}" for m in messages)


# Command line.


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Prompt types, orders and data sources are described in the module docstring.",
    )
    parser.add_argument("prompt", choices=PROMPTS)
    parser.add_argument(
        "--shots", type=int, default=3, choices=range(1, 6), metavar="{1..5}",
        help="Few-shot prompts: passages per model. claude-prompt-1: requests in the lineup. "
        "claude-prompt-3: neighbours per model. Default 3.",
    )
    parser.add_argument(
        "--order", choices=ORDERS, default="grouped",
        help="Order of the examples in few-shot prompts. Default grouped.",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Seed for choosing and shuffling examples."
    )
    parser.add_argument("--folds", type=int, nargs="+", help="Folds to build. Default: all.")
    parser.add_argument("--limit", type=int, help="Validation passages per fold (random sample).")
    parser.add_argument("--passage", help="Build only the prompt for this validation passage ID.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--requests", type=Path, default=DEFAULT_REQUESTS)
    parser.add_argument("--clean-passages", type=Path, default=DEFAULT_CLEAN,
                        help="Source of the 1star-shot passages.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--preview", action="store_true",
                        help="Print the first prompt of each fold; write nothing.")
    output.add_argument("--txt", type=Path, metavar="DIR",
                        help="Write the first prompt of each fold to DIR/<name>.txt instead.")
    args = parser.parse_args(argv)

    settings = Settings(args.prompt, args.shots, args.order, args.seed, args.requests,
                        args.clean_passages)
    given = argv if argv is not None else sys.argv[1:]
    for flag, used in (("--shots", USES_SHOTS), ("--order", USES_ORDER)):
        if args.prompt not in used and any(a == flag or a.startswith(flag + "=") for a in given):
            print(f"Note: {args.prompt} does not use {flag}.")

    frame = load_passages(args.data)
    folds = args.folds if args.folds is not None else sorted(int(f) for f in frame.fold.unique())
    unknown = set(folds) - set(frame.fold)
    if unknown:
        parser.error(f"Unknown folds: {sorted(unknown)}")
    if args.passage is not None:
        found = frame.loc[frame.id == args.passage, "fold"]
        if found.empty:
            parser.error(f"Unknown passage {args.passage!r}.")
        if args.folds is not None and int(found.iloc[0]) not in folds:
            parser.error(f"{args.passage} is in fold {found.iloc[0]}, not in --folds.")
        folds = [int(found.iloc[0])]

    directory = args.output_dir / settings.name
    for fold in folds:
        rows = records(frame, settings, fold, args.limit, args.passage)
        if args.preview or args.txt:
            first = next(rows)
            text = render(first["messages"])
            if args.preview:
                print(f"===== {settings.name}, fold {fold}, passage {first['id']} "
                      f"(gold {first['letter']})\n{text}")
            else:
                args.txt.mkdir(parents=True, exist_ok=True)
                suffix = "" if len(folds) == 1 else f"_fold{fold}"
                path = args.txt / f"{settings.name}{suffix}.txt"
                path.write_text(text + "\n", encoding="utf-8")
                print(f"Wrote {path}")
            continue
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"fold{fold}.jsonl"
        count = 0
        with path.open("w", encoding="utf-8") as handle:
            for record in rows:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
        print(f"Wrote {count} prompts to {path}")
    if not (args.preview or args.txt):
        saved = {key: str(value) if isinstance(value, Path) else value
                 for key, value in asdict(settings).items()}
        saved.update(name=settings.name, folds=folds, limit=args.limit, passage=args.passage,
                     data=str(args.data))
        (directory / "settings.json").write_text(json.dumps(saved, indent=2) + "\n")


if __name__ == "__main__":
    main()
