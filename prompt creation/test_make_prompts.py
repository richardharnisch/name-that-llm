"""Tests for make_prompts.py. Run from the project root: uv run pytest "prompt creation"

They use the downloaded dataset and are skipped when it is missing.
"""

import make_prompts as mp
import numpy as np
import pandas as pd
import pytest
from agent_observations import FAMILY_NOTES, MODEL_NOTES, READ_REQUESTS, STAR_EXEMPLARS

pytestmark = pytest.mark.skipif(
    not (mp.DEFAULT_DATA.is_file() and mp.DEFAULT_CLEAN.is_file()),
    reason="Run scripts/download_data.py and scripts/split_data.py first.",
)


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return mp.load_passages(mp.DEFAULT_DATA)


def letters(examples: pd.DataFrame) -> str:
    return "".join(mp.LETTER_OF[label] for label in examples.model)


def test_zero_shot_is_the_assignment_text():
    expected = (
        "You are a bot that predicts which LLM generated this text. The options are: \n"
        "(A) gpt-5.5 [OpenAI] \n(B) gpt-5.6-luna [OpenAI] \n(C) gpt-5.6-sol [OpenAI] \n"
        "(D) gpt-5.6-terra [OpenAI] \n(E) gpt-6-astra [OpenAI] \n"
        "(F) gemini-3.1-pro-preview [Google] \n(G) gemini-3.6-flash [Google] \n"
        "(H) gemini-3.7-flash [Google] \n(I) gemini-3.8-flash [Google] \n"
        "(J) claude-fable-5 [Anthropic] \n(K) claude-opus-4-6 [Anthropic] \n"
        "(L) claude-opus-4-8 [Anthropic] \n(M) claude-opus-5 [Anthropic] \n"
        "(N) claude-sonnet-5 [Anthropic] \n(O) qwen3.8-max [Qwen] \n(P) glm-5.3 [ZAI] \n"
        "(Q) glm-5.3-flash [ZAI] \n(R) kimi-k3 [Moonshot AI] Just respond with the letter "
        "of the category (A-R)."
    )
    assert mp.ZERO_SHOT_SYSTEM == expected
    assert mp.assignment_user("text") == {"role": "user", "content": "Input: text\nAnswer: "}


@pytest.mark.parametrize(
    ("reply", "label"),
    [
        ("C", "gpt-5.6-sol"),
        ("C.", "gpt-5.6-sol"),
        (" (K) claude-opus-4-6", "claude-opus-4-6"),
        ("K (claude-opus-4-6)", "claude-opus-4-6"),
        ("Family: Anthropic\nAnswer: L", "claude-opus-4-8"),
        ("Answer: A\nOn reflection, Answer: R", "kimi-k3"),
        ("The style is plain. The answer is O.", "qwen3.8-max"),
        ("As an AI I cannot tell", None),
        ("Amazing prose", None),
        ("I think the style is formal", None),
        ("A formal passage with curly quotes", None),
        ("C: gpt-5.6-sol", "gpt-5.6-sol"),
        ("C\nThe em dashes point to OpenAI.", "gpt-5.6-sol"),
        ("S", None),
        ("", None),
    ],
)
def test_parse_answer(reply, label):
    assert mp.parse_answer(reply) == label


def test_orders(frame):
    training = frame[frame.fold != 0]
    per_model = mp.choose_examples(training, 3, np.random.default_rng(0))
    grouped = mp.arrange(per_model, "grouped", np.random.default_rng(1))
    interleaved = mp.arrange(per_model, "interleaved", np.random.default_rng(1))
    shuffled = mp.arrange(per_model, "random", np.random.default_rng(1))
    assert letters(grouped) == "".join(letter * 3 for letter in mp.LETTERS)
    assert letters(interleaved) == mp.LETTERS * 3
    assert sorted(shuffled.id) == sorted(grouped.id) == sorted(interleaved.id)
    assert letters(shuffled) not in (letters(grouped), letters(interleaved))
    again = mp.arrange(per_model, "random", np.random.default_rng(1))
    assert list(again.id) == list(shuffled.id)


def test_examples_are_shared_and_nested(frame):
    """One seed: same passages in every order and wording; fewer shots are a prefix."""
    training = frame[frame.fold != 2]
    validation = frame[frame.fold == 2].head(1)
    chosen = {}
    for prompt in ("few-shot", "few-shot-xml", "few-shot-chat", "few-shot-named"):
        for order in mp.ORDERS:
            for shots in (2, 3):
                settings = mp.Settings(prompt, shots=shots, order=order, seed=7)
                messages = mp.builder_for(settings, training, validation, 2)(
                    next(validation.itertuples())
                )
                text = "\n".join(m["content"] for m in messages)
                chosen[prompt, order, shots] = {
                    passage for passage in training.text if passage in text
                }
    assert len({frozenset(v) for k, v in chosen.items() if k[2] == 3}) == 1
    assert len({frozenset(v) for k, v in chosen.items() if k[2] == 2}) == 1
    three, two = chosen["few-shot", "grouped", 3], chosen["few-shot", "grouped", 2]
    assert len(three) == 3 * 18 and len(two) == 2 * 18 and two < three


def test_examples_answer_other_requests(frame):
    for fold in sorted(frame.fold.unique()):
        training = frame[frame.fold != fold]
        validation = frame[frame.fold == fold]
        per_model = mp.choose_examples(training, 5, np.random.default_rng([0, fold]))
        for label_examples in per_model:
            assert len(label_examples) == 5
            assert label_examples.prompt_id.is_unique
            assert not set(label_examples.prompt_id) & set(validation.prompt_id)


@pytest.mark.parametrize("prompt", mp.PROMPTS)
def test_no_other_validation_passage_in_any_prompt(frame, prompt):
    """No prompt may contain a validation passage other than its own input."""
    fold = 1
    validation = frame[frame.fold == fold]
    settings = mp.Settings(prompt, shots=2, order="random")
    rows = list(mp.records(frame, settings, fold, limit=3))
    assert len(rows) == 3
    for row in rows:
        text = "\n".join(m["content"] for m in row["messages"])
        others = validation[validation.id != row["id"]].text
        assert not [passage for passage in others if passage in text]
        own = validation.loc[validation.id == row["id"], "text"].iloc[0]
        assert text.count(own) == 1


@pytest.mark.parametrize("prompt", mp.PROMPTS)
def test_message_structure(frame, prompt):
    settings = mp.Settings(prompt, shots=1, order="interleaved")
    row = next(mp.records(frame, settings, 0, limit=1))
    messages = row["messages"]
    assert messages[0]["role"] == "system" and messages[-1]["role"] == "user"
    assert all(m["content"].strip() for m in messages)
    roles = [m["role"] for m in messages[1:]]
    assert roles == ["user", "assistant"] * ((len(roles) - 1) // 2) + ["user"]
    if prompt == "few-shot-chat":
        assert len(messages) == 1 + 2 * 18 + 1
    assert row["prompt"] == settings.name


def test_settings_names():
    assert mp.Settings("zero-shot", shots=5, order="random").name == "zero-shot"
    assert mp.Settings("few-shot", 3, "interleaved", 0).name == "few-shot_interleaved_3shot_seed0"
    assert mp.Settings("1star-shot", 3, "grouped").name == "1star-shot_grouped"
    assert mp.Settings("1star-shot", 3, "random", 4).name == "1star-shot_random_seed4"
    assert mp.Settings("claude-prompt-3", 2).name == "claude-prompt-3_2shot"


def test_agent_observations(frame):
    labels = {label for label, _ in mp.OPTIONS}
    assert set(MODEL_NOTES) == set(STAR_EXEMPLARS) == labels
    assert set(FAMILY_NOTES) <= set(mp.COMPANIES)
    clean = pd.read_csv(mp.DEFAULT_CLEAN, keep_default_na=False).set_index("id")
    exemplars = clean.loc[list(STAR_EXEMPLARS.values())]
    assert (exemplars.split == "train_regen").all()
    assert list(exemplars.model) == list(STAR_EXEMPLARS)
    assert set(exemplars.prompt_id) <= set(READ_REQUESTS)
    read = clean[clean.prompt_id.isin(READ_REQUESTS)]
    assert not set(read.index) & set(frame.id)
    assert not set(read.prompt_id) & set(frame.prompt_id)
    for label in labels:
        assert f") {label}: " in mp.AGENT_NOTES_SYSTEM


def test_1star_shot_uses_one_picked_passage_per_model(frame):
    row = next(mp.records(frame, mp.Settings("1star-shot", order="grouped"), 0, limit=1))
    system = row["messages"][0]["content"]
    clean = pd.read_csv(mp.DEFAULT_CLEAN, keep_default_na=False).set_index("id")
    for passage_id in STAR_EXEMPLARS.values():
        assert clean.loc[passage_id, "text"] in system
    assert system.count("\nAnswer: ") == 18
