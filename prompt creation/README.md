# Prompt creation

Builds the chat prompts for the LLM part of the project (assignment part 3): an LLM reads
a passage and answers with the letter (A-R) of the model that wrote it.

| File | What it does |
|---|---|
| `make_prompts.py` | Builds the prompts of one variant for every validation passage, as JSONL per fold. |
| [`agent_observations.py`](../llm/src/ntl_llm/prompt_variants/agent_observations.py) | Claude’s style notes and hand-picked passages. |
| `write_examples.py` | Writes one example of every variant to `examples/<variant>.txt`. |
| `test_make_prompts.py` | Tests: `uv run pytest "prompt creation"`. |

## Usage

Pass the variant name to evaluate it with the Part 3 runner.

```sh
uv run --project llm ntl-llm run qwen3.5-0.8b few-shot-chat --order interleaved --shots 1
```

This uses the same builder as the standalone exporter. See the [Part 3 setup and
evaluation guide](../llm/README.md#shared-prompt-builder-experiments).

The standalone script exports prompts. Prepare the data with `scripts/download_data.py`
and run the script from the project root.

```sh
uv run python "prompt creation/make_prompts.py" few-shot --order interleaved --shots 3
uv run python "prompt creation/make_prompts.py" zero-shot-mcq --folds 0 --limit 200
uv run python "prompt creation/make_prompts.py" few-shot-chat --order random --preview
```

This writes `prompts/<variant>/fold<k>.jsonl` (ignored by git) plus `settings.json`. Each
line holds the passage `id`, `fold`, gold `label` and `letter`, and the chat `messages` for
`tokenizer.apply_chat_template`. `parse_answer()` turns a reply into a label.

| Flag | Values | Used by |
|---|---|---|
| `--shots` | 1-5 (default 3) | few-shot variants: passages per model; `claude-prompt-1`: requests; `claude-prompt-3`: neighbours per model |
| `--order` | `grouped` (default), `interleaved`, `random` | all few-shot variants |
| `--seed` | integer (default 0) | which passages are drawn, and the random order |
| `--folds`, `--limit`, `--passage` | | which validation passages get a prompt |
| `--preview`, `--txt DIR` | | print or save the first prompt instead of writing JSONL |

The variant name records every setting it uses, e.g. `few-shot_interleaved_3shot_seed0`.

**Sweeps change one thing at a time.** With one seed, all orders and all few-shot wordings
show the same passages, and fewer shots are the first passages of more shots (the tests
check both). `1star-shot` ignores `--shots` and `--seed` unless its order is random.

**Size.** With 5 shots a prompt is 13-15k tokens for Qwen2.5 (`claude-prompt-3`: up to
23.5k), under its 32k context. Writing every fold then takes about 300 MB per variant,
because each line repeats the examples; use `--limit`, or call `records()` from Python
and generate on the fly.

## Variants

| Variant | Shots | What changes | Why |
|---|---|---|---|
| `zero-shot` | 0 | The assignment prompt, character for character. | Baseline. |
| `zero-shot-expert` | 0 | Forensic-linguist instruction naming the cues to compare; passage in `<passage>` tags; question and options after the passage. | Linguistically informed prompting [1]; data first, question last, XML tags [2]. |
| `zero-shot-mcq` | 0 | A multiple-choice question ("A. gpt-5.5 (OpenAI)", ..., "Answer:"), as in MMLU-style benchmarks. | All options shown together, in a format instruction-tuned models know [3]. |
| `zero-shot-reasoning` | 0 | Options grouped by company; describe the style, name the company, then the model; end with `Answer: <letter>`. | Reasoning before answering, split into a coarse and a fine decision. Expect less from a 0.5B model, and longer outputs. |
| `agent-notes` | 0 | `zero-shot` plus notes on each model's style. | Tests whether a description of the styles helps without any examples. |
| `few-shot` | N | The assignment prompt. | Baseline. |
| `few-shot-xml` | N | `zero-shot-expert` with the examples in `<example>` tags before the passage. | Examples in their own tags, long data first, question last [2]; pairs with `zero-shot-expert`. |
| `few-shot-chat` | N | Each example is a user turn (passage) and an assistant turn (letter). | Chat models often do better with examples as chat turns, though not always [5]. |
| `few-shot-named` | N | Numbered examples answered "K (claude-opus-4-6)", `###` sections, options repeated just before `Answer:`. | Small models bind letters to options poorly [3], so the name is given with the letter; the reminder keeps the options next to the answer [2]. |
| `agent-notes-few-shot` | N | `agent-notes` followed by the examples. | Notes and examples together. |
| `1star-shot` | 1 | One hand-picked, typical passage per model. | Does a good shot beat a random one? Compare with `few-shot --shots 1`. |
| `claude-prompt-1` | N | N writing requests, each answered by all 18 models. | Topic held fixed, so only style differs. |
| `claude-prompt-2` | 0 | Measured style profiles of each model and of the input. | Numbers instead of passages; company first, then model. |
| `claude-prompt-3` | N | The N nearest training passages of each model (character n-grams), closest last. | Examples chosen per input. |

**Order.** `grouped` puts all of kimi-k3's examples (R) last, and models lean towards
labels near the end of the prompt (recency bias) [4]. `interleaved` and `random` spread
every label over the prompt; their effect is what the sweep measures. Small changes in
format, such as separators and spacing, can also move accuracy a lot [6], so compare
wordings over more than one seed and report a range.

## Agent notes and 1*-shot passages

Claude read 180 passages: ten writing requests from the `train_regen` split, each answered
by all 18 models, side by side so the topic was fixed. From that reading it wrote the notes
in `agent_observations.py`. It checked the typographic claims by counting them over all 14
`train_regen` requests:

- Straight versus curly quotes: Claude and GLM never use curly quotes, and the GPT models never use straight ones.
- Em-dashes: Qwen almost never uses them.
- Paragraph breaks: only Gemini puts a space before a line break.
- Sentence openers: "Ultimately," and "Consequently," mostly come from Gemini.

For `1star-shot` it picked, for each model, the passage of its ten that shows the most of
these habits.

`data/folds.csv` excludes `train_regen`, so the notes and hand-picked passages can be
used for cross-validation. They were developed from `train_regen`, which requires a
separate held-out set if you evaluate prompt-source shift with these variants. Random
examples and the measured statistics of `claude-prompt-2` come from the training folds of
each fold only. The tests check that no prompt contains a validation passage other than
its own input.

## Sources

1. Huang, Chen and Shu, [Can Large Language Models Identify Authorship?](https://arxiv.org/abs/2403.08213), Findings of EMNLP 2024 (linguistically informed prompting).
2. Anthropic, [prompting best practices: long context, XML tags and examples](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/long-context-tips).
3. Robinson, Rytting and Wingate, [Leveraging Large Language Models for Multiple Choice Question Answering](https://arxiv.org/abs/2210.12353), ICLR 2023 (multiple-choice symbol binding).
4. Zhao et al., [Calibrate Before Use](https://arxiv.org/abs/2102.09690), ICML 2021 (majority-label and recency bias); Lu et al., [Fantastically Ordered Prompts](https://arxiv.org/abs/2104.08786), ACL 2022 (order sensitivity).
5. Li et al., [CLEVA](https://arxiv.org/abs/2308.04813), 2023: almost all chat models did better with chat-format examples than with one completion string; see also [LangChain on few-shot prompting](https://js.langchain.com/docs/concepts/few_shot_prompting).
6. Sclar et al., [Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design](https://arxiv.org/abs/2310.11324), ICLR 2024.
7. Min et al., [Rethinking the Role of Demonstrations](https://arxiv.org/abs/2202.12837), EMNLP 2022: label space, input distribution and format of the examples matter; this is why every few-shot variant shows all 18 labels and the same answer format as the query.
