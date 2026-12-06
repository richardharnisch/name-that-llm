# Claude API: zero-shot and few-shot reference

A reference point for the trained classifiers: how well does a strong general model do on the
18-class task with no training? `classify.py` asks Claude to name the model that wrote each passage.

- **Zero-shot:** the prompt gives the task and the 18 label names only.
- **Few-shot:** the prompt also gives 3 examples per class (54 passages) from the train split. They
  are in the system prompt with prompt caching, so after the first call they cost 5% of the input price.
- **Passages:** the first N rows of the same 5,000-row test sample as the Qwen3 and DistilRoBERTa runs,
  so `--compare` can score the trained model on the same ids.
- **Answer:** structured output, a JSON object whose `model` field must be one of the 18 labels.
- **Model:** Claude Opus 5.5 at effort `low` by default. Thinking cannot be turned off on this model,
  so the output tokens (thinking included) are most of the cost.
- **Refusals:** the calls use server-side fallbacks (`fallbacks: "default"`): if the model declines a
  request, the API runs it again on a fallback model. `served_by` in the output records which model
  answered, and the cost uses that model's price. A passage with no valid answer counts as wrong.

Runs on a laptop; no GPU and no SBUs.

## Cost estimate

Assumptions: about 200 tokens per passage (the Qwen3 tokenizer gives a mean of 145), about 270 tokens
of task text, about 12,000 cached tokens of examples in few-shot mode, and about 300 output tokens per
call. The output tokens are the most uncertain part. `--dry-run` counts the real prompt tokens, and a
20-passage run gives the real output tokens.

| Model | Mode | per passage | 500 passages | 1,000 | 5,000 (full test sample) |
|---|---|---|---|---|---|
| Opus 5.5 | zero-shot | ~$0.008 | ~$4 | ~$8 | ~$40 |
| Opus 5.5 | few-shot (3 per class) | ~$0.010 | ~$5 | ~$10 | ~$52 |
| Sonnet 5.5 | zero-shot | ~$0.004 | ~$2 | ~$4 | ~$20 |
| Sonnet 5.5 | few-shot (3 per class) | ~$0.005 | ~$2.60 | ~$5 | ~$26 |

Prices (USD per million tokens): Opus 5.5 input 4, cache read 0.20, output 20; Sonnet 5.5 input 2,
cache read 0.10, output 10. At 500 passages the standard error of the accuracy is about 2.2 points,
which is enough to compare with the trained models.

## Steps

From the repo root. The script needs `big-data-approach/data/pool.parquet` (the file `prepare.py` makes).

```sh
# 1. Count tokens and estimate the cost (no generation, free).
uv run --with anthropic python big-data-approach/claude-api/classify.py --mode few --n 500 --dry-run
# 2. Small run, to measure the real output tokens and cost.
uv run --with anthropic python big-data-approach/claude-api/classify.py --mode zero --n 20
# 3. The runs (a stopped run continues where it stopped when you start it again).
uv run --with anthropic python big-data-approach/claude-api/classify.py --mode zero --n 500 \
  --compare big-data-approach/qwen3-lora/results/qwen3-8b-lora-20k-predictions.npz
uv run --with anthropic python big-data-approach/claude-api/classify.py --mode few --n 500 \
  --compare big-data-approach/qwen3-lora/results/qwen3-8b-lora-20k-predictions.npz
```

Outputs in `results/`: `<mode>-<model>-n<N>.jsonl` (one line per passage: true and predicted label,
status, token usage, cost) and `<...>.summary.json` (accuracy, balanced accuracy, macro F1, recall per
class, cost, and the trained model's accuracy on the same ids if `--compare` is given).

## Points to keep in mind

- Several labels are Claude models. Claude may recognise text of its own family better or worse than
  text of other families, so compare the recall per class, not only the accuracy.
- The examples in few-shot mode are fixed by the seed; with 3 per class the result can depend on which
  examples were drawn.
