# Style experiments (blog Figures 2 and 3)

Code for the two style figures in the group 32 blog post. Data: the Part 1 passages (4,818
passages, 282 prompts, 18 models) with the Part 1 folds (whole prompts in one fold). Get them
with `uv run python scripts/download_data.py --data-only` from the repository root.

Run from `style-experiments/scripts/` with the root environment (`../../.venv/bin/python`):

```sh
python features.py          # the 25 style features per passage   -> results/style_features.parquet
python embed.py             # all-mpnet-base-v2 meaning vectors   -> results/emb/mpnet-orig.npz (about 1 min)
python author_vs_prompt.py  # Figure 2                            -> figures/exp2_author_vs_prompt_variance.png
python style_regression.py  # Figure 3                            -> figures/exp3_coefficients.png
python dipper_paraphrase.py # DIPPER before/after columns         -> figures/dipper_paraphrase.png
```

| File | What |
|---|---|
| `scripts/common.py` | data loading, model families, plot style, prompt bootstrap |
| `scripts/features.py` | the 25 style features, in five groups |
| `scripts/embed.py` | mpnet meaning vectors |
| `scripts/author_vs_prompt.py` | variance shares (author vs prompt) and Figure 2 |
| `scripts/style_regression.py` | logistic regression, weights, apostrophe counts and Figure 3 |
| `scripts/dipper_paraphrase.py` | accuracy and correct family before and after DIPPER, from the saved predictions in `llm_artifacts/llm/` |

## Results

**Figure 2: author vs prompt** (`results/author_vs_prompt_variance.csv`). On the 239 prompts that
all 18 models answered (4,302 passages), each feature is rank-transformed and split with an
additive two-way ANOVA into the share explained by the LLM author and by the prompt.

| Feature | Author | Prompt |
|---|---|---|
| straight apostrophes | 0.37 | 0.11 |
| em dashes | 0.31 | 0.15 |
| curly apostrophes | 0.28 | 0.14 |
| sentence length | 0.17 | 0.24 |
| word length | 0.16 | 0.49 |
| Flesch reading ease | 0.13 | 0.52 |
| meaning PC1–5 (mpnet) | 0.002–0.007 | 0.91–0.95 |

Only those three typographic features have a larger author share than prompt share; the other
22 style features lean towards the prompt. The meaning components are almost entirely prompt:
their prompt share (0.91–0.95) is higher than that of any style feature (at most 0.75).

**Figure 3: style-feature regression** (`results/style_regression_summary.json`). Same folds,
4,818 passages, 95% intervals resample whole prompts.

| Model | Accuracy |
|---|---|
| logistic regression on the 25 style features | 26.6% [25.4, 27.8] |
| Part 1 BPE token indicators (saved predictions) | 30.4% [29.1, 31.7] |
| Part 3 Qwen3.5-0.8B LoRA (saved predictions) | 32.4% [31.2, 33.7] |

Weights per LLM and feature are in `results/style_regression_coefficients.csv`.

**Apostrophes per LLM** (`results/apostrophes_per_model.csv`): share of in-word apostrophes that
are curly (’). Claude 0–1.3%, GLM 0%, Kimi 5%, Gemini 57–82%, Qwen 94%, GPT 96–99.5%.

The BPE and LoRA predictions are read from `llm_artifacts/llm/`.
