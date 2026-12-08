# Handoff: Qwen3-8B LoRA baseline on the Open Pool

Context for a new session. Branch: `big-data-accuracy` (made from `main` on 2026-12-05).

Folder: all Qwen3 code, job scripts and results go in `big-data-approach/qwen3-lora/`. The shared
data and splits stay one level up, in `big-data-approach/`. The DistilRoBERTa baseline is in
`big-data-approach/distilroberta/`.

## 1. The project

- UvA MSc AI, NLP1 course project. Kaggle task "Name That LLM".
- Task: 18-class classification. Input: one passage written by an LLM. Output: which LLM
  wrote it. Chance is 5.6%.
- The 18 labels are in `src/name_that_llm/utils/data.py:11` (`LABELS`). Four Claude models,
  four Gemini models, two GLM models, five GPT models, Kimi K3 and Qwen 3.8 Max.
- Key insight: all models answer the same prompts, so the **style** of a passage identifies its
  author, not its meaning. Methods built for meaning (lowercasing, stopword removal, TF-IDF,
  frozen GloVe or fastText) lose signal. Fine-tuned models that see raw text do best.
- The course assignment is in `nlp1-student/` (a copy of the course repo). Part 3 of the
  assignment is about LLMs as classifiers, LoRA fine-tuning, and out-of-distribution tests.

## 2. Repo rules (from `.AGENTS`)

- Do not add tests unless asked.
- Write in plain technical English (ASD-STE 100). No fluff, no idioms.
- Create and push atomic commits while working. Work on a branch, not on `main`.
- `blog/style-not-semantics.md` is human-written. Never write into it.

## 3. Two datasets

| | Small (competition) | Open Pool (big data) |
|---|---|---|
| Size | 4,818 passages, 282 prompts | 212,623 passages, 35,573 prompt groups |
| Location | `data/` (git-ignored) | `big-data-approach/data/` (git-ignored) |
| Download | `uv run python scripts/download_data.py` | By hand from Kaggle: `crtproduction/name-that-llm-open-pool` (CC BY-SA 4.0), about 220 MB zip |
| File | `data/folds.csv` | `big-data-approach/data/raw/open-pool/ntl_open_pool.parquet` |

Open Pool facts:
- Columns used so far: `id`, `text`, `model` (the label), `lab`, `prompt_canon`, `prompt_group`,
  `source_dataset`, `n_words`. Median passage length 102 words.
- 1,925 passages have an empty `prompt_canon`. Group those by `prompt_group`.
- The data is **not** on the local Mac yet. A Kaggle API token is needed to download it
  (`kaggle.json` is git-ignored; never commit it).

**Always split by prompt.** All passages of one prompt must stay in one split. Otherwise the
model learns the prompt, not the author, and scores are too high.

## 4. Existing splits for the Open Pool

1. `big-data-approach/prepare.py`: one 80/10/10 train/val/test split from a SHA-256 hash of
   `prompt_canon`. Writes `big-data-approach/data/pool.parquet` with a `split` column. It can be run from any
   folder. Caveat: the 1,925 passages
   with an empty `prompt_canon` all get the same hash, so they all land in one split.
2. `big-data-approach/make_folds.py`: 5 prompt-grouped, label-balanced folds (seed 42), in the
   same `folds.csv` format as the small data. Run it from the repo root.

## 5. Results so far (the numbers to beat)

| System | Data | Split | Val acc | Test acc | Macro F1 |
|---|---|---|---|---|---|
| Log-linear + token-indicator (BPE 8k) | Small | 5-fold CV | 0.304 | | 0.282 |
| MLP + token-indicator | Open Pool | 5-fold CV | 0.448 | | 0.414 |
| Log-linear + token-indicator | Open Pool | 5-fold CV | 0.356 | | 0.281 |
| **DistilRoBERTa fine-tuned, 3 epochs** | Open Pool | `prepare.py` split | 0.519 | **0.534** | 0.488 (test) |

- DistilRoBERTa: `big-data-approach/distilroberta/finetune_transformer.py`. Results:
  `big-data-approach/distilroberta/results_transformer_full.json`. Settings: max length 256 tokens, batch 32, lr 5e-5, AdamW,
  linear schedule with 6% warm-up, 169,184 training passages, 3.6 hours on an Apple M5.
- **Comparability:** that script scores a random sample of **5,000** val and test rows
  (`--eval-size 5000`, seed 42), not the full splits. Use the same split and the same sample, or
  score both models on the full split.
- Full write-up of all experiments: `findings.md` (Section 4 is the Open Pool).

## 6. The new experiment: Qwen3-8B with LoRA

Goal: a baseline for a LoRA fine-tune of Qwen3-8B on the Open Pool, compared with
DistilRoBERTa (test accuracy 0.534).

Two possible set-ups:

1. **Classification head (recommended for the baseline).** `AutoModelForSequenceClassification`
   on `Qwen/Qwen3-8B-Base` with LoRA (`peft`, `task_type="SEQ_CLS"`). The new 18-way head must
   be fully trainable (`modules_to_save=["score"]`). Set `pad_token_id` on the model config.
   This setup needs one forward pass per passage and no answer parsing, and it gives
   probabilities, so log loss can be reported. It is the closest match to the DistilRoBERTa
   script, so it can reuse most of that script.
2. **Generative (as in the course).** Supervised fine-tuning so that the chat model answers with
   a letter A–R. The course script is `nlp1-student/part3/utils/fine_tuning.py` (TRL
   `SFTTrainer`, LoRA r from args, alpha 16, dropout 0.05, targets `q_proj k_proj v_proj o_proj`,
   lr 2e-4, 1 epoch, bf16). Prompt formats, the letter mapping (`LETTERS`, `LETTER_OF`) and
   `parse_answer()` are in `prompt creation/make_prompts.py`. Its paths point at the small
   data, so they must change for the Open Pool.

Suggested first settings: bf16, LoRA r 16, alpha 32, dropout 0.05, all linear projection
layers as targets, lr 1e-4 to 2e-4, 1 epoch, max length 256 (as DistilRoBERTa), gradient
checkpointing. Start with a small subset (for example 20k passages) to test the pipeline and
the speed, then run the full training set.

Cost estimate (rough): about 30M training tokens per epoch at 256 tokens maximum. On one A100 or
H100 that is a few GPU-hours per epoch. One split first; 5-fold CV costs 5 times more.

## 7. Dependencies: things to change

- `pyproject.toml` installs **CPU-only torch** (`[tool.uv.sources] torch = { index = "pytorch-cpu" }`).
  On a GPU machine this must change, or the run uses no GPU.
- `peft` and `datasets` are not dependencies yet (TRL also, if set-up 2 is used). Add them.
- `transformers>=4.51` is already required; Qwen3 needs at least 4.51.
- Python 3.12 or 3.13, managed with `uv`.

## 8. Compute: Snellius

The run needs a GPU. Snellius is the Dutch national supercomputer (SURF). The course's Snellius
guide gives these rules:

- Login nodes: only edit files, move data and submit jobs. No installs, no heavy work; anything
  over 15 minutes is killed. Installs go in a CPU job (`rome`, 16 cores, 16 SBU/h).
- Costs: A100 128 SBU/h, H100 192 SBU/h, `gpu_mig` (1/8 A100, too small for 8B) 64 SBU/h. Jobs
  are billed in whole slices (A100: 1 GPU + 18 cores + 120 GiB); one core over doubles the price.
  Students: at most 2 jobs at the same time. `accinfo` shows the budget.
- Storage: datasets on `/scratch-shared/$USER` (14 days), copied to `$TMPDIR` in the job. Code and
  results in `$HOME` (200 GiB, kept).
- Never run an AI agent on the cluster.
- Our account (`scur0831`) cannot write to the course project space `/projects/0/gusr0466`
  (group `prjs0466`). The GPU budget is probably the account `gpuuva089`.

Set-up used here (see `README.md`): uv environment in `~/big-data-name-that-llm/qwen3-lora/venv`,
installed by `jobs/setup.job`, with torch 2.9.0+cu128 (the course environment uses the same CUDA
version). Data and weights on `/scratch-shared/$USER/big-data-name-that-llm/`.

## 9. Open questions for the user

- Classification head or generative set-up?
- `prepare.py` split (direct comparison with DistilRoBERTa) or the 5 folds of `make_folds.py`?
- A100 or H100 partition, and how many SBUs can this run use?
