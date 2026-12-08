# Part 3: Name That LLM with Qwen3.5

Two LLMs classify a passage by naming the model that wrote it: **Qwen3.5-0.8B** and
**Qwen3.5-4B**. They come from one family: the same tokenizer, chat template, layer layout and
post-training recipe, in two sizes (0.75B and 4.21B language-model parameters). A score
difference between them can be attributed to size. Both answer with thinking disabled.

This follows Part 3 of the course (`nlp1-student/part3/`): zero-shot and few-shot prompting,
LoRA fine-tuning, and robustness tests (domain shift, paraphrases, and one more stress test of
our own). The predictions and scores of every run are saved in the formats of Part 1
(`cv_metrics.json`, predictions parquet), so the ROPE comparison in `scripts/results.py`, the
error analysis, and the confusion-matrix script read them without changes.

The code runs on a CPU (slow, for checks) and on one A100 on Snellius.

## Setup

```sh
uv sync --project llm           # separate environment: transformers 5, torch (CUDA 12.8)
uv run --project llm python -m nltk.downloader punkt_tab   # for DIPPER
uv run --project llm ntl-llm sets                           # build the evaluation sets
uv run --project llm ntl-llm check qwen3.5-0.8b             # tokens and prompt lengths
uv run --project llm ntl-llm check qwen3.5-0.8b --model-load --passages 8  # + batching check
```

Run the commands from the repository root so they can find `data/` and `artifacts/`.

### Snellius baseline job

From the repository root on the Snellius login node, install the locked environment,
prepare the folds if needed, and submit the 0.8B baseline job.

```sh
uv sync --locked --project llm
if [ ! -s data/folds.csv ]; then
    uv run --locked ntl-download --data-only
fi
sbatch llm/snellius/ntl-qwen-0.8b.sbatch
```

The job runs `zs`, `fs1`, and `lora` on all five folds. Slurm writes
`ntl-qwen-08b-<job-id>.out` in the submission directory. The experiment files go to
`artifacts/llm/runs/qwen3.5-0.8b/`.

To also evaluate the typography and DIPPER sets, pass the set names. The job
prepares those sets if they are missing.

```sh
sbatch --time=10:00:00 llm/snellius/ntl-qwen-0.8b.sbatch folds typography paraphrase-dipper
```

Set `PROJDIR` to a writable project directory before submission to store the model and
package caches there. For additional jobs, see `llm/snellius/`.

### Full comparison with checkpoint selection

```sh
sbatch --export=ALL,REPO="$PWD" llm/snellius/qwen-0.8b-full.sbatch
```

This runs six Qwen3.5-0.8B systems on the five original folds, typography, and DIPPER.
The job uses the prepared Part 3 environment and builds the two robustness sets if needed.

| Experiment | Settings |
|---|---|
| `zs` | Zero-shot A–R multiple choice |
| `fs1-matched`, `fs2-matched`, `fs3-matched` | One, two, or three examples per label. Each count adds examples to the same seeded list for each label. |
| `head-selected` | Frozen Qwen plus a linear head, up to 20 epochs at learning rate `1e-3` |
| `lora-head-selected` | Qwen plus rank-16 LoRA and the linear head, up to 10 epochs at learning rate `2e-4` |

For each outer fold, the two trained systems reserve about one fifth of the training rows
in whole prompt groups. They select the checkpoint with the highest accuracy on these
prompts, using lower log loss to break ties. Training stops after four epochs without
improvement. The selected checkpoint then scores the outer fold and its edited passages.
Each fold's metrics record the selected epoch and the inner validation score.

Outputs go to `artifacts/llm/full-study/job-<job-id>/{runs,adapters}/`. Set `NTL_RUN_ROOT`
to a previous run directory to reuse its matching checkpoints after an interrupted job.

### Follow-up jobs on Snellius

Submit from the repository root. Replace `12345678` with the full comparison job ID.

```sh
full_run=artifacts/llm/full-study/job-12345678
sbatch llm/snellius/qwen-ood-and-robustness.sbatch "$full_run" lora-head-selected
sbatch llm/snellius/qwen-prompt-controls.sbatch
sbatch llm/snellius/qwen-lora-rank-comparison.sbatch "$full_run"
```

1. **Domain shift and robustness.** Pass the Qwen experiment you choose from the full
   comparison. The job evaluates that system on `ood-train-regen`, reusing the exact
   checkpoints for a trained system. It also scores the Part 1 BPE-8000 logistic regression
   on the original folds and on the same OOD, typography, and DIPPER rows as Qwen.
   Keep the typography and DIPPER CSVs from the full comparison. This job uses both locked
   environments (`uv sync --locked` and `uv sync --locked --project llm`) and the raw v7
   passages (`uv run --locked ntl-download --data-only`). It uses the Part 1 checkpoints
   under `artifacts/rope/log-linear-token-indicator` when available, or trains the same
   baseline on the CPU. Set `PART1_RUN_DIR` to use a different local copy of those checkpoints
   with their tokenizers and validation samples.
2. **Prompt controls.** Run `zs-detailed` against `zs` for instruction wording, and
   `fs1-shuffled` and `fs1-seed1` against the original `fs1` for demonstration order and
   choice. Use the existing `zs` and `fs1` fold results from the baseline run. This job can
   run independently of the full comparison.
3. **LoRA rank.** Train rank 4 with the same classification head and checkpoint selection
   as rank 16. The job keeps the LoRA scale (`alpha / rank`) at 2 in both cases.
   Compare the five outer-fold scores, training time, peak GPU memory, and trainable
   parameter count with the full study's rank-16 result.

Outputs are under `artifacts/llm/{ood-and-robustness,prompt-controls,lora-rank-comparison}/job-<job-id>/`.

## The experiment

- **Task:** 18-way classification; chance is 5.6%. The folds are the Part 1 folds
  (`data/folds.csv`): 4,818 passages, 282 prompts, whole prompts in one fold.
- **Prompt:** multiple choice. The system message lists the 18 labels as options (A) to (R);
  the user message holds the passage. Scoring reads the probability of each answer letter from
  one forward pass at the end of the prompt, so every passage gets a full distribution over the
  labels and no answer is unparseable. The `zs-name` variant instead asks the model to generate
  the label name, which is parsed from the text; answers that name no single label are invalid.
- **Per fold:** demonstrations (few-shot) or the LoRA adapter come from the training part of
  that fold. The fold's validation passages are then classified by the system that did not see
  their prompt. Reported per-fold scores are means over the 5 folds.
- **Calibration:** content-free passages (`N/A`, empty, `[MASK]`) measure the bias of the prompt over
  the 18 options (the (A) prior is about 0.5 for the 0.8B model). The letter probabilities
  divided by that prior are saved as `calibrated_*`, next to the raw scores.

### Evaluation sets

| Set | Rows | What it tests |
|---|---|---|
| `folds` | 4,818 | The cross-validation passages (in-distribution) |
| `ood-train-regen` | 684 | Prompt-source shift: 150 prompts outside `folds.csv`, answered by all 18 models. Balanced to 38 passages per label. |
| `ood-kimi-nothink` | 227 | Generation-setting shift for one label: kimi-k3 with its reasoning turned off. Predicted by the fold that holds its prompt. |
| `typography` | 3,301 | Surface perturbation: em dashes, curly quotes and Markdown emphasis removed (these differ strongly between model families). |
| `truncate-50`, `truncate-25` | 4,309 / 4,818 | A short quoted snippet of the passage. |
| `paraphrase-dipper` | ~900 | Paraphrastic variation: DIPPER rewrites 10 passages per fold and label; 5 folds x 18 labels x 10. |

Only passages that a perturbation actually changed are kept, so the consistency scores count
real matches. Build them with `ntl-llm sets` and `ntl-llm paraphrase`.

### Named experiments

`ntl-llm list` prints the current registry. Each experiment answers a question of
`nlp1-student/part3/project.ipynb`:

| Question | Experiments |
|---|---|
| Q1 prompting | `zs` (main), `zs-minimal`, `zs-detailed`, `zs-name`, `zs-name-sample`, `fs1` (main), `fs1-shuffled`, `fs1-seed1`, `fs1-seed2`, `fs1-inline`, `fs2`, `fs4` |
| Q2 fine-tuning | `lora` (main), `head`, `lora-head`, `lora-r4`, `lora-r64`, `lora-attention`, `lora-full-attention`, `lora-2ep`, `lora-letters`, `full` (full fine-tuning, 0.8B only) |
| Q3 comparison | all, through the Part 1 ROPE script |
| Q4 robustness | `zs`, `fs1`, `lora` on every evaluation set |

The sampling analysis needs no sampled generations: for each of 9 temperature and top-p
settings, one forward pass gives the exact probability that a sampled answer token is the
correct letter (`expected_accuracy@...`) or any letter (`expected_valid@...`).

### Shared prompt-builder experiments

The 14 variants from [Prompt creation](../prompt%20creation/README.md) run through the
same inference and evaluation pipeline. Each command takes the variant name as the experiment.

```sh
uv run --project llm ntl-llm run qwen3.5-0.8b zero-shot-mcq
uv run --project llm ntl-llm run qwen3.5-0.8b few-shot-chat --shots 1 --order interleaved --seed 0
uv run --project llm ntl-llm run qwen3.5-0.8b zero-shot-reasoning
```

The runner builds these prompts directly from each fold, so no JSONL export is needed.
`ntl-llm list` shows their names. The shot count, order, and seed use the same meanings and
defaults as the exporter, and relevant settings become part of the output directory name.
For example, the few-shot command writes to
`artifacts/llm/runs/qwen3.5-0.8b/few-shot-chat_interleaved_1shot_seed0/folds/`.
They default to `folds`. Use `--sets` to select another prepared evaluation set.

The runner maps the assignment's A–R options to the standard project label order. It
scores the next-token letters for direct-answer variants. `zero-shot-reasoning` and
`claude-prompt-2` generate text and are scored by their final `Answer: <letter>` line.
The nearest-neighbour variant chooses demonstrations per passage and therefore reports
raw scores only. The `agent-notes`,
`agent-notes-few-shot`, and `1star-shot` variants use material from `train_regen` and
require a separate held-out set for that prompt-source shift comparison.

### Fine-tuning

LoRA on the answer letter only: the loss is the next-token cross-entropy at the end of the
zero-shot prompt, so the model is never trained to reproduce the passage. Target modules cover
the Gated DeltaNet layers; the tutorial's `q/k/v/o` set reaches only the 6 full-attention layers
of the 24 in Qwen3.5-0.8B (`lora-full-attention` measures what that costs). Adapters are saved
per fold under `artifacts/llm/adapters/` and reused by later runs of the same experiment.

### Classification heads

`head` trains an 18-class linear layer with Qwen frozen. `lora-head` trains that layer
jointly with the rank-16 LoRA adapters. Both use the same zero-shot inputs and last
unpadded hidden state as `lora`. Their cross-entropy uses the learned class scores.
The run outputs keep the same label order and report accuracy, macro-F1, and log loss.

From the repo root on Snellius, submit the fold 0 comparison after preparing the
Part 3 environment and folds.

```sh
sbatch --export=ALL,REPO="$PWD" llm/snellius/q2-head-0.8b.sbatch
```

Pass `0 1 2 3 4` after the script name to run all five folds. Matching fold checkpoints
are reused. Results are saved under `artifacts/llm/runs/qwen3.5-0.8b/{head,lora-head}/folds/`.

### Training-subset diagnostic

The overfit job trains `head` and then `lora-head` on the same balanced sample from the
training folds. It scores the same passages after training. The default sample holds
eight passages per label (144 total), drawn from the training side of fold 0. Both
configurations run for 20 epochs at the original learning rate of `2e-4`.

```sh
sbatch --export=ALL,REPO="$PWD" llm/snellius/q2-overfit-0.8b.sbatch
```

Append `--epochs 40 --learning-rate 5e-4` to change the budget for both configurations.
Each job writes training accuracy, log loss, training history, and predictions under
`artifacts/llm/overfit/qwen3.5-0.8b/job-<job-id>/`. Use the validation runs for
generalization scores.

## Outputs

Per model, experiment and set, under `artifacts/llm/runs/<model>/<experiment>/<set>/`:

- `predictions.parquet` - one row per passage: the label, the prediction, the confidence, the
  18 label log-probabilities, the calibrated prediction, the option mass, the greedy answer,
  and the expected-accuracy columns. The Part 1 column names are kept.
- `fold-K/metrics.json` - the scores of that fold, the token count, the seconds, and the peak
  GPU memory of training and inference.
- `cv_metrics.json` - the per-fold scores, means, the resource record, the settings (model
  revision, experiment, demonstration IDs, the content-free label probabilities), and the pooled
  classification report.

## Analysis commands

```sh
# ROPE comparison against the Part 1 and Part 2 runs (repository root):
uv run python scripts/results.py artifacts/llm/runs/qwen3.5-0.8b/lora/folds \
    artifacts/rope/log-linear+token-indicator --rope 0.01

# Consistency of one system under the perturbation sets:
uv run --project llm ntl-llm consistency \
    artifacts/llm/runs/qwen3.5-0.8b/zs/folds/predictions.parquet \
    artifacts/llm/runs/qwen3.5-0.8b/zs/typography/predictions.parquet \
    artifacts/llm/runs/qwen3.5-0.8b/zs/paraphrase-dipper/predictions.parquet \
    --output artifacts/llm/consistency-0.8b-zs.json
```

## Notes and known limits

- Model revisions are pinned in `ntl_llm/models.py`; the content-free calibration and the
  option-format answers follow Zhao et al. (2021), "Calibrate Before Use".
- A DIPPER paraphrase is partly DIPPER's own text. If the label changes after paraphrasing, the
  classifier may be following DIPPER's style. The consistency numbers should be read with the
  paraphrase quality report (`paraphrase-dipper-quality.json`) next to them.
- `ood-kimi-nothink` has one label, so its macro F1 is computed over that label only.
- The 4B few-shot prompts are about 3.6k tokens (fs1) to 12.7k tokens (fs4); batching is
  token-budgeted, not row-counted, to keep memory flat.
- Expected cost of the full experiment on one A100: about 5-8 GPU hours for the 0.8B model and
  about 30-40 for the 4B model. The job scripts request that.
