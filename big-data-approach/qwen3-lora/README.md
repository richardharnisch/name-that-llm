# Qwen3-8B with LoRA

Fine-tune `Qwen/Qwen3-8B-Base` with LoRA and an 18-way classification head on the Open Pool.
The aim is to compare it with the DistilRoBERTa baseline in `../distilroberta/` (test accuracy 0.534).
For the full context, see `handoff.md`.

To keep the comparison fair, `train.py` uses the same split (`../prepare.py`), the same label order
and the same 5,000-row val and test samples (seed 42) as the DistilRoBERTa script. It also reports
log loss and can save the class probabilities.

## Files

| File | What |
|---|---|
| `train.py` | Training and scoring script (LoRA r 16, alpha 32, all linear layers, bf16, gradient checkpointing) |
| `requirements.txt` | Packages for Snellius: torch 2.9.0 with CUDA 12.8 (separate from the repo's CPU-only `pyproject.toml`) |
| `jobs/setup.job` | One-time setup as a CPU job on `rome`: environment, data, split, model weights |
| `jobs/train_8b.job`, `jobs/train_14b.job` | 3-epoch training runs on `gpu_h100`, with a checkpoint every quarter epoch; resubmit to resume |
| `run_training.sh` | Submits both training runs |
| `prior_correction.py` | Balanced-accuracy decision rule (argmax p/prior) for a finished run's predictions; runs on a laptop |
| `speedtest.py` | Training and scoring speed per batch setting (gradient checkpointing on/off, micro-batch size): passages/s, peak memory, MFU |
| `jobs/speedtest.job` | Runs `speedtest.py` for one model on `gpu_h100` |
| `run_speedtests.sh` | Submits the setup job (for the 14B weights) and the speed tests for 8B and 14B |
| `results/` | Result JSON per run (committed) |
| `logs/` | Slurm output per job |

## Storage on Snellius

Large files do not go into the repo. Following the course's Snellius guide, data and model
weights go on scratch, and the environment and outputs go in the home folder:

```
/scratch-shared/$USER/big-data-name-that-llm/   (scratch: files are deleted after 14 days)
├── data/raw/open-pool/ntl_open_pool.parquet   Kaggle download
├── data/pool.parquet                          the split from ../prepare.py
└── hf-cache/                                  Qwen3-8B-Base weights (about 16 GB)

~/big-data-name-that-llm/                      (home: kept)
└── qwen3-lora/
    ├── venv/                                  Python environment (uv, about 6 GB)
    ├── <run>-adapter/                         LoRA adapter and head per run
    └── <run>-predictions.npz
```

Each training job copies `pool.parquet` to the node's `$TMPDIR` first. The weights load directly
from scratch. If scratch has deleted the files, submit `jobs/setup.job` again; it downloads only
what is missing. To use other folders, set `WORK_DIR` or `SCRATCH_DIR` and pass them to both jobs:
`sbatch --export=ALL,WORK_DIR=... ...`.

The environment uses uv, not the course's conda set-up, so the package versions match the local
`uv` set-up. It is installed inside a job, because login nodes must not install packages or run
for more than 15 minutes.

## Steps on Snellius

Run all commands from the repo root on a login node, with no environment active.

```sh
git pull
# Kaggle token in ~/.kaggle/kaggle.json, then: chmod 600 ~/.kaggle/kaggle.json
sbatch big-data-approach/qwen3-lora/jobs/setup.job        # about 20-30 min on rome, under 16 SBU
tail -f big-data-approach/qwen3-lora/logs/qwen3-setup-*.out   # wait for "Setup done"
sbatch big-data-approach/qwen3-lora/jobs/train_20k.job    # about 20 min on an H100, about 65 SBU
squeue -u $USER
tail -f big-data-approach/qwen3-lora/logs/qwen3-20k-*.out
```

## Training runs (8B and 14B, 3 epochs each)

```sh
bash big-data-approach/qwen3-lora/run_training.sh
```

Both runs use all 169,184 training rows, no gradient checkpointing, micro-batch 16 and 2 micro-batches
per optimizer step (32 passages per step), lr 1e-4 with 6% warm-up and a linear decrease to 0 over
the 3 epochs. The 14B run splits batches over 3,200 padded tokens, to stay below the GPU memory limit.

Every quarter epoch, `train.py` scores the 5,000-row val sample, adds a line to
`results/<run>-history.jsonl` and saves a checkpoint in `~/big-data-name-that-llm/qwen3-lora/runs/<run>/`.
At the end it scores the test sample once, with the best checkpoint by val accuracy, and writes
`results/<run>.json` and `results/<run>-predictions.npz`.

- To see the learning curve during the run: `cat big-data-approach/qwen3-lora/results/<run>-history.jsonl`.
  If val log loss rises for two or more scores in a row, the model overfits.
- To stop early: `scancel <job id>`. The best checkpoint stays in the run folder.
- If a job stops before the end (time limit, node failure), submit the same job again. It resumes from
  the last checkpoint, with the same data order and the same result as an uninterrupted run.

Expected: 8B about 3.2 h (about 615 SBU), 14B about 5 h (about 950 SBU), from the speed tests.

## Speed tests

```sh
bash big-data-approach/qwen3-lora/run_speedtests.sh
```

Results: `results/speedtest-<model>.jsonl` and a table at the end of each log. The larger model is
`Qwen/Qwen3-14B-Base`: the Qwen3.5 base models need transformers 5, and there is no Qwen3-32B base.

## Results

| Run | Train rows | Epochs | Val acc | Test acc | Test macro F1 | Test log loss | H100 time |
|---|---|---|---|---|---|---|---|
| `qwen3-8b-lora-20k` | 20,000 | 1 | 0.472 | 0.458 | 0.395 | 1.452 | 19 min (11.7 min training) |

The 20k run used an earlier version of `train.py` and the job `jobs/train_20k.job` (commit `76404ca`):
gradient checkpointing on, no checkpoints, test scored after training.

For comparison, DistilRoBERTa: 0.301 test accuracy on the same 20k rows (1 epoch), 0.534 on all rows (3 epochs).

## Checks done

Checkpoints and resume (CPU, tiny random Qwen3 model, fake data with a planted label word, 3 epochs):

- A run stopped 6 times by `--max-hours` (also within an epoch) and resumed each time gives exactly the
  same val history, best checkpoint and test score as an uninterrupted run.
- `--max-tokens 64` (most batches split) gives the same result as no cap, up to rounding (2e-7 in log loss).

Earlier checks:

On a Mac (CPU), with the tiny random model `trl-internal-testing/tiny-Qwen3ForCausalLM`:

- On random labels, the script runs end to end and saves the results, predictions and adapter.
  Accuracy is at chance, as it should be.
- On fake data in which one word gives the label, test accuracy goes from chance to 0.94 in
  3 epochs. The LoRA layers and the head therefore learn.

These checks do not test the GPU code path (bf16 autocast) or the memory use of the 8B model.
The 20k job tests those.
