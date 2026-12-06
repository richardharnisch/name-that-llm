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
| `jobs/train_20k.job` | Training job on `gpu_h100`: 20k training passages, 1 epoch (pipeline and speed test) |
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

For comparison, DistilRoBERTa: 0.301 test accuracy on the same 20k rows (1 epoch), 0.534 on all rows (3 epochs).

## Checks done

On a Mac (CPU), with the tiny random model `trl-internal-testing/tiny-Qwen3ForCausalLM`:

- On random labels, the script runs end to end and saves the results, predictions and adapter.
  Accuracy is at chance, as it should be.
- On fake data in which one word gives the label, test accuracy goes from chance to 0.94 in
  3 epochs. The LoRA layers and the head therefore learn.

These checks do not test the GPU code path (bf16 autocast) or the memory use of the 8B model.
The 20k job tests those.
