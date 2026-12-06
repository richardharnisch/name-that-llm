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
| `requirements.txt` | Packages for the GPU machine (separate from the repo's CPU-only `pyproject.toml`) |
| `setup_snellius.sh` | One-time setup on a Snellius login node: environment, data, split, model weights |
| `jobs/train_20k.job` | Slurm job: 20k training passages, 1 epoch (pipeline and speed test) |
| `results/` | Result JSON per run (committed) |
| `logs/` | Slurm output per run |

Large files do not go into the repo. They go into a work folder in the Snellius home folder,
shared by all big-data experiments:

```
~/big-data-name-that-llm/
├── hf-cache/          Hugging Face model cache (Qwen3-8B-Base, about 16 GB), shared
└── qwen3-lora/        this experiment
    ├── venv/          Python environment (about 3 GB)
    ├── <run>-adapter/ LoRA adapter and head per run
    └── <run>-predictions.npz
```

Check the free space with `myquota` (about 25 GB is needed). To use another folder, set `WORK_DIR`
before the setup script and pass it to the job: `sbatch --export=ALL,WORK_DIR=$WORK_DIR ...`.
The course project space `/projects/0/gusr0466` is only open to members of group `prjs0466`.

## Steps on Snellius

```sh
git clone https://github.com/richardharnisch/name-that-llm.git && cd name-that-llm
git checkout big-data-accuracy
# put the Kaggle token in ~/.kaggle/kaggle.json, then: chmod 600 ~/.kaggle/kaggle.json
bash big-data-approach/qwen3-lora/setup_snellius.sh
sbatch big-data-approach/qwen3-lora/jobs/train_20k.job
squeue -u $USER
tail -f big-data-approach/qwen3-lora/logs/qwen3-20k-*.out
```

## Checks done

On a Mac (CPU), with the tiny random model `trl-internal-testing/tiny-Qwen3ForCausalLM`:

- On random labels, the script runs end to end and saves the results, predictions and adapter.
  Accuracy is at chance, as it should be.
- On fake data in which one word gives the label, test accuracy goes from chance to 0.94 in
  3 epochs. The LoRA layers and the head therefore learn.

These checks do not test the GPU code path (bf16 autocast) or the memory use of the 8B model.
The 20k job tests those.
