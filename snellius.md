# Snellius

> **Cluster-only document.** This covers everything that runs on Snellius. For
> local development and testing, see [`README.md`](README.md).

## First login

Change your password at the [SURF user portal](https://portal.cua.surf.nl/) before doing anything else.

## Connect

```bash
ssh -X scur____@snellius.surf.nl
```

Replace `scur____` with your username. For password-less login, add your SSH public key at the SURF user portal under **Keys**.

To use GitHub on Snellius, you also need to add Snellius's SSH key to your GitHub account (Settings → SSH keys).

## Key rule: login nodes

When you SSH in, you land on a **login node** — a shared CPU machine. Anything over 15 min gets killed automatically.

- **Do:** edit files, move data, submit/watch jobs
- **Don't:** train, install packages, run anything heavy

Everything real goes in a job script submitted with `sbatch`.

## SBUs (your budget)

`SBUs = resources × hours × weight`

| Resource | SBU/h |
|---|---|
| CPU core (rome) | 1 |
| A100 GPU | 128 |
| H100 GPU | 192 |

You pay for **whole slices** — one A100 slice is 1 GPU + 18 cores + 120 GiB. Going 1 core over a slice doubles the price.

Student account limits: max **2 jobs in parallel**, max 4 GPUs / 72 CPU cores / 480 GB RAM.

Check your budget:
```bash
accinfo              # total budget and what's left
budget-overview -p gpu
sacct -j JOBID -o "JobID,Elapsed,MaxRSS"   # what one job used
```

**Never run an AI agent on the cluster.** You are personally responsible for any SBUs spent.

## GPU partitions

| Partition | What it is | Use for |
|---|---|---|
| `gpu_mig` | 1/8 A100, 64 SBU/h | Debugging, course assignments — use this first |
| `gpu_a100` | 40 GiB A100, 128 SBU/h | Real training (only if gpu_mig is full) |
| `gpu_h100` | 94 GiB H100, 192 SBU/h | Large models only |

Start small (`gpu_mig`), move up only when needed. Test jobs under 1 hour start faster.

## Storage

| Location | Size | Kept | Use for |
|---|---|---|---|
| `$HOME` | 200 GiB | Forever | Code, results |
| `/scratch-shared/$USER` | 8 TiB | 14 days | Datasets |
| `$TMPDIR` (default) | 8 TiB | 6 days | Job temp files |
| `$TMPDIR` (`--constraint=scratch-node`) | ~1.6 TB/GPU | Job end | Fastest I/O |

Set up scratch:
```bash
mkdir -p /scratch-shared/$USER
myquota    # check usage
```

**Always load datasets from scratch, not from home.** When many students read from home simultaneously it becomes a bottleneck. Copy data to `$TMPDIR` at the start of your job:

```bash
cp -r /scratch-shared/$USER/data "$TMPDIR/"
# or use --data_dir $TMPDIR if the assignment supports that flag
```

Copy results **before the job ends** — scratch is not backed up and gets wiped.

## Transferring files

```bash
# laptop → Snellius
rsync -av ./data/ scur____@snellius.surf.nl:/scratch-shared/scur____/data/

# Snellius → laptop
rsync -av scur____@snellius.surf.nl:~/results/ ./results/
```

Use `rsync` over `scp` for large datasets — it can resume if interrupted and only copies what changed.

## Environment (per assignment repo)

Snellius provides Anaconda through a module, but the **base module environment
does not include PyTorch**. Each assignment repo ships its own
`conda_environment.yaml`; the environment name comes from its `name:` field
(e.g. `env`). You do not need to clone any other repository.

**Install the environment inside a job**, not on the login node: it takes
20–30 min, while anything on the login node is killed after 15 min. Save
`install_environment.job` in the repo root:

```bash
#!/bin/bash
#SBATCH --partition=rome
#SBATCH --job-name=InstallEnvironment
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=slurm_output_%A.out

module purge
module load 2025
module load Anaconda3/2025.06-1

cd "$SLURM_SUBMIT_DIR"
conda env create -f conda_environment.yaml
```

Installing needs no GPU: the CUDA libraries are installed as plain files and are
exercised later on a GPU node (see [Verify the install](#verify-the-install)).
This makes a CPU partition like `rome` cheaper than `gpu_mig`.

`rome` bills shared jobs in 1/8-node units — 16 cores on a 128-core node — so a
1-core request is still charged as 16. That is why the job asks for 16; it costs
the same as asking for 1.

Submit and watch:

```bash
sbatch install_environment.job
squeue -u $USER                     # ST: PD (pending) → R (running)
tail -f slurm_output_<jobid>.out
```

Every job/session then activates the environment with:

```bash
module purge
module load 2025
module load Anaconda3/2025.06-1
source activate env
```

If the install is interrupted, re-run `sbatch install_environment.job`. If a
package is corrupted, delete it from `~/.conda/pkgs/`; if the env exists with
errors, delete `~/.conda/envs/env` and retry.

**Do not have the conda environment activated on the login node when you submit a job** — this can cause package import errors on the compute node.

### Verify the install

On the login node (activation only — login nodes have no GPU):

```bash
source activate env
python -c "import sys, torch; print(sys.version.split()[0], torch.__version__)"
```

Expected versions are those in the repo's `conda_environment.yaml` (assignment 0:
Python `3.12.13`, torch `2.9.0`, possibly printed as `2.9.0+cu128`).
`torch.cuda.is_available()` is `False` here. To check
the GPU, save `check_environment.job` and submit it:

```bash
#!/bin/bash
#SBATCH --partition=gpu_mig
#SBATCH --gpus=1
#SBATCH --job-name=CheckEnvironment
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=9
#SBATCH --time=00:05:00
#SBATCH --output=slurm_output_%A.out

module purge
module load 2025
module load Anaconda3/2025.06-1

source activate env
srun python -uc "import torch; print('GPU available?', torch.cuda.is_available())"
```

`slurm_output_<jobid>.out` should contain `GPU available? True`.

## Training job template

```bash
#!/bin/bash
#SBATCH --partition=gpu_mig
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=9
#SBATCH --time=01:00:00
#SBATCH --job-name=train
#SBATCH --output=slurm_output_%A.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=<your_email>

module purge
module load 2025
module load Anaconda3/2025.06-1

cd "$HOME/<your_repo>"
source activate env

# copy dataset to scratch (required)
cp -r /scratch-shared/$USER/data "$TMPDIR/"

srun python -u train.py --data_dir "$TMPDIR/data"

# copy results back before job ends
cp -r "$TMPDIR/results" "$HOME/runs/"
```

For `gpu_a100`, change `--cpus-per-task=9` → `18` and partition accordingly.

Submit and monitor:
```bash
sbatch job.sh
squeue -u $USER              # queue status
squeue -u $USER --start      # estimated start time
tail -f slurm_output_<jobid>.out
scancel <jobid>              # cancel if stuck
scancel -u $USER             # cancel all your jobs
```

## Interactive sessions

For quick debugging on a real GPU without going through the full queue:

```bash
srun --partition=gpu_mig --gpus=1 --ntasks=1 --cpus-per-task=9 --time=00:30:00 --pty bash -i
```

Once on the compute node, load the modules and activate the environment manually (`source activate env`). **Do not leave interactive sessions running** after you're done — idle GPUs still cost SBUs.

## Workflow (per assignment)

1. On your laptop: implement, test locally, commit and push
2. On Snellius: `git pull` to get your latest code
3. Submit your job: `sbatch job.sh`
4. After job: `git add results && git commit && git push` to save results

Write device-agnostic code so it works both locally and on Snellius:
```python
device = "cuda" if torch.cuda.is_available() else "cpu"
```

## Monitoring GPU utilization

```bash
slurm_jobmonitor <jobid>   # SSH into the node running your job
# then inside that session:
nvtop                      # live GPU utilization
```

## Remote development

You can connect VSCode or PyCharm directly to Snellius via SSH so edits save remotely. Note: the IDE connects to the login node, so you still submit jobs via SLURM — do not run code in the IDE terminal for more than 15 min.

## Good practices

- Test with `--time=00:30:00` first — short jobs queue faster
- Set time limit to expected runtime + ~20%
- Cancel stuck jobs early: `scancel <jobid>` — idle GPUs still cost SBUs
- Always use scratch for datasets, not home
- Use `python -u` / `srun python -u` for live log output
- Check `which python` in your job — it should point under the Anaconda3 module path

## Troubleshooting

**Connection refused** — try the [UvA VPN](https://student.uva.nl/en/topics/vpn) first. If that doesn't work, Snellius may be down; usually resolves in 2–3 hours.

**No slurm output file** — the output path must already exist. If you specify a directory in `--output` that doesn't exist, no file is created.

**Jobs stuck in queue** — check the reason with `squeue`. Common reasons:
- `Priority` — other jobs have higher priority, just wait
- `Resources` — all nodes busy, will start soon
- `QOSResourceLimit` — you exceeded account limits (max 4 GPUs, 72 cores, 480 GB RAM)

**Package not found on compute node** — make sure the job script loads the modules and activates the environment (`source activate env`), and that you do NOT have a conda env activated on the login node when you run `sbatch`. Deactivate first with `conda deactivate`.

**Job runs slow** — (1) confirm you requested a GPU and your code uses it, and (2) confirm your dataset is on scratch, not home.

**Can't use Snellius at all** — use Google Colab as a fallback for smaller jobs.
