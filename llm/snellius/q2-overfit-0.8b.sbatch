#!/bin/bash
#SBATCH --job-name=ntl-qwen-overfit
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail

cd "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${PROJDIR:-$HOME}/uv-cache}"
export HF_HOME="${HF_HOME:-${PROJDIR:-$HOME}/hf}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

srun uv run --project llm --no-sync ntl-llm overfit qwen3.5-0.8b --device cuda \
    --output "artifacts/llm/overfit/qwen3.5-0.8b/job-${SLURM_JOB_ID}" "$@"
