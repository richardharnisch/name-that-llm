#!/bin/bash
#SBATCH --job-name=ntl-qwen-head
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail

cd "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${PROJDIR:-$HOME}/uv-cache}"
export HF_HOME="${HF_HOME:-${PROJDIR:-$HOME}/hf}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

if [[ ! -s data/folds.csv ]]; then
    echo "Missing data/folds.csv. Run uv run --locked ntl-download --data-only." >&2
    exit 1
fi

if (( $# == 0 )); then
    set -- 0
fi

for experiment in head lora-head; do
    srun uv run --project llm --no-sync ntl-llm run qwen3.5-0.8b "$experiment" \
        --device cuda --folds "$@" --sets folds
done
