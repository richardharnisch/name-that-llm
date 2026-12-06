#!/bin/bash
#SBATCH --job-name=ntl-qwen-lora-rank
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail

cd "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
if (( $# != 1 )); then
    echo "Usage: sbatch llm/snellius/qwen-lora-rank-comparison.sbatch FULL_STUDY_ROOT" >&2
    exit 2
fi

reference="$1/runs/qwen3.5-0.8b/lora-head-selected/folds/cv_metrics.json"
if [[ ! -s "$reference" ]]; then
    echo "Missing the completed rank-16 result at $reference." >&2
    exit 1
fi

export NTL_RUN_ROOT="${NTL_RUN_ROOT:-artifacts/llm/lora-rank-comparison/job-${SLURM_JOB_ID}}"
export NTL_EXPERIMENTS="lora-head-selected-r4"
mkdir -p "$NTL_RUN_ROOT"
printf '%s\n' "$reference" > "$NTL_RUN_ROOT/rank-16-reference.txt"
bash llm/snellius/ntl-qwen-0.8b.sbatch folds
