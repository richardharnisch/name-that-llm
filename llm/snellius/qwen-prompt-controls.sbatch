#!/bin/bash
#SBATCH --job-name=ntl-qwen-prompts
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail

cd "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
export NTL_RUN_ROOT="${NTL_RUN_ROOT:-artifacts/llm/prompt-controls/job-${SLURM_JOB_ID}}"

# Use zs for the instruction comparison and the original fs1 for the demonstration controls.
export NTL_EXPERIMENTS="zs-detailed fs1-shuffled fs1-seed1"
bash llm/snellius/ntl-qwen-0.8b.sbatch folds
