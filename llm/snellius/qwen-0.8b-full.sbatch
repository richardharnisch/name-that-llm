#!/bin/bash
#SBATCH --job-name=ntl-qwen-full
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail

cd "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
export NTL_EXPERIMENTS="zs fs1-matched fs2-matched fs3-matched head-selected lora-head-selected"
export NTL_RUN_ROOT="${NTL_RUN_ROOT:-artifacts/llm/full-study/job-${SLURM_JOB_ID}}"
bash llm/snellius/ntl-qwen-0.8b.sbatch folds typography paraphrase-dipper
