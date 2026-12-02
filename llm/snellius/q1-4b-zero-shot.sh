#!/bin/bash
#SBATCH --job-name=q1-4b-zero-shot
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --mem=40G
#SBATCH --output=llm/logs/%x-%j.out

source "$(dirname "$0")/env.sh"

uv run --project llm ntl-llm run qwen3.5-4b zs-minimal --skip-missing
uv run --project llm ntl-llm run qwen3.5-4b zs-detailed --skip-missing
uv run --project llm ntl-llm run qwen3.5-4b zs-name --skip-missing
uv run --project llm ntl-llm run qwen3.5-4b zs-name-sample --skip-missing
