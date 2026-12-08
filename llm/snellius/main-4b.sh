#!/bin/bash
#SBATCH --job-name=main-4b
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --time=30:00:00
#SBATCH --mem=40G
#SBATCH --output=llm/logs/%x-%j.out

source "$(dirname "$0")/env.sh"

uv run --project llm ntl-llm run qwen3.5-4b zs --skip-missing
uv run --project llm ntl-llm run qwen3.5-4b fs1 --skip-missing
uv run --project llm ntl-llm run qwen3.5-4b lora --skip-missing
