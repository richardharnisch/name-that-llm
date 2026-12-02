#!/bin/bash
#SBATCH --job-name=main-0.8b
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --time=08:00:00
#SBATCH --mem=40G
#SBATCH --output=llm/logs/%x-%j.out

source "$(dirname "$0")/env.sh"

uv run --project llm ntl-llm run qwen3.5-0.8b zs --skip-missing
uv run --project llm ntl-llm run qwen3.5-0.8b fs1 --skip-missing
uv run --project llm ntl-llm run qwen3.5-0.8b lora --skip-missing
