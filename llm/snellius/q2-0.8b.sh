#!/bin/bash
#SBATCH --job-name=q2-0.8b
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --time=03:00:00
#SBATCH --mem=40G
#SBATCH --output=llm/logs/%x-%j.out

source "$(dirname "$0")/env.sh"

uv run --project llm ntl-llm run qwen3.5-0.8b lora-r4 --skip-missing
uv run --project llm ntl-llm run qwen3.5-0.8b lora-r64 --skip-missing
uv run --project llm ntl-llm run qwen3.5-0.8b lora-attention --skip-missing
uv run --project llm ntl-llm run qwen3.5-0.8b lora-full-attention --skip-missing
uv run --project llm ntl-llm run qwen3.5-0.8b lora-2ep --skip-missing
uv run --project llm ntl-llm run qwen3.5-0.8b lora-letters --skip-missing
uv run --project llm ntl-llm run qwen3.5-0.8b full --skip-missing
