#!/bin/bash
#SBATCH --job-name=q1-4b-few-shot
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --time=24:00:00
#SBATCH --mem=40G
#SBATCH --output=llm/logs/%x-%j.out

source "$(dirname "$0")/env.sh"

uv run --project llm ntl-llm run qwen3.5-4b fs1-shuffled --skip-missing
uv run --project llm ntl-llm run qwen3.5-4b fs1-seed1 --skip-missing
uv run --project llm ntl-llm run qwen3.5-4b fs1-seed2 --skip-missing
uv run --project llm ntl-llm run qwen3.5-4b fs1-inline --skip-missing
uv run --project llm ntl-llm run qwen3.5-4b fs2 --skip-missing
uv run --project llm ntl-llm run qwen3.5-4b fs4 --skip-missing
