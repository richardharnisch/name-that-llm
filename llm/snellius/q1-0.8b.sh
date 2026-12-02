#!/bin/bash
#SBATCH --job-name=q1-0.8b
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --time=06:00:00
#SBATCH --mem=40G
#SBATCH --output=llm/logs/%x-%j.out

source "$(dirname "$0")/env.sh"

uv run --project llm ntl-llm run qwen3.5-0.8b zs-minimal --skip-missing
uv run --project llm ntl-llm run qwen3.5-0.8b zs-detailed --skip-missing
uv run --project llm ntl-llm run qwen3.5-0.8b zs-name --skip-missing
uv run --project llm ntl-llm run qwen3.5-0.8b zs-name-sample --skip-missing
uv run --project llm ntl-llm run qwen3.5-0.8b fs1-shuffled --skip-missing
uv run --project llm ntl-llm run qwen3.5-0.8b fs1-seed1 --skip-missing
uv run --project llm ntl-llm run qwen3.5-0.8b fs1-seed2 --skip-missing
uv run --project llm ntl-llm run qwen3.5-0.8b fs1-inline --skip-missing
uv run --project llm ntl-llm run qwen3.5-0.8b fs2 --skip-missing
uv run --project llm ntl-llm run qwen3.5-0.8b fs4 --skip-missing
