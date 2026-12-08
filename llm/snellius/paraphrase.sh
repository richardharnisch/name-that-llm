#!/bin/bash
#SBATCH --job-name=paraphrase
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --mem=40G
#SBATCH --output=llm/logs/%x-%j.out

source "$(dirname "$0")/env.sh"

uv run --project llm ntl-llm paraphrase --per-label 10 --batch-size 32
