#!/usr/bin/env bash
# One-time setup on the Snellius login node. No GPU needed.
# Usage:  PROJDIR=/projects/0/<group> bash llm/snellius/setup.sh
set -euo pipefail
REPO=${REPO:-$HOME/name-that-llm}
PROJDIR=${PROJDIR:-$HOME}

module load Python/3.12  # adjust to the Python module of your Snellius stack
export UV_CACHE_DIR="$PROJDIR/uv-cache"
export HF_HOME="$PROJDIR/hf"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

cd "$REPO"
mkdir -p llm/logs
uv sync --project llm
uv run --project llm python -m nltk.downloader punkt_tab

# Build the OOD and perturbation evaluation sets from the downloaded data.
uv run --project llm ntl-llm sets

# Download the models (~2 GB and ~9 GB) and check the prompts and batching.
uv run --project llm ntl-llm check qwen3.5-0.8b --model-load --device cuda --passages 8
uv run --project llm ntl-llm check qwen3.5-4b --model-load --device cuda --passages 8

echo "Submit the jobs from $REPO, for example:"
echo "  sbatch llm/snellius/main-0.8b.sh"
