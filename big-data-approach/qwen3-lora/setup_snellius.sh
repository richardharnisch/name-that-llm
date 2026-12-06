#!/bin/bash
# One-time setup on a Snellius login node. Run from the repo root:
#   bash big-data-approach/qwen3-lora/setup_snellius.sh
# Needs a Kaggle API token in ~/.kaggle/kaggle.json (chmod 600). Never commit it.
# Each step is skipped if its output already exists, so the script is safe to run again.
set -euo pipefail

# Shared work folder for all big-data experiments; this experiment has its own subfolder.
WORK_DIR=${WORK_DIR:-$HOME/big-data-name-that-llm}
EXP_DIR=$WORK_DIR/qwen3-lora
export HF_HOME=${HF_HOME:-$WORK_DIR/hf-cache}   # shared model cache, reused by other experiments
VENV=${VENV:-$EXP_DIR/venv}
REPO=$(git rev-parse --show-toplevel)
RAW=$REPO/big-data-approach/data/raw
mkdir -p "$EXP_DIR" "$HF_HOME" "$RAW"

stamp() { date '+[%H:%M:%S]'; }

# 1. Python environment (about 3 GB of packages, mostly torch with CUDA).
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
if [ ! -x "$VENV/bin/python" ]; then
  echo "$(stamp) Creating environment in $VENV"
  uv venv --python 3.12 "$VENV"
fi
# --no-config: ignore the repo's pyproject.toml, which points torch at the CPU-only index.
# Runs every time; it is fast when everything is already installed.
uv pip install --no-config --python "$VENV/bin/python" -r "$REPO/big-data-approach/qwen3-lora/requirements.txt"
PY=$VENV/bin/python
# The login node has no GPU, so check the build of torch, not the GPU itself.
if ! "$PY" -c "import torch, sys; sys.exit(torch.version.cuda is None)"; then
  echo "ERROR: torch in $VENV is a CPU-only build: $("$PY" -c 'import torch; print(torch.__version__)')"
  echo "Delete the environment and run this script again: rm -rf $VENV"
  exit 1
fi
echo "$(stamp) torch $("$PY" -c 'import torch; print(torch.__version__, "CUDA", torch.version.cuda)')"

# 2. Open Pool data from Kaggle (about 220 MB zip).
if [ ! -f "$RAW/open-pool/ntl_open_pool.parquet" ]; then
  echo "$(stamp) Downloading the Open Pool"
  "$VENV/bin/kaggle" datasets download -d crtproduction/name-that-llm-open-pool -p "$RAW"
  mv "$RAW/name-that-llm-open-pool.zip" "$RAW/open-pool.zip"
  unzip -o -q "$RAW/open-pool.zip" -d "$RAW/open-pool"
fi
ls -la "$RAW/open-pool"

# 3. The prompt-grouped train/val/test split (same as for DistilRoBERTa).
if [ ! -f "$REPO/big-data-approach/data/pool.parquet" ]; then
  echo "$(stamp) Making the split"
  "$PY" "$REPO/big-data-approach/prepare.py"
fi

# 4. Qwen3-8B-Base weights (about 16 GB) into the shared cache.
echo "$(stamp) Downloading Qwen/Qwen3-8B-Base into $HF_HOME"
"$PY" -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-8B-Base'))"

echo "$(stamp) Setup done"
