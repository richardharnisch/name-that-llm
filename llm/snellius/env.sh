# Shared setup for the Snellius job scripts. Source this from a job script.
# REPO: the clone of this repository. PROJDIR: a filesystem with space for the caches
# (the Qwen models are about 10 GB in total). Set both before submitting if needed.
REPO=${REPO:-$HOME/name-that-llm}
PROJDIR=${PROJDIR:-$HOME}

module load Python/3.12  # adjust to the Python module of your Snellius stack
export UV_CACHE_DIR="$PROJDIR/uv-cache"
export HF_HOME="$PROJDIR/hf"
export PATH="$HOME/.local/bin:$PATH"
export TOKENIZERS_PARALLELISM=false
cd "$REPO" || exit 1
