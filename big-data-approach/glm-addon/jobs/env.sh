# Shared settings for the GLM add-on jobs. Sourced by the job scripts; run from the repo root.
set +u   # the module system does not work with unset-variable checks
module purge
module load 2025
# CUDA toolkit for building and running the scorer. If this fails, see `module spider CUDA` and
# put the right name here.
module load CUDA || { echo "ERROR: 'module load CUDA' failed. Available:"; module spider CUDA 2>&1 | head -30; exit 1; }
set -u

WORK_DIR=${WORK_DIR:-$HOME/big-data-name-that-llm}
GLM_DIR=$WORK_DIR/glm-addon                       # llama.cpp source, build, scorer binary (home: kept)
SCORER=$GLM_DIR/bin/glm_score
SCRATCH_DIR=${SCRATCH_DIR:-/scratch-shared/$USER/big-data-name-that-llm}
GGUF_DIR=$SCRATCH_DIR/gguf                        # model weights (scratch: deleted after 14 days)
PY=$WORK_DIR/qwen3-lora/venv/bin/python           # reuse the Qwen3 environment (pandas, huggingface_hub)
RESULTS=big-data-approach/glm-addon/results
LLAMA_COMMIT=d270642232e6a6c92a5d4522a163b95efd842b1a   # the version tested locally (2026-12-06)
export PATH="$HOME/.local/bin:$PATH"               # uv
