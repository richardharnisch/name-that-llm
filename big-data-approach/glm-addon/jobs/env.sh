# Shared settings for the GLM add-on jobs. Sourced by the job scripts; run from the repo root.
set +u   # the module system does not work with unset-variable checks
module purge
# CUDA toolkit for building and running the scorer. Snellius needs the software stack and a version
# together; try the CUDA 12.8 that the Qwen3 torch build also uses first, then two others.
CUDA_MODULE=""
for m in "2025 CUDA/12.8.0" "2025 CUDA/12.9.1" "2024 CUDA/12.6.0"; do
  module purge
  if module load $m 2>/dev/null; then CUDA_MODULE=$m; break; fi
done
if [ -z "$CUDA_MODULE" ]; then
  echo "ERROR: no CUDA module could be loaded. Available:"; module spider CUDA 2>&1 | head -30; exit 1
fi
echo "Loaded modules: $CUDA_MODULE"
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
