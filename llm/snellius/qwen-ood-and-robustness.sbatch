#!/bin/bash
#SBATCH --job-name=ntl-qwen-robustness
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail

cd "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
if (( $# < 1 || $# > 2 )); then
    echo "Usage: sbatch llm/snellius/qwen-ood-and-robustness.sbatch FULL_STUDY_ROOT [QWEN_EXPERIMENT]" >&2
    exit 2
fi

full_study="$1"
experiment="${2:-lora-head-selected}"
checkpoint_args=()
case "$experiment" in
    head-selected|lora-head-selected)
        checkpoint_args=(--require-checkpoints --adapters "$full_study/adapters")
        ;;
    zs|fs1-matched|fs2-matched|fs3-matched) ;;
    *)
        echo "Choose one of the six experiments from qwen-0.8b-full.sbatch." >&2
        exit 2
        ;;
esac

export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${PROJDIR:-$HOME}/uv-cache}"
export HF_HOME="${HF_HOME:-${PROJDIR:-$HOME}/hf}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

if [[ ! -f llm/.venv/pyvenv.cfg || ! -f .venv/pyvenv.cfg ]]; then
    echo "Prepare both environments with uv sync --locked and uv sync --locked --project llm." >&2
    exit 1
fi
if [[ ! -s data/folds.csv || ! -s data/raw/extended-v7/passages.csv ]]; then
    echo "Prepare the folds and raw passages with uv run --locked ntl-download --data-only." >&2
    exit 1
fi

qwen_reference="$full_study/runs/qwen3.5-0.8b/$experiment"
for dataset in folds typography paraphrase-dipper; do
    if [[ ! -s "$qwen_reference/$dataset/predictions.parquet" ]]; then
        echo "Missing full-study Qwen predictions for $dataset in $qwen_reference." >&2
        exit 1
    fi
done
for dataset in typography paraphrase-dipper; do
    if [[ ! -s "data/llm/sets/$dataset.csv" ]]; then
        echo "Restore the $dataset CSV used by the full study to data/llm/sets/." >&2
        exit 1
    fi
done

run_root="${NTL_RUN_ROOT:-artifacts/llm/ood-and-robustness/job-${SLURM_JOB_ID}}"
mkdir -p "$run_root"
printf '%s\n' "$qwen_reference" > "$run_root/qwen-reference.txt"
if [[ -f data/llm/sets/paraphrase-dipper-quality.json ]]; then
    cp data/llm/sets/paraphrase-dipper-quality.json "$run_root/"
fi

uv run --project llm --no-sync ntl-llm --set-dir "$run_root/sets" sets ood-train-regen
srun uv run --project llm --no-sync ntl-llm --set-dir "$run_root/sets" \
    run qwen3.5-0.8b "$experiment" --device cuda --folds 0 1 2 3 4 --sets ood-train-regen \
    --output "$run_root/runs" "${checkpoint_args[@]}"

part1_run="${PART1_RUN_DIR:-artifacts/rope/log-linear-token-indicator}"
if [[ -z "${PART1_RUN_DIR:-}" && ! -s "$part1_run/cv_metrics.json" ]]; then
    part1_run="$run_root/part1-training"
    srun env OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" uv run --no-sync ntl-train \
        --model log-linear --encoder token-indicator --vocab-size 8000 --output "$part1_run" \
        --tokenizer-root "$run_root/part1-tokenizers" --tokenized-root "$run_root/part1-tokenized"
fi

srun env PYTHONPATH="$PWD/llm/src" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" \
    uv run --no-sync python scripts/evaluate_part1_robustness.py \
    --part1-run "$part1_run" --qwen-reference "$qwen_reference" \
    --qwen-ood "$run_root/runs/qwen3.5-0.8b/$experiment/ood-train-regen" \
    --ood-set-dir "$run_root/sets" \
    --output "$run_root/runs"
