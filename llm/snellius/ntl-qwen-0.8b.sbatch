#!/bin/bash
#SBATCH --job-name=ntl-qwen-08b
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail

cd "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${PROJDIR:-$HOME}/uv-cache}"
export HF_HOME="${HF_HOME:-${PROJDIR:-$HOME}/hf}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

if [[ ! -s data/folds.csv ]]; then
    echo "Missing data/folds.csv. Run uv run --locked ntl-download --data-only." >&2
    exit 1
fi

if [[ ! -f llm/.venv/pyvenv.cfg ]]; then
    echo "Missing the Part 3 environment. Run uv sync --locked --project llm before submitting." >&2
    exit 1
fi

if (( $# == 0 )); then
    set -- folds
fi

for dataset in "$@"; do
    case "$dataset" in
        folds) ;;
        typography)
            if [[ ! -s data/llm/sets/typography.csv ]]; then
                uv run --project llm --no-sync ntl-llm sets typography
            fi
            ;;
        paraphrase-dipper)
            if [[ ! -s data/llm/sets/paraphrase-dipper.csv ]]; then
                uv run --project llm --no-sync python -m nltk.downloader -q punkt_tab
                srun uv run --project llm --no-sync ntl-llm paraphrase --device cuda \
                    --per-label 10 --batch-size 32
            fi
            ;;
        *)
            if [[ ! -s "data/llm/sets/$dataset.csv" ]]; then
                echo "Missing evaluation set $dataset." >&2
                exit 1
            fi
            ;;
    esac
done

read -r -a experiments <<< "${NTL_EXPERIMENTS:-zs fs1 lora}"
run_paths=()
if [[ -n "${NTL_RUN_ROOT:-}" ]]; then
    run_paths=(--output "$NTL_RUN_ROOT/runs" --adapters "$NTL_RUN_ROOT/adapters")
fi

for experiment in "${experiments[@]}"; do
    srun uv run --project llm --no-sync ntl-llm run qwen3.5-0.8b "$experiment" \
        --device cuda --folds 0 1 2 3 4 --sets "$@" "${run_paths[@]}"
done
