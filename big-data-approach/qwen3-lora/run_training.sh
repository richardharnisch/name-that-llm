#!/bin/bash
# Submit both 3-epoch training runs (8B and 14B) at the same time.
# Run on a login node from the repo root, with no environment active:
#   bash big-data-approach/qwen3-lora/run_training.sh
set -euo pipefail
J=big-data-approach/qwen3-lora/jobs
j8=$(sbatch --parsable $J/train_8b.job)
j14=$(sbatch --parsable $J/train_14b.job)
echo "8B training job:  $j8"
echo "14B training job: $j14"
echo
echo "Watch:    squeue -u \$USER"
echo "Logs:     tail -f big-data-approach/qwen3-lora/logs/qwen3-train-8b-$j8.out"
echo "Curves:   cat big-data-approach/qwen3-lora/results/qwen3-8b-lora-3ep-history.jsonl"
echo "Cancel:   scancel <job id>  (the best checkpoint so far stays in ~/big-data-name-that-llm/qwen3-lora/runs/)"
