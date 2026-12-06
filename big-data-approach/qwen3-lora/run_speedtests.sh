#!/bin/bash
# Submit all speed tests. Run on a login node from the repo root, with no environment active:
#   bash big-data-approach/qwen3-lora/run_speedtests.sh
# 1. setup.job again: downloads the Qwen3-14B-Base weights (the rest is already done, so it is fast).
# 2. Speed test for 8B: starts at once (its weights are already there).
# 3. Speed test for 14B: starts when the setup job has finished without errors.
set -euo pipefail
J=big-data-approach/qwen3-lora/jobs
setup=$(sbatch --parsable $J/setup.job)
s8=$(sbatch --parsable --job-name=qwen3-speed-8b $J/speedtest.job Qwen/Qwen3-8B-Base)
s14=$(sbatch --parsable --job-name=qwen3-speed-14b --dependency=afterok:$setup $J/speedtest.job Qwen/Qwen3-14B-Base)
echo "setup job:      $setup"
echo "8B speed test:  $s8"
echo "14B speed test: $s14 (waits for $setup)"
echo
echo "Watch:   squeue -u \$USER"
echo "Logs:    big-data-approach/qwen3-lora/logs/"
