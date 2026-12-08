#!/bin/bash
# Submit the whole GLM add-on pilot as a chain of jobs; each starts only if the one before it succeeded.
# Run on a login node from the repo root, with no environment active, AFTER the Qwen3 training runs
# have finished (GLM-5.3 needs 4 GPUs, the student maximum):
#   bash big-data-approach/glm-addon/run_pilot.sh
# If a job fails, the jobs after it stay pending with reason "DependencyNeverSatisfied";
# remove them with scancel and send the log of the failed job.
set -euo pipefail
J=big-data-approach/glm-addon/jobs
setup=$(sbatch --parsable $J/setup.job)
debug=$(sbatch --parsable --dependency=afterok:$setup --job-name=glm-debug --gpus=2 --cpus-per-task=32 \
        --time=00:30:00 $J/score.job flash 20)
flash=$(sbatch --parsable --dependency=afterok:$debug --job-name=glm-flash --gpus=2 --cpus-per-task=32 \
        --time=01:00:00 $J/score.job flash)
glm53=$(sbatch --parsable --dependency=afterok:$flash --job-name=glm-glm53 --gpus=4 --cpus-per-task=64 \
        --time=01:00:00 $J/score.job glm53)
echo "setup (CPU, build + ~400 GB download): $setup"
echo "debug (Flash, 20 passages, 2 H100):    $debug"
echo "Flash (500 passages, 2 H100):          $flash"
echo "GLM-5.3 (500 passages, 4 H100):        $glm53"
echo
echo "Watch: squeue -u \$USER     Logs: big-data-approach/glm-addon/logs/"
