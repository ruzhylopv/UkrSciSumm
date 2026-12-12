#!/bin/bash
#SBATCH --job-name=ukrscisumm-inference
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:gh200:4
# Submit through scripts/jupiter/submit.sh, which adds --account, --time, --output and
# --chdir. Every task is an independent worker with one GPU and its own model replica;
# worker i summarizes the requests whose position modulo the task count equals i.
# Usage: inference.sbatch REQUESTS OUTPUT_DIR [ukrscisumm summarize options]

set -euo pipefail

source "${UKRSCISUMM_ROOT:?Submit with scripts/jupiter/submit.sh}/scripts/jupiter/environment.sh"
configure_job_environment

requests=${1:?Usage: inference.sbatch REQUESTS OUTPUT_DIR [summarize options]}
output_dir=${2:?Usage: inference.sbatch REQUESTS OUTPUT_DIR [summarize options]}
shift 2
export UKRSCISUMM_LAUNCHER="srun:${SLURM_NTASKS}x1gpu"
unset CUDA_VISIBLE_DEVICES

status=0
srun --kill-on-bad-exit=0 bash -c '
    set -euo pipefail
    source scripts/jupiter/environment.sh
    require_gpu_count 1
    requests=$1
    output_dir=$2
    shift 2
    exec uv run --locked --offline --no-sync ukrscisumm summarize \
        --input "$requests" --output-dir "$output_dir" --local-files-only \
        --shard-index "$SLURM_PROCID" --shard-count "$SLURM_NTASKS" "$@"
' bash "$requests" "$output_dir" "$@" || status=$?

merge_status=0
uv run --locked --offline --no-sync ukrscisumm merge-summaries --input "$requests" \
    --output-dir "$output_dir" --shard-count "$SLURM_NTASKS" --overwrite || merge_status=$?
echo "Workers exited with ${status}, merge with ${merge_status}; records are in ${output_dir}"
exit $((status ? status : merge_status))
