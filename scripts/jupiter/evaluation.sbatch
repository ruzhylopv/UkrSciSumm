#!/bin/bash
#SBATCH --job-name=ukrscisumm-evaluation
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:gh200:1
# Submit through scripts/jupiter/submit.sh, which adds --account, --time, --output and
# --chdir. One task scores the merged test predictions against the dataset release:
# ROUGE and chrF++ on the CPU, BERTScore with the staged encoder on one GPU.
# Usage: evaluation.sbatch DATASET_DIR PREDICTIONS_DIR [ukrscisumm evaluate options]

set -euo pipefail

source "${UKRSCISUMM_ROOT:?Submit with scripts/jupiter/submit.sh}/scripts/jupiter/environment.sh"
configure_job_environment

dataset_dir=${1:?Usage: evaluation.sbatch DATASET_DIR PREDICTIONS_DIR [evaluate options]}
predictions_dir=${2:?Usage: evaluation.sbatch DATASET_DIR PREDICTIONS_DIR [evaluate options]}
shift 2
export UKRSCISUMM_LAUNCHER="srun:1x1gpu"
unset CUDA_VISIBLE_DEVICES

srun bash -c '
    set -euo pipefail
    source scripts/jupiter/environment.sh
    require_gpu_count 1
    dataset_dir=$1
    predictions_dir=$2
    shift 2
    exec uv run --locked --offline --no-sync ukrscisumm evaluate \
        --dataset "$dataset_dir" --predictions "$predictions_dir" --local-files-only "$@"
' bash "$dataset_dir" "$predictions_dir" "$@"
echo "Evaluation of ${predictions_dir} finished; metrics are in its evaluation directory"
