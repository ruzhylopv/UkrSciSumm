#!/bin/bash
#SBATCH --job-name=ukrscisumm-sft
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:gh200:4
# Submit through scripts/jupiter/submit.sh, which adds --account, --time, --output and
# --chdir. One Slurm task starts the launcher, which spawns one process per GPU.
# Usage: train_sft.sbatch single|ddp|fsdp2 [scripts/train_sft.py options]

set -euo pipefail

source "${UKRSCISUMM_ROOT:?Submit with scripts/jupiter/submit.sh}/scripts/jupiter/environment.sh"
configure_job_environment

launcher=${1:?Usage: train_sft.sbatch single|ddp|fsdp2 [train_sft.py options]}
shift
case $launcher in
    single)
        export CUDA_VISIBLE_DEVICES=0
        gpus=1
        command=(python scripts/train_sft.py)
        ;;
    ddp)
        export CUDA_VISIBLE_DEVICES=0,1,2,3
        gpus=4
        command=(torchrun --standalone --nproc-per-node 4 scripts/train_sft.py)
        ;;
    fsdp2)
        export CUDA_VISIBLE_DEVICES=0,1,2,3
        gpus=4
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        command=(accelerate launch --config_file config/accelerate_fsdp2.yaml scripts/train_sft.py)
        ;;
    *)
        echo "Unknown launcher '${launcher}'; use single, ddp or fsdp2" >&2
        exit 2
        ;;
esac
export UKRSCISUMM_LAUNCHER="srun:${launcher}:${gpus}gpu"

srun --kill-on-bad-exit=1 bash -c '
    set -euo pipefail
    source scripts/jupiter/environment.sh
    require_gpu_count "$1"
    shift
    exec uv run --locked --offline --no-sync "$@"
' bash "$gpus" "${command[@]}" "$@"
