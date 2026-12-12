# shellcheck shell=bash
# Source this file from bash on a JUPITER login node or inside a job of this repository.
# It derives every location from $PROJECT and $USER and never stores credentials.

if [[ -z ${PROJECT:-} ]]; then
    echo "PROJECT is not set: run 'jutil env activate -p <project>' first" >&2
    return 1 2>/dev/null || exit 1
fi

UKRSCISUMM_ROOT=${UKRSCISUMM_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)}
UKRSCISUMM_WORK=${UKRSCISUMM_WORK:-$PROJECT/$USER/ukrscisumm}
UKRSCISUMM_RUNS=${UKRSCISUMM_RUNS:-$UKRSCISUMM_WORK/runs}
UKRSCISUMM_LOGS=${UKRSCISUMM_LOGS:-$UKRSCISUMM_WORK/logs}
export UKRSCISUMM_ROOT UKRSCISUMM_WORK UKRSCISUMM_RUNS UKRSCISUMM_LOGS

export UV_CACHE_DIR=${UV_CACHE_DIR:-$UKRSCISUMM_WORK/cache/uv}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$UKRSCISUMM_WORK/python}
export UV_PYTHON_PREFERENCE=only-managed
export HF_HOME=${HF_HOME:-$UKRSCISUMM_WORK/cache/huggingface}
export HF_TOKEN_PATH=${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}
export HF_HUB_DISABLE_TELEMETRY=1
export TORCH_HOME=${TORCH_HOME:-$UKRSCISUMM_WORK/cache/torch}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$UKRSCISUMM_WORK/cache/triton}
export PYTHONUNBUFFERED=1

if [[ $UKRSCISUMM_ROOT == "$HOME"/* ]]; then
    echo "Warning: the repository is under \$HOME (20 GB quota); clone it under \$PROJECT" >&2
fi

configure_job_environment() {
    if [[ -z ${SLURM_JOB_ID:-} ]]; then
        echo "configure_job_environment runs only inside a Slurm job" >&2
        return 1
    fi
    export HF_HUB_OFFLINE=1
    export UV_OFFLINE=1
    export SRUN_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:?Request --cpus-per-task}
    export NCCL_SOCKET_IFNAME=ib0
    export GLOO_SOCKET_IFNAME=ib0
    export NCCL_NET_PLUGIN=none
    unset HF_TOKEN
    cd "$UKRSCISUMM_ROOT" || return
    echo "Job ${SLURM_JOB_ID} on ${SLURM_JOB_NODELIST}: system=${SYSTEMNAME:-unknown}" \
        "machine=$(uname -m) tasks=${SLURM_NTASKS} cpus_per_task=${SLURM_CPUS_PER_TASK}" \
        "commit=$(git -C "$UKRSCISUMM_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader ||
        echo "nvidia-smi sees no GPU in the batch step; job steps get their own binding" >&2
    uv sync --locked --offline --extra training --extra evaluation --check --inexact \
        --no-install-package nvidia-cusparselt-cu13
}

require_gpu_count() {
    local expected=$1
    local devices=${CUDA_VISIBLE_DEVICES:-}
    local count=0
    [[ -n $devices ]] && count=$(($(tr -cd ',' <<<"$devices" | wc -c) + 1))
    if ((count != expected)); then
        echo "Task ${SLURM_PROCID:-?} sees CUDA_VISIBLE_DEVICES='${devices}', expected" \
            "${expected} GPU(s); check the GPU binding in docs/JUPITER.md" >&2
        return 1
    fi
}
