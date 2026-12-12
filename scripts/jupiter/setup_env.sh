#!/bin/bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: nice scripts/jupiter/setup_env.sh [--check]

Build the locked Python 3.14 environment with the training and evaluation extras
(both supersets of the inference extra) on a JUPITER login node: uv-managed CPython,
PyPI aarch64 wheels with CUDA 13 libraries, all under $PROJECT. Downloads several GB on
the first run.
With --check, only report whether the environment matches uv.lock.
EOF
}

case ${1:-} in
    -h | --help) usage; exit 0 ;;
    --check) should_install=false ;;
    "") should_install=true ;;
    *) usage >&2; exit 2 ;;
esac

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source "$script_dir/environment.sh"
cd "$UKRSCISUMM_ROOT"

[[ -z ${SLURM_JOB_ID:-} ]] || {
    echo "Run this on a login node: compute nodes have no internet access" >&2
    exit 1
}
[[ $(uname -m) == aarch64 ]] || {
    echo "Expected an aarch64 JUPITER node, found $(uname -m)" >&2
    exit 1
}
command -v uv >/dev/null || {
    echo "uv is not on PATH; install it in your user space, see docs/JUPITER.md" >&2
    exit 1
}

if $should_install; then
    mkdir -p "$UKRSCISUMM_WORK" "$UKRSCISUMM_RUNS" "$UKRSCISUMM_LOGS" "$HF_HOME"
    export UV_CONCURRENT_DOWNLOADS=4 UV_CONCURRENT_INSTALLS=4 UV_CONCURRENT_BUILDS=1
    uv python install
    uv sync --locked --extra training --extra evaluation
fi
uv sync --locked --offline --extra training --extra evaluation --check --inexact \
    --no-install-package nvidia-cusparselt-cu13
uv run --locked --offline --no-sync python -c '
import platform, sys
import accelerate, datasets, peft, pymorphy3, rouge_score, sacrebleu, torch, transformers, trl
print("python", sys.version.split()[0], platform.machine())
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("transformers", transformers.__version__, "accelerate", accelerate.__version__,
      "peft", peft.__version__, "trl", trl.__version__, "datasets", datasets.__version__)
print("sacrebleu", sacrebleu.__version__, "pymorphy3", pymorphy3.__version__)
pymorphy3.MorphAnalyzer(lang="uk")
'
uv run --locked --offline --no-sync ukrscisumm --help >/dev/null
echo "Environment ready: $UKRSCISUMM_ROOT/.venv (CUDA is checked by the smoke jobs)"
