#!/bin/bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/jupiter/stage_model.sh MODEL_ID REVISION [--download]

Stage a Hugging Face checkpoint into $HF_HOME on a JUPITER login node, so compute jobs
load it offline. Without --download, list the files and sizes that would be fetched.
REVISION should be a commit hash; pass the printed commit to jobs with --revision.
Gated models need 'hf auth login' first; the token stays in $HF_TOKEN_PATH under $HOME.
EOF
}

[[ ${1:-} == -h || ${1:-} == --help ]] && {
    usage
    exit 0
}
model_id=${1:?$(usage)}
revision=${2:?$(usage)}
case ${3:-} in
    --download) should_download=true ;;
    "") should_download=false ;;
    *) usage >&2; exit 2 ;;
esac

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source "$script_dir/environment.sh"
cd "$UKRSCISUMM_ROOT"

[[ -z ${SLURM_JOB_ID:-} ]] || {
    echo "Run this on a login node: compute nodes have no internet access" >&2
    exit 1
}

if ! $should_download; then
    uv run --locked --no-sync hf download "$model_id" --revision "$revision" --dry-run
    echo "Dry run: nothing was downloaded into $HF_HOME. Add --download once approved."
    exit 0
fi

mkdir -p "$HF_HOME"
snapshot=$(uv run --locked --no-sync hf download "$model_id" --revision "$revision" \
    --max-workers 4 --quiet)
commit=$(basename "$snapshot")
echo "Snapshot: $snapshot"
du -shL "$snapshot"
echo "Staged $model_id at commit $commit; pass --revision $commit to inference jobs"
