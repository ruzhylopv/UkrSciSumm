#!/bin/bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: make push RUN=<run> REPO=<user>/<name> [CHECKPOINTS="512 1024"] [DRY_RUN=1]
   or: scripts/jupiter/push.sh RUN REPO, with CHECKPOINTS and DRY_RUN as variables

Upload a training run from $UKRSCISUMM_RUNS to a Hugging Face model repository, created
private if it does not exist; an existing public repository stays public. Run it on a
login node, also while the job is still training, after 'make hf-login' once.

  final artifact  adapter/ (LoRA) or model/ (Full SFT) to the repository root, when it exists
  CHECKPOINTS     LoRA steps, each to checkpoint-<step>/ in the repository

Only files needed for inference are uploaded, not the optimizer state or run.json, which
holds cluster paths and the budget name. DRY_RUN=1 lists the uploads only.
EOF
}

fail() {
    echo "push.sh: $*" >&2
    exit 2
}

[[ $# == 2 ]] || {
    usage >&2
    exit 2
}
run=$1
repo=$2
[[ $repo =~ ^[^/]+/[^/]+$ ]] || fail "REPO must look like <user>/<name>"

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source "$script_dir/environment.sh"
cd "$UKRSCISUMM_ROOT"
[[ -z ${SLURM_JOB_ID:-} ]] || fail "run this on a login node: compute nodes have no internet"

run_dir=$UKRSCISUMM_RUNS/$run
[[ -d $run_dir ]] || fail "$run_dir does not exist; see make runs"
sources=()
targets=()
for step in ${CHECKPOINTS:-}; do
    checkpoint=$run_dir/checkpoint-$step
    [[ -f $checkpoint/trainer_state.json ]] || fail "$checkpoint is missing or still being saved"
    [[ -f $checkpoint/adapter_config.json ]] ||
        fail "$checkpoint is not a LoRA checkpoint; Full SFT checkpoints only resume training"
    sources+=("$checkpoint")
    targets+=("checkpoint-$step")
done
for artifact in adapter model; do
    [[ -d $run_dir/$artifact ]] || continue
    grep -q '"status": "completed"' "$run_dir/run.json" || fail "$run has not completed yet"
    sources+=("$run_dir/$artifact")
    targets+=(.)
done
((${#sources[@]})) || fail "$run has no final artifact yet; pass CHECKPOINTS=<step>"

for i in "${!sources[@]}"; do
    echo "${sources[i]} -> $repo/${targets[i]}"
    [[ ${DRY_RUN:-} == 1 ]] && continue
    uv run --locked --offline --no-sync hf upload "$repo" "${sources[i]}" "${targets[i]}" --private \
        --exclude "optimizer*" --exclude "scheduler.pt" --exclude "rng_state*" \
        --exclude "training_args.bin" --exclude "trainer_state.json" \
        --commit-message "Upload $run ${targets[i]/#./final}"
done
