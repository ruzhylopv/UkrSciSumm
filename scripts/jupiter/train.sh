#!/bin/bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: make train METHOD=full|lora [STEPS=512] [AFTER=<job id>] [TIME=12:00:00] [DRY_RUN=1]
       make train-smoke METHOD=full|lora [DRY_RUN=1]
   or: scripts/jupiter/train.sh run|smoke METHOD, with the same settings as variables

Check the inputs on the login node, then submit one four-GPU node through submit.sh.

  run    fine-tune on the release's train split. The run directory is
         $UKRSCISUMM_RUNS/METHOD-RELEASE-STEPSsteps; the same line again resumes an
         interrupted run from its newest complete checkpoint.
  smoke  4 steps on the 8 longest training examples, the worst case for GPU memory, in a
         new $UKRSCISUMM_RUNS/smoke-METHOD-<time> directory.

A configuration with a smaller max_seq_length than the release trains without the examples
over it; the test split stays complete.

Optional settings:
  DRY_RUN=1  check the inputs and print the sbatch command, submit nothing
  AFTER      start only if this job succeeded, such as the smoke test; if it fails, the
             new job never starts and stays pending until scancel
  STEPS      optimizer steps (default: max_steps of the configuration; run only)
  TIME       wall time limit (default 12:00:00 for run, 01:00:00 for smoke)
  RELEASE    dataset release in $UKRSCISUMM_WORK/data (default chapter-summary-v1)
  NAME       run directory and job name (run only)
  ACCOUNT    Slurm budget (default $UKRSCISUMM_ACCOUNT, set by login.sh)
EOF
}

fail() {
    echo "train.sh: $*" >&2
    exit 2
}

[[ $# == 2 ]] || {
    usage >&2
    exit 2
}
mode=$1
method=$2
case $method in
    full) profile=full-fsdp2; config=config/full_sft.toml ;;
    lora) profile=lora-ddp; config=config/lora.toml ;;
    *) fail "METHOD must be full or lora" ;;
esac
[[ $mode == run || $mode == smoke ]] || fail "the first argument must be run or smoke"

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source "$script_dir/environment.sh"
cd "$UKRSCISUMM_ROOT"

account=${ACCOUNT:-${UKRSCISUMM_ACCOUNT:-}}
[[ -n $account ]] || fail "no Slurm budget: source scripts/jupiter/login.sh or pass ACCOUNT="
release=${RELEASE:-chapter-summary-v1}
data=$UKRSCISUMM_WORK/data/$release
[[ -d $data ]] || fail "dataset release $data does not exist"
read_number() {
    sed -nE "s/^ *\"?$1\"? *[=:] *([0-9]+).*/\1/p" "$2" | head -n 1
}
max_tokens=$(read_number max_seq_length "$config")
release_tokens=$(read_number max_sequence_tokens "$data/manifest.json")
if ((max_tokens < release_tokens)); then
    limited=$UKRSCISUMM_WORK/data/$release-max$max_tokens
    if [[ ! -f $limited/length_limit.json ]]; then
        echo "Leaving out examples of $release over $max_tokens tokens, once per limit"
        (umask 077 && uv run --locked --offline --no-sync ukrscisumm limit-examples "$data" \
            --output-dir "$limited" --training-config "$config" --local-files-only)
    fi
    data=$limited
fi

if [[ $mode == smoke ]]; then
    steps=4
    wall_time=${TIME:-01:00:00}
    name=smoke-$method-$(date +%Y%m%d-%H%M%S)
    smoke_data=$UKRSCISUMM_WORK/data/smoke-${data##*/}
    if [[ ! -f $smoke_data/train.jsonl || ! -f $smoke_data/validation.jsonl ]]; then
        echo "Selecting the longest examples of ${data##*/}, once"
        (umask 077 && uv run --locked --offline --no-sync ukrscisumm longest-examples "$data" \
            --output-dir "$smoke_data" --training-config "$config" --local-files-only)
    fi
    data=$smoke_data
    release=smoke-$release
else
    steps=${STEPS:-$(sed -nE 's/^max_steps *= *([0-9]+).*/\1/p' "$config")}
    wall_time=${TIME:-12:00:00}
    name=${NAME:-$method-$release-${steps}steps}
fi
[[ $steps =~ ^[1-9][0-9]*$ ]] || fail "STEPS must be a positive integer"

active=$(squeue -h -u "$USER" -n "$name" -o %i)
[[ -z $active ]] || fail "job $active already works on $name; follow it with make watch JOB=$active"

run_dir=$UKRSCISUMM_RUNS/$name
resume=()
if compgen -G "$run_dir/checkpoint-*" >/dev/null; then
    resume=(--resume-from-checkpoint latest)
fi
submit=()
[[ ${DRY_RUN:-} == 1 ]] || submit=(--submit)
[[ -z ${AFTER:-} ]] || submit+=(--dependency "afterok:$AFTER")

echo "$mode: method=$method steps=$steps time=$wall_time account=$account after=${AFTER:-none}" \
    "resume=$([[ ${#resume[@]} == 0 ]] && echo no || echo yes)"
echo "run directory: $run_dir"
"$script_dir/submit.sh" "$profile" --account "$account" --time "$wall_time" --job-name "$name" \
    ${submit[@]+"${submit[@]}"} -- \
    --config "$config" --train-data "$data/train.jsonl" --eval-data "$data/validation.jsonl" \
    --dataset-version "$release" --output-dir "$run_dir" --max-steps "$steps" \
    ${resume[@]+"${resume[@]}"}
