#!/bin/bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/jupiter/submit.sh PROFILE --account BUDGET [options] -- JOB_ARGUMENTS...

Run a login-node preflight without model weights or GPUs and print the sbatch command.
Nothing is submitted without --submit; submitting allocates billed GPU nodes, so get
explicit approval first. Relative paths are resolved against the repository root.

Profiles:
  inference-smoke  one worker on one GPU
  inference-batch  four workers per node, one GPU each, booster partition
  lora-single      LoRA in one process on one GPU (with --devel and --max-steps: smoke test)
  lora-ddp         LoRA with DDP on the four GPUs of one node
  full-fsdp2       Full SFT with FSDP2 on the four GPUs of one node
  evaluation       test split scoring (ROUGE, chrF++, BERTScore) on one GPU

Options:
  --account BUDGET    Slurm budget account (required; never stored in the repository)
  --time HH:MM:SS     wall time (required unless --devel, which defaults to 00:30:00)
  --devel             use the develbooster reservation (at most 4 nodes and 02:00:00); its
                      nodes are often unavailable, so the booster partition is the default
  --nodes N           nodes for inference-batch (training uses exactly one node)
  --job-name NAME     Slurm job name, also the log file prefix
  --dependency SPEC   afterok:JOBID or afterany:JOBID, for example a resume chain
  --begin TIME        earliest start, such as now, now+3hours or 2026-12-16T21:00
  --skip-preflight    do not run the login-node preflight
  --submit            submit the printed command

Job arguments:
  inference-*  REQUESTS OUTPUT_DIR [ukrscisumm summarize options]
  lora-*/full-*  scripts/train_sft.py options, such as --config and --train-data
  evaluation   DATASET_DIR PREDICTIONS_DIR [ukrscisumm evaluate options]
EOF
}

fail() {
    echo "submit.sh: $*" >&2
    exit 2
}

profile=${1:-}
[[ -n $profile ]] || {
    usage >&2
    exit 2
}
[[ $profile == -h || $profile == --help ]] && {
    usage
    exit 0
}
shift

account=
wall_time=
nodes=1
is_devel=false
job_name=
dependency=
begin=
should_preflight=true
should_submit=false
while (($#)); do
    case $1 in
        --account) account=${2:?--account needs a value}; shift 2 ;;
        --time) wall_time=${2:?--time needs a value}; shift 2 ;;
        --devel) is_devel=true; shift ;;
        --nodes) nodes=${2:?--nodes needs a value}; shift 2 ;;
        --job-name) job_name=${2:?--job-name needs a value}; shift 2 ;;
        --dependency) dependency=${2:?--dependency needs a value}; shift 2 ;;
        --begin) begin=${2:?--begin needs a value}; shift 2 ;;
        --skip-preflight) should_preflight=false; shift ;;
        --submit) should_submit=true; shift ;;
        --) shift; break ;;
        *) fail "unknown option '$1'; options precede '--', job arguments follow it" ;;
    esac
done
job_arguments=("$@")

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source "$script_dir/environment.sh"
cd "$UKRSCISUMM_ROOT"

tasks_per_node=
launcher=
method=
case $profile in
    inference-smoke) script=inference.sbatch; tasks_per_node=1 ;;
    inference-batch) script=inference.sbatch; tasks_per_node=4 ;;
    lora-single) script=train_sft.sbatch; launcher=single; method=lora ;;
    lora-ddp) script=train_sft.sbatch; launcher=ddp; method=lora ;;
    full-fsdp2) script=train_sft.sbatch; launcher=fsdp2; method=full ;;
    evaluation) script=evaluation.sbatch; tasks_per_node=1 ;;
    *) fail "unknown profile '$profile'; see --help" ;;
esac

[[ -n $account && $account != *'<'* ]] || fail "--account BUDGET is required"
[[ $nodes =~ ^[1-9][0-9]*$ ]] || fail "--nodes must be a positive integer"
[[ -z $method || $nodes == 1 ]] || fail "training templates use exactly one node"
[[ $profile == inference-batch || $nodes == 1 ]] || fail "--nodes applies to inference-batch"
if $is_devel; then
    wall_time=${wall_time:-00:30:00}
    max_minutes=120
    ((nodes <= 4)) || fail "the develbooster reservation allows at most 4 nodes per job"
else
    max_minutes=720
fi
[[ $wall_time =~ ^([0-9]{1,2}):([0-5][0-9]):([0-5][0-9])$ ]] ||
    fail "--time HH:MM:SS is required for $profile"
minutes=$((10#${BASH_REMATCH[1]} * 60 + 10#${BASH_REMATCH[2]} + (10#${BASH_REMATCH[3]} > 0)))
((minutes <= max_minutes)) || fail "--time exceeds the documented limit of $max_minutes minutes"
[[ -z $dependency || $dependency =~ ^after(ok|any):[0-9]+$ ]] ||
    fail "--dependency must be afterok:JOBID or afterany:JOBID"

preflight=()
if [[ $script == inference.sbatch ]]; then
    ((${#job_arguments[@]} >= 2)) || fail "inference needs REQUESTS OUTPUT_DIR after '--'"
    for argument in "${job_arguments[@]:2}"; do
        case $argument in
            --shard-index* | --shard-count* | --check-only | --input* | --output-dir*)
                fail "$argument is set by the job script" ;;
        esac
    done
    preflight=(ukrscisumm summarize --input "${job_arguments[0]}"
        --output-dir "${job_arguments[1]}" --local-files-only
        --shard-count $((nodes * tasks_per_node)) --check-only "${job_arguments[@]:2}")
elif [[ $script == evaluation.sbatch ]]; then
    ((${#job_arguments[@]} >= 2)) ||
        fail "evaluation needs DATASET_DIR PREDICTIONS_DIR after '--'"
    for argument in "${job_arguments[@]:2}"; do
        case $argument in
            --check-only) fail "--check-only is added by the preflight only" ;;
            --dataset* | --predictions*) fail "$argument is set by the job script" ;;
        esac
    done
    preflight=(ukrscisumm evaluate --dataset "${job_arguments[0]}"
        --predictions "${job_arguments[1]}" --local-files-only --check-only
        "${job_arguments[@]:2}")
else
    config_path=
    for i in "${!job_arguments[@]}"; do
        case ${job_arguments[i]} in
            --config) config_path=${job_arguments[i + 1]:-} ;;
            --config=*) config_path=${job_arguments[i]#--config=} ;;
        esac
    done
    [[ -f $config_path ]] || fail "training needs --config with an existing TOML after '--'"
    grep -Eq "^method *= *\"$method\"" "$config_path" ||
        fail "$profile needs a configuration with method = \"$method\" in [training]"
    for argument in "${job_arguments[@]}"; do
        [[ $argument == --check-only ]] && fail "--check-only is added by the preflight only"
    done
    preflight=(python scripts/train_sft.py "${job_arguments[@]}" --check-only)
fi

if $should_preflight; then
    echo "Preflight on $(hostname) without model weights or GPUs:"
    HF_HUB_OFFLINE=1 uv run --locked --offline --no-sync "${preflight[@]}" ||
        fail "preflight failed; nothing was submitted"
fi

exported="ALL,UKRSCISUMM_ROOT=$UKRSCISUMM_ROOT"
command=(sbatch --parsable --account="$account" --time="$wall_time" --nodes="$nodes"
    --chdir="$UKRSCISUMM_ROOT" --output="$UKRSCISUMM_LOGS/%x-%j.out" --export="$exported")
$is_devel && command+=(--reservation=develbooster)
[[ -n $tasks_per_node ]] && command+=(--ntasks-per-node="$tasks_per_node" --gres="gpu:gh200:$tasks_per_node")
[[ -n $job_name ]] && command+=(--job-name="$job_name")
[[ -n $dependency ]] && command+=(--dependency="$dependency")
[[ -n $begin ]] && command+=(--begin="$begin")
command+=("scripts/jupiter/$script")
[[ -n $launcher ]] && command+=("$launcher")
command+=("${job_arguments[@]}")

echo "sbatch command:"
printf '%q ' "${command[@]}"
echo
if ! $should_submit; then
    echo "Dry run: nothing was submitted. Add --submit once the allocation is approved."
    exit 0
fi
mkdir -p "$UKRSCISUMM_LOGS"
job_id=$("${command[@]}")
echo "sbatch accepted job ${job_id}; verify its state with scripts/jupiter/job_status.sh ${job_id}"
