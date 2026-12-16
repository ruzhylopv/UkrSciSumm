#!/bin/bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: make evaluate RUN=<training run>|base [CHECKPOINT=512] [BEGIN=now] [DRY_RUN=1]
   or: scripts/jupiter/evaluate.sh RUN, with the same settings as variables

Queue two jobs for one model: summaries of the test split (one node, four GPUs), then
their scores (ROUGE, chrF++, BERTScore), which start only if every summary was written.
A model whose training job is still queued or running is evaluated after it succeeds. The
same line again continues: finished summaries are only scored, interrupted ones resumed.

Summaries go to $UKRSCISUMM_RUNS/test-RELEASE-RUN, scores to its evaluation directory.

  RUN         training run as listed by make runs, or base for the original model
  CHECKPOINT  evaluate this LoRA checkpoint step instead of the final adapter
  BEGIN       start the summaries at this time instead of after the training job, such as
              now or now+3hours; they fail if the model is not saved by then
  TIME        wall time limit of the summaries (default 08:00:00)
  RELEASE     dataset release in $UKRSCISUMM_WORK/data (default chapter-summary-v1)
  METHOD      full or lora, needed only for a queued run with an unusual name
  ACCOUNT     Slurm budget (default $UKRSCISUMM_ACCOUNT, set by login.sh)
  DRY_RUN=1   print the sbatch commands, submit nothing
EOF
}

fail() {
    echo "evaluate.sh: $*" >&2
    exit 2
}

[[ $# == 1 ]] || {
    usage >&2
    exit 2
}
run=$1
prompt_version=example-uk-section-summary-v1
max_new_tokens=8192

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source "$script_dir/environment.sh"
cd "$UKRSCISUMM_ROOT"

find_active_job() {
    squeue -h -u "$USER" -n "$1" -o %i | head -n 1
}

account=${ACCOUNT:-${UKRSCISUMM_ACCOUNT:-}}
[[ -n $account ]] || fail "no Slurm budget: source scripts/jupiter/login.sh or pass ACCOUNT="
release=${RELEASE:-chapter-summary-v1}
data=$UKRSCISUMM_WORK/data/$release
[[ -d $data ]] || fail "dataset release $data does not exist"
checkpoint=${CHECKPOINT:-}
label=$run${checkpoint:+-checkpoint-$checkpoint}
predictions=$UKRSCISUMM_RUNS/test-$release-$label

if [[ -f $predictions/evaluation/metrics.json ]]; then
    echo "$label is already scored: $predictions/evaluation"
    exit 0
fi
for name in "test-$release-$label" "score-$release-$label"; do
    active=$(find_active_job "$name")
    [[ -z $active ]] || fail "job $active ($name) is already queued or running; if its" \
        "dependency can never be satisfied, scancel $active first"
done

submit=()
[[ ${DRY_RUN:-} == 1 ]] || submit=(--submit)
score=("$script_dir/submit.sh" evaluation --account "$account" --time 01:00:00
    --job-name "score-$release-$label" ${submit[@]+"${submit[@]}"})

report=$predictions/summaries.report.json
if [[ -f $report ]] && grep -q '"failed": 0,' "$report" && grep -q '"missing": 0,' "$report"; then
    echo "Summaries of $label are complete; queueing only the scores"
    "${score[@]}" -- "$data" "$predictions"
    exit 0
fi

model=()
wait_for=()
if [[ $run == base ]]; then
    [[ -z $checkpoint ]] || fail "base has no checkpoints"
else
    run_dir=$UKRSCISUMM_RUNS/$run
    method=${METHOD:-}
    if [[ -z $method && -f $run_dir/run.json ]]; then
        method=$(sed -nE 's/^ *"method": "([a-z]+)".*/\1/p' "$run_dir/run.json" | head -n 1)
    fi
    case ${method:-${run%%-*}} in
        lora) artifact=$run_dir/${checkpoint:+checkpoint-$checkpoint}
            [[ -n $checkpoint ]] || artifact=$run_dir/adapter
            model=(--adapter-path "$artifact") ;;
        full) [[ -z $checkpoint ]] || fail "only LoRA checkpoints can be evaluated"
            artifact=$run_dir/model
            model=(--model-id "$artifact") ;;
        *) fail "cannot tell the method of $run; pass METHOD=full or METHOD=lora" ;;
    esac
    is_ready=false
    if [[ -n $checkpoint ]]; then
        [[ ! -f $artifact/trainer_state.json ]] || is_ready=true
    elif [[ -d $artifact ]] && grep -q '"status": "completed"' "$run_dir/run.json"; then
        is_ready=true
    fi
    if ! $is_ready; then
        training=$(find_active_job "$run")
        [[ -n $training ]] ||
            fail "$artifact does not exist and no training job named $run is queued or running"
        if [[ -n ${BEGIN:-} ]]; then
            echo "$artifact is not saved yet; its summaries may start from $BEGIN and fail without it"
            wait_for=(--begin "$BEGIN" --skip-preflight)
        else
            echo "$run is still training; its summaries start after job $training succeeds"
            wait_for=(--dependency "afterok:$training" --skip-preflight)
        fi
    fi
fi
resume=()
if compgen -G "$predictions/summaries.shard-*.jsonl" >/dev/null; then
    resume=(--resume)
fi

output=$("$script_dir/submit.sh" inference-batch --account "$account" \
    --time "${TIME:-08:00:00}" --job-name "test-$release-$label" \
    ${wait_for[@]+"${wait_for[@]}"} ${submit[@]+"${submit[@]}"} -- \
    "$data/test/requests.jsonl" "$predictions" ${model[@]+"${model[@]}"} \
    --prompt-version "$prompt_version" --max-new-tokens "$max_new_tokens" \
    ${resume[@]+"${resume[@]}"})
echo "$output"
prediction_job=$(sed -nE 's/^sbatch accepted job ([0-9]+).*/\1/p' <<<"$output")
"${score[@]}" --skip-preflight ${prediction_job:+--dependency "afterok:$prediction_job"} -- \
    "$data" "$predictions"
