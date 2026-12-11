#!/bin/bash
# Read-only orientation for the jupiter-evaluation skill: where Claude runs, whether the
# evaluation commands exist, which dataset releases, prediction runs and scores exist.
set -uo pipefail

repo=$(git rev-parse --show-toplevel 2>/dev/null || pwd -P)
if [[ -n ${SLURM_JOB_ID:-} ]]; then
    mode=jupiter-job
elif [[ ${SYSTEMNAME:-} == jupiter || $(hostname -f 2>/dev/null) == *.jupiter.fz-juelich.de ]]; then
    mode=jupiter-login
else
    mode=local
fi
echo "mode=$mode host=$(hostname) machine=$(uname -m) repo=$repo"
echo "commit=$(git -C "$repo" rev-parse --short HEAD 2>/dev/null) uncommitted_files=$(git -C "$repo" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"

commands=$(cd "$repo" && uv run --locked --offline --no-sync ukrscisumm --help 2>/dev/null)
for command in dataset-release evaluate compare-evaluations; do
    if grep -qw -- "$command" <<<"$commands"; then
        echo "command $command: available"
    else
        echo "command $command: missing (implement with /evaluation-metrics)"
    fi
done
[[ -f $repo/config/evaluation.toml ]] &&
    echo "config/evaluation.toml: $(grep -E '^(model_id|revision|num_layers|resamples|seed) *=' "$repo/config/evaluation.toml" | tr -s ' ' | paste -sd ';' -)"

case $mode in
    local)
        echo "uv: $(uv --version 2>/dev/null || echo missing)"
        shopt -s nullglob
        for report in "$repo"/.artifacts/jupiter-evaluation/*/*/metrics.json; do
            echo "local copy: ${report#"$repo"/}"
        done
        echo "Cluster steps are run by the user on a JUPITER login node; prepare exact commands."
        exit 0
        ;;
    jupiter-job)
        echo "Inside job ${SLURM_JOB_ID}; do not start further work from an allocation."
        exit 0
        ;;
esac

if [[ -z ${PROJECT:-} ]]; then
    echo "PROJECT is not set: the user must run 'jutil env activate -p <project>'"
    exit 0
fi
source "$repo/scripts/jupiter/environment.sh"
echo "UKRSCISUMM_WORK=$UKRSCISUMM_WORK"
echo "UKRSCISUMM_RUNS=$UKRSCISUMM_RUNS"
echo "HF_HOME=$HF_HOME"

echo "== Staged encoders (snapshot commits)"
shopt -s nullglob
for model in "$HF_HOME"/hub/models--FacebookAI--xlm-roberta-large; do
    snapshots=("$model"/snapshots/*)
    echo "FacebookAI/xlm-roberta-large ${snapshots[*]##*/}"
done

echo "== Dataset releases"
for manifest in "$UKRSCISUMM_WORK"/data/*/manifest.json; do
    echo "$(dirname "$manifest"): $(tr -d '\n ' <"$manifest" | grep -oE '"(version|test_hash)":"[^"]*"|"is_published":(true|false)' | paste -sd ' ' -)"
done

echo "== Prediction runs and scores"
for report in "$UKRSCISUMM_RUNS"/*/summaries.report.json; do
    run=$(dirname "$report")
    counts=$(tr -d '\n ' <"$report" | grep -o '"completed":[0-9]*,"failed":[0-9]*,"missing":[0-9]*')
    if [[ -f $run/evaluation/metrics.json ]]; then
        scored="scored"
    else
        scored="not scored"
    fi
    echo "$run: $counts; $scored"
done

echo "== Recent jobs of $USER (7 days)"
sacct --user "$USER" --starttime now-7days -X \
    --format JobID%12,JobName%28,Partition,State,ExitCode,Elapsed,Start 2>/dev/null ||
    echo "sacct unavailable"
