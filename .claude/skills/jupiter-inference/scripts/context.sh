#!/bin/bash
# Read-only orientation for the jupiter-inference skill: where Claude runs, whether the
# environment matches uv.lock, which checkpoints are staged and which runs exist.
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

case $mode in
    local)
        echo "uv: $(uv --version 2>/dev/null || echo missing)"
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
if "$repo/scripts/jupiter/setup_env.sh" --check >/dev/null 2>&1; then
    echo "environment: matches uv.lock"
else
    echo "environment: missing or outdated; scripts/jupiter/setup_env.sh is needed (approval)"
fi

echo "== Staged checkpoints (snapshot commits)"
shopt -s nullglob
for model in "$HF_HOME"/hub/models--*; do
    snapshots=("$model"/snapshots/*)
    echo "$(basename "$model" | sed 's/^models--//; s/--/\//') ${snapshots[*]##*/}"
done

echo "== Trained artifacts under $UKRSCISUMM_RUNS"
find "$UKRSCISUMM_RUNS" -mindepth 2 -maxdepth 2 -type d \( -name adapter -o -name model \) \
    2>/dev/null | sort

echo "== Inference runs"
for report in "$UKRSCISUMM_RUNS"/*/summaries.report.json; do
    echo "$(dirname "$report"): $(tr -d '\n ' <"$report" | grep -o '"completed":[0-9]*,"failed":[0-9]*,"missing":[0-9]*')"
done
for run in "$UKRSCISUMM_RUNS"/*/; do
    shards=("$run"summaries.shard-*-of-*.jsonl)
    ((${#shards[@]})) && [[ ! -f ${run}summaries.report.json ]] &&
        echo "${run%/}: ${#shards[@]} shard file(s), not merged yet"
done

echo "== Recent jobs of $USER (7 days)"
sacct --user "$USER" --starttime now-7days -X \
    --format JobID%12,JobName%28,Partition,State,ExitCode,Elapsed,Start 2>/dev/null ||
    echo "sacct unavailable"
