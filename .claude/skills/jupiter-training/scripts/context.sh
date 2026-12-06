#!/bin/bash
# Read-only orientation for the jupiter-training skill: where Claude runs, whether the
# environment matches uv.lock, which base checkpoints are staged and the state of runs.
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
for config in "$repo"/config/lora.toml "$repo"/config/full_sft.toml; do
    echo "$(basename "$config"): $(grep -E '^(model_id|method|output_dir|max_steps|save_steps|save_total_limit) *=' "$config" | tr -s ' ' | paste -sd ';' -)"
done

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

echo "== Training runs under $UKRSCISUMM_RUNS (newest 10)"
mapfile -t runs < <(ls -1dt "$UKRSCISUMM_RUNS"/*/run.json 2>/dev/null | head -n 10)
for run_file in "${runs[@]}"; do
    run=$(dirname "$run_file")
    summary=$(cd "$repo" && uv run --locked --offline --no-sync python -c '
import sys
from pathlib import Path
from ukrscisumm.training.artifacts import describe_training_run
run = describe_training_run(Path(sys.argv[1]))
checkpoints = run["checkpoints"]
print(
    "status=%s method=%s step=%s checkpoints=%d complete=%d final=%s"
    % (
        run["status"],
        run["method"],
        run["global_step"],
        len(checkpoints),
        sum(item["is_complete"] for item in checkpoints),
        ",".join(run["final_artifacts"]) or "none",
    )
)
' "$run" 2>/dev/null || echo "unreadable")
    echo "$run: $summary"
done

echo "== Recent jobs of $USER (7 days)"
sacct --user "$USER" --starttime now-7days -X \
    --format JobID%12,JobName%28,Partition,State,ExitCode,Elapsed,Start 2>/dev/null ||
    echo "sacct unavailable"
