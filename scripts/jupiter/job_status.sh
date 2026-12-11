#!/bin/bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/jupiter/job_status.sh JOBID [RUN_DIR]

Show the Slurm state of a job, the end of its log and, with RUN_DIR, the progress of an
inference run (shard records and evaluation metrics, when scored) or a training run
(checkpoint completeness). Read-only.
EOF
}

[[ ${1:-} == -h || ${1:-} == --help ]] && {
    usage
    exit 0
}
job_id=${1:?$(usage)}
run_dir=${2:-}
[[ $job_id =~ ^[0-9]+$ ]] || {
    echo "JOBID must be numeric" >&2
    exit 2
}

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source "$script_dir/environment.sh"
cd "$UKRSCISUMM_ROOT"

echo "== Queue"
squeue --jobs "$job_id" --format "%.12i %.10P %.28j %.10T %.10M %.10l %.5D %R" 2>/dev/null ||
    echo "Not in the queue"
echo "== Accounting (job and steps)"
sacct --jobs "$job_id" --format JobID%18,JobName%28,State,ExitCode,Elapsed,Timelimit,NNodes,NodeList
echo "Job report: https://llview.fz-juelich.de/jupiter/${job_id}"

shopt -s nullglob
logs=("$UKRSCISUMM_LOGS"/*-"$job_id".out)
for log in "${logs[@]}"; do
    echo "== Last lines of $log"
    tail -n 40 "$log"
done
((${#logs[@]})) || echo "No log matching $UKRSCISUMM_LOGS/*-${job_id}.out"

[[ -n $run_dir ]] || exit 0
shards=("$run_dir"/summaries.shard-*-of-*.jsonl)
if ((${#shards[@]})); then
    echo "== Inference shards in $run_dir"
    for shard in "${shards[@]}"; do
        printf '%s records=%s completed=%s failed=%s\n' "$(basename "$shard")" \
            "$(wc -l <"$shard" | tr -d " ")" "$(grep -c '"status": "completed"' "$shard" || true)" \
            "$(grep -c '"status": "failed"' "$shard" || true)"
    done
    if [[ -f $run_dir/summaries.report.json ]]; then
        cat "$run_dir/summaries.report.json"
    fi
    if [[ -f $run_dir/evaluation/metrics.json ]]; then
        echo "== Evaluation metrics in $run_dir/evaluation"
        cat "$run_dir/evaluation/metrics.json"
    fi
else
    echo "== Training run $run_dir"
    uv run --locked --offline --no-sync ukrscisumm checkpoints "$run_dir"
fi
