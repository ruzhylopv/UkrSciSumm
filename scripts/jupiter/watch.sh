#!/bin/bash
set -euo pipefail

[[ ${1:-} == -h || ${1:-} == --help ]] && {
    cat <<'EOF'
Usage: make watch [JOB=<job id>]    or: scripts/jupiter/watch.sh [JOBID]

Follow the log of a job, your newest queued or running one by default, waiting while it is
pending. Ctrl-C stops watching, not the job.
EOF
    exit 0
}

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source "$script_dir/environment.sh"

job_id=${1:-$(squeue -h -u "$USER" -o %i | sort -n | tail -n 1)}
[[ -n $job_id ]] || {
    echo "No queued or running job; pass JOB=<job id> for a finished one (make jobs)" >&2
    exit 1
}
while ! log=$(compgen -G "$UKRSCISUMM_LOGS/*-$job_id.out"); do
    state=$(squeue -h -j "$job_id" -o "%T (%r), estimated start %S" 2>/dev/null || true)
    [[ -n $state ]] || {
        echo "Job $job_id is not in the queue and has no log; check make jobs" >&2
        exit 1
    }
    printf '\r%-100s' "Job $job_id: $state"
    sleep 10
done
echo
echo "== $log"
tail -n +1 -f "$log"
