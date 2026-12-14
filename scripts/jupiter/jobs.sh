#!/bin/bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/jupiter/jobs.sh [SINCE]    or: make jobs [SINCE=YYYY-MM-DD[THH:MM]] [ACTIVE=1]

List your Slurm jobs since SINCE (default: today) as sacct shows them, with the start
Slurm estimates for each pending job or the reason it has none, such as (Priority) or
(Dependency), followed by the last log line of every running job. ACTIVE=1 hides
finished, failed and cancelled jobs. Run it on a login node after
scripts/jupiter/login.sh; make jobs-watch [EVERY=60] redraws it every minute.
EOF
}

[[ ${1:-} == -h || ${1:-} == --help ]] && {
    usage
    exit 0
}

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source "$script_dir/environment.sh"

since=${1:-$(date +%F)}
states=()
[[ ${ACTIVE:-} == 1 ]] && states=(--state=PENDING,RUNNING,REQUEUED,SUSPENDED)

export QUEUE
QUEUE=$(squeue -h -u "$USER" -o "%i|%j|%T|%S|%r") ||
    echo "WARNING: squeue failed, so jobs waiting for another job are missing below. They are" \
        "probably still queued; try again in a few minutes." >&2

sacct -u "$USER" -S "$since" -X ${states[@]+"${states[@]}"} \
    --format=JobID,JobName%34,Start,Elapsed,NNodes,NodeList%14,State,ExitCode |
    awk '
        BEGIN {
            n = split(ENVIRON["QUEUE"], queue, "\n")
            for (i = 1; i <= n; i++) {
                split(queue[i], field, "|")
                if (field[1] == "" || field[3] != "PENDING") continue
                reason = field[5]
                sub(/,.*/, "", reason)
                start[field[1]] = (field[4] == "N/A" || field[4] == "") ? "(" reason ")" : field[4]
                name[field[1]] = field[2]
                order[++pending] = field[1]
            }
        }
        NR == 1 { printf "%s  %s\n", $0, "EstimatedStart"; next }
        NR == 2 { printf "%s  %s\n", $0, "---------------------"; next }
        { seen[$1] = 1; printf "%s  %s\n", $0, start[$1] }
        END {
            for (i = 1; i <= pending; i++) {
                id = order[i]
                if (!(id in seen))
                    printf "%-12s %34s %19s %10s %8s %14s %10s %8s  %s\n", id, name[id], \
                        "Unknown", "00:00:00", "1", "None assigned", "PENDING", "0:0", start[id]
            }
        }
    '

running=$(awk -F"|" '$3 == "RUNNING" { print $1, $2 }' <<<"$QUEUE")
if [[ -n $running ]]; then
    echo
    echo "Running, last log line ($UKRSCISUMM_LOGS):"
    while read -r id name; do
        log=$UKRSCISUMM_LOGS/$name-$id.out
        last="(no log yet)"
        [[ -f $log ]] && last=$(grep -v '^[[:space:]]*$' "$log" | tail -n 1 || true)
        printf '  %-9s %s\n' "$id" "${last:0:${COLUMNS:-160}}"
    done <<<"$running"
fi
