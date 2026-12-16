#!/bin/bash
# Faithfulness scoring on a free Kaggle GPU, driven from the laptop.
#   faithfulness.sh push [RUN ...]   check the runs, upload them as a private dataset version
#                                    and start the private kernel; the laptop may sleep after
#   faithfulness.sh status           state of the kernel
#   faithfulness.sh pull             download the text-free results and compare with the base run
# RUN is a directory name under $UKRSCISUMM_LOCAL/runs, every run with summaries.jsonl by default.
# Settings: KAGGLE_USERNAME (else read from ~/.kaggle/kaggle.json), UKRSCISUMM_LOCAL
# (~/ukrscisumm-local), RELEASE (chapter-summary-v1), UKRSCISUMM_CLI (the CPU environment).
# Source and reference texts go only into the private dataset and are never kernel output.

set -euo pipefail

fail() {
    echo "faithfulness.sh: $*" >&2
    exit 1
}

repository=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
local_root=${UKRSCISUMM_LOCAL:-$HOME/ukrscisumm-local}
release=${RELEASE:-chapter-summary-v1}
cli=${UKRSCISUMM_CLI:-$local_root/.venv-cpu/bin/ukrscisumm}
kaggle=(uvx --quiet --from kaggle==2.2.5 kaggle)
work=$local_root/kaggle
dataset_slug=ukrscisumm-faithfulness-data
kernel_slug=ukrscisumm-faithfulness

username=${KAGGLE_USERNAME:-}
if [[ -z $username && -f $HOME/.kaggle/kaggle.json ]]; then
    username=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["username"])' \
        "$HOME/.kaggle/kaggle.json")
fi
[[ -n $username ]] || fail "set KAGGLE_USERNAME to your Kaggle user name"
[[ -x $cli ]] || fail "no ukrscisumm command at $cli; set UKRSCISUMM_CLI"

kernel_status() {
    "${kaggle[@]}" kernels status "$username/$kernel_slug" |
        grep -o -i -E 'complete|error|running|queued|cancel[a-z]*' | head -1 | tr '[:upper:]' '[:lower:]'
}

dataset_version() {
    "${kaggle[@]}" datasets status "$username/$dataset_slug" --format json 2>/dev/null |
        python3 -c 'import json,sys
record = json.loads(sys.stdin.read() or "{}")
print(record.get("current_version_number") or 0 if record.get("status") == "ready" else 0)' ||
        true
}

push() {
    local runs=("$@") run stage created previous current
    if ((${#runs[@]} == 0)); then
        for run in "$local_root"/runs/*/summaries.jsonl; do
            runs+=("$(basename "$(dirname "$run")")")
        done
    fi
    ((${#runs[@]} > 0)) || fail "no runs with summaries.jsonl under $local_root/runs"
    for run in "${runs[@]}"; do
        echo "Checking $run"
        "$cli" evaluate-faithfulness --dataset "$local_root/data/$release" \
            --predictions "$local_root/runs/$run" --local-files-only --check-only
    done

    stage=$work/stage
    rm -rf "$stage" "$work/upload" "$work/kernel"
    mkdir -p "$stage/repo" "$stage/data" "$stage/runs" "$work/upload" "$work/kernel"
    (cd "$repository" && cp -r pyproject.toml uv.lock src config "$stage/repo/")
    find "$stage/repo" -name __pycache__ -prune -exec rm -rf {} +
    (cd "$repository" && uv export --locked --extra evaluation --no-dev --no-hashes --no-emit-project) |
        grep -v -E '^(torch|triton|nvidia-|cuda-)' >"$stage/requirements.txt"
    cp -r "$local_root/data/$release" "$stage/data/"
    for run in "${runs[@]}"; do
        mkdir -p "$stage/runs/$run/evaluation"
        cp "$local_root/runs/$run/summaries.jsonl" "$stage/runs/$run/"
        if [[ -f $local_root/runs/$run/summaries.report.json ]]; then
            cp "$local_root/runs/$run/summaries.report.json" "$stage/runs/$run/"
        fi
        if [[ -f $local_root/runs/$run/evaluation/evaluation.json ]]; then
            cp "$local_root/runs/$run/evaluation/evaluation.json" "$stage/runs/$run/evaluation/"
        fi
    done
    python3 - "$stage/bundle.json" "$repository" "$release" "${runs[@]}" <<'EOF'
import json
import subprocess
import sys
from datetime import datetime, timezone

path, repository, release, *runs = sys.argv[1:]
git = ["git", "-C", repository]
record = {
    "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "git_commit": subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    "has_uncommitted_changes": bool(
        subprocess.run([*git, "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    ),
    "release": release,
    "runs": runs,
}
with open(path, "w", encoding="utf-8") as handle:
    json.dump(record, handle, indent=2)
EOF
    created=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["created"])' \
        "$stage/bundle.json")
    tar -czf "$work/upload/ukrscisumm-faithfulness.tar.gz" -C "$stage" .
    rm -rf "$stage"
    cat >"$work/upload/dataset-metadata.json" <<EOF
{"title": "$dataset_slug", "id": "$username/$dataset_slug", "licenses": [{"name": "other"}]}
EOF

    previous=$(dataset_version)
    if ((${previous:-0} > 0)); then
        "${kaggle[@]}" datasets version -p "$work/upload" -m "runs: ${runs[*]}"
    else
        "${kaggle[@]}" datasets create -p "$work/upload"
    fi
    echo "Waiting until Kaggle serves the new dataset version (now ${previous:-0})"
    for _ in {1..60}; do
        current=$(dataset_version)
        ((${current:-0} > ${previous:-0})) && break
        sleep 15
    done
    ((${current:-0} > ${previous:-0})) || fail "Kaggle has not published the dataset; try again"

    sed "s/^EXPECTED_BUNDLE = .*/EXPECTED_BUNDLE = \"$created\"/" \
        "$repository/scripts/kaggle/faithfulness_kernel.py" >"$work/kernel/faithfulness_kernel.py"
    cat >"$work/kernel/kernel-metadata.json" <<EOF
{
  "id": "$username/$kernel_slug",
  "title": "$kernel_slug",
  "code_file": "faithfulness_kernel.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "machine_shape": "NvidiaTeslaT4",
  "dataset_sources": ["$username/$dataset_slug"]
}
EOF
    "${kaggle[@]}" kernels push -p "$work/kernel"
    echo "Started. Check with: make kaggle-status; download with: make kaggle-pull"
}

pull() {
    local state output baseline candidates=() directory
    state=$(kernel_status)
    [[ $state == complete ]] || fail "the kernel is '${state:-unknown}', not complete"
    output=$work/output
    rm -rf "$output"
    mkdir -p "$output"
    "${kaggle[@]}" kernels output "$username/$kernel_slug" -p "$output"
    [[ -d $output/results ]] || fail "no results in the kernel output; see $output for the log"
    rm -rf "$work/results"
    mv "$output/results" "$work/results"
    for directory in "$work"/results/*/faithfulness; do
        [[ -f $directory/faithfulness.json ]] || fail "incomplete result in $directory"
        if [[ $directory == *-base/faithfulness ]]; then
            baseline=$directory
        else
            candidates+=(--candidate "$directory")
        fi
    done
    echo "Results: $work/results"
    if [[ -n ${baseline:-} && ${#candidates[@]} -gt 0 ]]; then
        "$cli" compare-faithfulness --baseline "$baseline" "${candidates[@]}" \
            --output-dir "$work/results/comparison"
        echo "Comparison: $work/results/comparison/comparison.md"
    fi
}

case ${1:-} in
    push) shift; push "$@" ;;
    status) kernel_status ;;
    pull) pull ;;
    *) fail "usage: faithfulness.sh push [RUN ...] | status | pull" ;;
esac
