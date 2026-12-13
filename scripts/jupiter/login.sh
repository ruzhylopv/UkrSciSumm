# shellcheck shell=bash
# Source this file after every login to a JUPITER login node:
#
#   source scripts/jupiter/login.sh [PROJECT]
#
# It activates the project with jutil, puts uv on PATH, exports the locations of
# environment.sh and changes to the repository. PROJECT defaults to $UKRSCISUMM_PROJECT,
# which you can export in ~/.bashrc; it is never stored in the repository. The Slurm budget
# UKRSCISUMM_ACCOUNT defaults to the project; export it too if your budget has another name.

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    echo "Source this file instead: source scripts/jupiter/login.sh [PROJECT]" >&2
    exit 2
fi

login_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
login_project=${1:-${UKRSCISUMM_PROJECT:-}}
if [[ -z $login_project ]]; then
    echo "Usage: source scripts/jupiter/login.sh PROJECT, or export UKRSCISUMM_PROJECT" >&2
    unset login_dir login_project
    return 2
fi

if ! ls "$HOME" >/dev/null 2>&1; then
    echo "Warning: \$HOME is not readable on $(hostname) (stale file handle?);" \
        "log out and log in again to reach another login node" >&2
fi

jutil env activate -p "$login_project" || {
    unset login_dir login_project
    return 1
}
export PATH="$HOME/.local/bin:$PATH"
export UKRSCISUMM_ACCOUNT=${UKRSCISUMM_ACCOUNT:-$login_project}
source "$login_dir/environment.sh" || {
    unset login_dir login_project
    return 1
}
unset login_dir login_project
cd "$UKRSCISUMM_ROOT" || return

command -v uv >/dev/null || echo "uv is not on PATH; install it, see docs/JUPITER.md" >&2
echo "UkrSciSumm on $(hostname), commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "PROJECT=$PROJECT"
echo "UKRSCISUMM_ACCOUNT=$UKRSCISUMM_ACCOUNT"
echo "UKRSCISUMM_WORK=$UKRSCISUMM_WORK"
echo "UKRSCISUMM_RUNS=$UKRSCISUMM_RUNS"
echo "HF_HOME=$HF_HOME"
