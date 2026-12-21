#!/usr/bin/env bash
set -e
base=$(cd "$(dirname "$0")" && pwd)
cd "$base"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [ "${1:-}" = --simulate ];then
    : "${U:?U must point to the prepared BehaviorBench environment}"
    : "${P:?P must contain the second batch of raw Waymo inputs}"
    : "${HOME25:?Choose an empty simulation run directory}"
    test ! -e "$HOME25/results"
    test ! -d "$base/traces" || { echo "Fresh simulation requires a separate copy of this directory without traces"; exit 2; }
    export V="$base/adapter"
    (cd "$U";sha256sum --quiet -c "$base/external.sha256")
    source "$base/setup25.sh"
    python "$base/prepare25.py"
    for task in authors extra pair;do bash "$base/go25.sh" "$task" "${WORKERS:-2}" idm;done
    python "$base/summary25.py" --extra
    python "$base/trace25.py" 0 1
    python "$base/mechanism25.py"
else
    sha256sum --quiet -c checksums.sha256
    python "$base/summary25.py" --replay
fi
python "$base/trace25.py" --replay
python "$base/geometry25.py"
