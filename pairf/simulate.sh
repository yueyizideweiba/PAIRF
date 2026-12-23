#!/usr/bin/env bash
# Connect only to a dedicated, empty CARLA server. Example:
# PORT=27439 bash simulate.sh closed grid weak47 no_steer only_primary lean
set -euo pipefail
cd "$(dirname "$0")"
export W="$PWD" ROOT="$PWD/source" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PAIR_PYTHON="${PAIR_PYTHON:-$(command -v python)}"
: "${PORT:?Set the RPC port of an exclusive CARLA server}"
branch="$1";batch="$2";scene="$3";shift 3
case "$branch" in closed|same|margin|extra) ;; *) exit 2;; esac
case "$batch" in all|old3|fresh|close|grid) ;; *) exit 2;; esac
mkdir -p "$W/reruns"
result=$(mktemp -d "$W/reruns/${branch}_${batch}_XXXXXX")
echo "Output $result"
cd "$W/$branch"
sel=()
if [[ "$scene" != "ALL" ]];then sel=(--names "$scene");fi
bash py -u test_stopping.py --port "$PORT" --cases "$W/$batch.json" --out "$result" "${sel[@]}" --modes "$@"
test -n "$(find "$result" -name '*.json.gz' -print -quit)"
