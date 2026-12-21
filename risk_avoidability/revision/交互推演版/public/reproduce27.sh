#!/usr/bin/env bash
set -eo pipefail
base=$(cd "$(dirname "$0")" && pwd)
cd "$base"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ "${1:-}" == --simulate ]]; then
    : "${U:?Point U to the fully prepared BehaviorBench installation}"
    : "${HOME25:?Point HOME25 to an empty simulation directory}"
    [[ ! -e "$HOME25/results" ]] && [[ ! -e "$HOME25/pilot" ]] || exit 2
    # Run from a separate copy of public to keep the original outputs intact.
    [[ ! -e "$base/records.jsonl.gz" ]] || { echo "Use a fresh copy of the scripts and manifests"; exit 2; }
    export V=${V:-"$base/prior/adapter"}
    (cd "$U";sha256sum --quiet -c "$base/external.sha256")
    source "$base/setup25.sh"
    python "$base/prepare27.py"
    python "$base/cases27.py"
    workers() {
        local job=$1; shift
        local ids=()
        for ((i=0;i<${WORKERS:-2};i++));do
            python "$job" "$@" & ids+=($!)
        done
        for id in "${ids[@]}"; do wait "$id";done
    }
    workers "$base/run27.py" authors idm
    cp "$base/chain.csv" "$base/pilot"
    workers "$base/pilot/run27.py" pair idm
    python "$base/pilot/summary27.py"
    python "$base/pilot/diagnose27.py"
    mv results pilot
    mkdir results
    cp pilot/*_authors_idm.json results/
    workers "$base/run27.py" pair idm
    python "$base/summary27.py"
    python "$base/diagnose27.py"
    python "$base/trace27.py" fixed
    python "$base/trace27.py" pilot
    python "$base/trace27.py" verify
    python "$base/peaks27.py"
    python "$base/active27.py"
    workers "$base/run27.py" native ppo
    workers "$base/run27.py" pair ppo
    python "$base/summary27.py" --ppo
    python "$base/guard27.py" --simulate 0 1
    python "$base/guard27.py"
    exit
fi
sha256sum --quiet -c checksums.sha256
python summary27.py --replay
python summary27.py --replay --ppo
python diagnose27.py --replay
python pilot/summary27.py --replay
python pilot/diagnose27.py --replay
python trace27.py --replay
python peaks27.py --replay
python active27.py --replay
python guard27.py --replay
if [[ -d ../review/decisions ]]; then python review27.py --replay;fi
