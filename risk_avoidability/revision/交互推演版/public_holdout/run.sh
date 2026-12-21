#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/setup25.sh"
python "$B/prepare27.py"
python "$B/run27.py" native ppo > native.log 2>&1 &
native=$!
ids=()
for ((i=0;i<${WORKERS:-2};i++)); do
  python "$B/run27.py" pair ppo > pair$i.log 2>&1 &
  ids+=($!)
done
wait "$native"
for id in "${ids[@]}";do wait "$id";done
python "$B/summary27.py" --ppo
python "$B/guard27.py" --simulate 0 1
python "$B/guard27.py"
