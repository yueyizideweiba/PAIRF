#!/bin/bash
set -eu
source "$(dirname "$0")/env27.sh"
tag=$1; parts=$2; shift 2
pids=()
for ((i=0;i<parts;i++)); do
  python -u "$Y/${PROGRAM:-branch27.py}" "$tag" "$i" "$parts" "$@" > "$Y/$tag.$i.log" 2>&1 &
  pids+=($!)
done
ret=0
for pid in "${pids[@]}"; do wait "$pid" || ret=1;done
tail -4 "$Y/$tag.0.log"
exit "$ret"
