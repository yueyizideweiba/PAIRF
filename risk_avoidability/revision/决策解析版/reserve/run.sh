#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c frozen.sha256
g++ -O3 -std=c++17 validate.cpp -o validate
./validate
g++ -O3 -std=c++17 trial.cpp -o driver
mkdir -p results
run_batch(){
 local group=$1 part=$2 seed file
 seed=$((76533917+group*9803+part*6247))
 file="results/$group-$part.csv.gz"
 ./driver "$group" 512 "$seed" |gzip -n >"$file.tmp" && mv "$file.tmp" "$file"
 echo "$group $part"
}
export -f run_batch
export SHELLOPTS
for group in {73..84}; do for part in 1 2 3 4;do echo "$group $part";done;done | xargs -n2 -P "${JOBS:-11}" bash -c 'run_batch "$@"' _
