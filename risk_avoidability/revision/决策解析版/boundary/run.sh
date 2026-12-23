#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c frozen.sha256
g++ -O3 -std=c++17 -Wall -Wextra trial.cpp -o driver
mkdir -p results
for phase in "25 26 27 28";do
  pids=()
  for group in $phase;do
    for part in 1 2 3 4;do
      seed=$((52315530+group*9751+part*6161))
      file="results/$group-$part.csv.gz"
      (./driver "$group" 512 "$seed" |gzip -n >"$file.tmp" && mv "$file.tmp" "$file") &
      pids+=("$!")
    done
  done
  for pid in "${pids[@]}";do wait "$pid";done
done
