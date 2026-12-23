#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c frozen.sha256
g++ -O3 -march=native -std=c++17 -Wall -Wextra trial.cpp -o driver
mkdir -p results
for phase in "9 10 11 12" "13 14 15 16";do
  pids=()
  for group in $phase;do
    for part in 1 2 3 4;do
      start=92613528
      if (( group < 11 ));then start=76170413;elif (( group < 13 ));then start=46987514;fi
      seed=$((start+group*981+part*7141))
      file="results/$group-$part.csv.gz"
      (./driver "$group" 512 "$seed" |gzip -n >"$file.tmp" && mv "$file.tmp" "$file") &
      pids+=("$!")
    done
  done
  for pid in "${pids[@]}";do wait "$pid";done
done
