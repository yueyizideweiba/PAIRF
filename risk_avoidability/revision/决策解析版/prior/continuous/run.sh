#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c frozen.sha256
g++ -O3 -std=c++17 -Wall -Wextra trial.cpp -o driver
mkdir -p results
for group in 9 10;do
 for part in 1 2 3 4;do
 seed=$((76170413 + group * 981 + part * 7141))
 (./driver "$group" 512 "$seed" | gzip -n >"results/$group-$part.csv.gz.tmp" && mv "results/$group-$part.csv.gz.tmp" "results/$group-$part.csv.gz") &
 done
 for pid in $(jobs -p);do wait "$pid";done
done
