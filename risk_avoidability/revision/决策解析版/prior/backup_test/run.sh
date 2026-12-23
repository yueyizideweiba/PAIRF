#!/usr/bin/env bash
# Matched counterfactual. Disable only optimization of braking at the second update.
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c rule.sha256
pids=()
for dir in continuous confirmation;do
  (cd "../$dir";sha256sum --quiet -c frozen.sha256)
  mkdir -p "$dir" results
  cp "../$dir/"{planner.hpp,trial.cpp,dynamics.hpp} "$dir/"
  python - "$dir" <<'PY'
from pathlib import Path
import sys
p=Path(sys.argv[1])
a=p/'planner.hpp'
s=a.read_text()
key='if(z.e>eps&&j+x.d+5<steps)'
assert s.count(key)==1
a.write_text(s.replace(key,'if(false)'))
t=p/'trial.cpp';s=t.read_text()
k='for(int m=0;m<modes;m++){'
assert s.count(k)==2
t.write_text(s.replace(k,'for(int m : {0,1,5,9,13}){'))
PY
  g++ -std=c++17 -O3 "$dir/trial.cpp" -o "$dir/replay"
  for file in ../"$dir"/results/*.csv.gz;do
    name=${file##*/};suite=${name%%-*}
    seed=$(gzip -dc "$file"|awk -F, 'NR==2{print $1}')
    ("$dir/replay" "$suite" 512 "$seed" | gzip -n >"results/$name.tmp" && mv "results/$name.tmp" "results/$name") &
    pids+=("$!")
    if ((${#pids[@]}==8));then for pid in "${pids[@]}";do wait "$pid";done;pids=();fi
  done
done
for pid in "${pids[@]}";do wait "$pid";done
