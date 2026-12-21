#!/usr/bin/env bash
# Always write to a fresh private directory. Never replace archived outputs.
set -euo pipefail
base=$(cd "$(dirname "$0")" && pwd)
out=$(mktemp -d "${TMPDIR:-/tmp}/pairf-work.XXXXXXXX")
printf 'Working copy %s\n' "$out"
cd "$out"
export REFERENCE="$base/old" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
case "${1:-stats}" in
 stats|new)
  for d in . extended anticipatory continuous confirmation;do
    mkdir -p "$d"
    cp "$base/$d"/{*.hpp,trial.cpp,run.sh,analyze.py,frozen.sha256,plan.txt} "$d/"
    (cd "$d"
     sha256sum --quiet -c frozen.sha256
     if [[ ${1:-stats} == new ]];then bash run.sh; else cp -r "$base/$d/results" .; fi
     python analyze.py > report.log
     for name in totals.csv tests.csv; do cmp "$name" "$base/$d/$name"; done
     gzip -dc discordant.csv.gz | cmp - <(gzip -dc "$base/$d/discordant.csv.gz")
     echo "$d PASS")
  done
  cp "$base/event_audit.py" .
  python event_audit.py
  cmp windows.csv "$base/windows.csv"
  echo "Event windows PASS";;
 forks|old)
  unzip -q "$base/base.zip"
  mkdir -p old/results
  cp "$base/old"/{*.py,*.sh,*.cpp,*.sha256,*.txt} old/
  cp "$base"/{forks.py,env.sh} .
  export V="$out/field20" X="$out/field25" R="$out/risk_avoidability" FIXED=1
  bash field25/rebuild26.sh build
  (cd old
   sha256sum --quiet -c *.sha256
   g++ -std=c++17 -O3 -shared -fPIC branch27.cpp -o lib27.so
   sed 's/dy=e.y-c.y/dy=-c.y/' "$V/roll15.cpp" | g++ -std=c++17 -x c++ -O3 -shared -fPIC - -o aligned_roll27.so
   if [[ $1 == old ]];then bash replay.sh; fi)
  source "$out/env.sh"
  python "$out/forks.py"
  for name in steps.csv commands.csv forks.csv;do cmp "$out/$name" "$base/$name"; done
  echo "Forks PASS";;
 *) echo "Usage: bash reproduce.sh [stats|new|forks|old]" >&2; exit 2;;
esac
