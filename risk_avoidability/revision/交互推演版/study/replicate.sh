#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c frozen_a.sha256
if compgen -G 'results/geom_*.csv.gz' >/dev/null || compgen -G 'results/fixed_*.csv.gz' >/dev/null;then
  echo "Use a new working directory containing the scripts only, without archived results." >&2
  exit 1
fi
export FIXED=1
KINDS=8 PROGRAM=study_dev27.py bash run.sh geom 5 1152 31281647 hold ref pair direct
g++ -std=c++17 -O3 -shared -fPIC branch27.cpp -o lib27.so
KINDS=18 PROGRAM=branch27.py bash run.sh fixed 5 576 41361999 hold ref drop direct worst tail pair raw
python stats27.py geom fixed
