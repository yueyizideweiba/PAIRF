#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
base=$(mktemp -d /tmp/sg27.XXXXXXXX)
echo $base
unzip -q base.zip -d "$base"
mkdir -p "$base/field27"
cp *.py *.cpp *.sh *.sha256 *.txt "$base/field27/"
cd "$base"
export R="$base/risk_avoidability" V="$base/field20" X="$base/field25"
bash field25/rebuild26.sh build
cd field27
g++ -O3 -fPIC -shared -std=c++17 branch27.cpp -o lib27.so
sed '/  if compgen/,+3d;/  PROGRAM=/,$d' runaligned.sh > prepare27.sh
echo fi >> prepare27.sh
bash prepare27.sh
export FIXED=1 OPENBLAS_NUM_THREADS=1
source env27.sh
python - <<'PY'
from aligned27 import s,aligned_nominal_model
from stats27 import read
aligned_nominal_model()
s.run('smoke','distance',41361999,12,True,['hold','ref','tail','direct'])
assert len(read('smoke'))==48
PY
