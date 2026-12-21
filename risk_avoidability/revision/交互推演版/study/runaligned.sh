#!/bin/bash
# Use an empty field27/results directory for simulation; existing fixed/geom
# files may remain. No changes are made to field20 or field25 sources.
set -euo pipefail
cd "$(dirname "$0")"
export FIXED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export V="${V:-$(dirname "$PWD")/field20}"
if [[ "${1:-run}" != audit ]]; then
  sha256sum -c frozen_a.sha256
  if compgen -G 'results/aligned_*.csv.gz' >/dev/null; then
    echo "Archive or relocate prior aligned results before running. Use bash runaligned.sh audit for statistics." >&2
    exit 1
  fi
  python - <<'PY' | g++ -std=c++17 -x c++ -O3 -shared -fPIC - -o aligned_roll27.so
import hashlib, os
from pathlib import Path
src=(Path(os.environ["V"])/"roll15.cpp").read_bytes()
assert hashlib.sha256(src).hexdigest()=="338085326f28bb39414e7cffe4c8bf5e88851e2e3cf9be22bd7c53b71c16cf38"
assert src.count(b"dy=e.y-c.y")==1
print(src.decode().replace("dy=e.y-c.y","dy=-c.y"))
PY
  if [[ ! -f lib27.so ]]; then
    g++ -std=c++17 -O3 -shared -fPIC branch27.cpp -o lib27.so
  fi
  PROGRAM=aligned27.py bash run.sh aligned "${PARTS:-9}" 576 41361999 hold ref drop direct worst tail pair raw
fi
python stats27.py aligned
python - <<'PY'
from stats27 import read, base
import pandas as pd
keys=["kind","seed","case","mode"]
a=read("aligned").set_index(keys).sort_index()
assert a.shape[0]==8*10368 and a.index.is_unique
assert a.groupby(level=["kind","mode"]).size().eq(576).all()
if len(list((base/"results").glob("fixed_*.csv.gz")))==18:
    f=read("fixed").set_index(keys).sort_index()
    assert a.index.equals(f.index)
    # added/saved are computed against each version's nominal ego policy.
    # Neither column is an observable outcome of the shared hold trajectory.
    def hold_outcomes(frame):
        return frame.xs("hold",level="mode").drop(columns=["added","saved"])
    pd.testing.assert_frame_equal(hold_outcomes(a),hold_outcomes(f),check_exact=True)
    print("fixed vs aligned, same case keys and identical hold trajectories' recorded outcomes")
    for k in ["ref","direct","tail","pair"]:
        before=f.xs(k,level="mode")
        after=a.xs(k,level="mode")
        print(k,"aligned vs frozen nominal, ego contacts lost, gained",int((before.ego&~after.ego).sum()),int((~before.ego&after.ego).sum()))
PY
