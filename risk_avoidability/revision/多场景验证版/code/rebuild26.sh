#!/usr/bin/env bash
# Run from field25 in an extracted, writable reproduction bundle.
set -euo pipefail
X="$(cd "$(dirname "$0")" && pwd)"
export R="$(cd "$X/../risk_avoidability" && pwd)"
source "$X/../field20/env21.sh"
export PYTHONPATH="$X:$PYTHONPATH"
export MKL_NUM_THREADS=1
cd "$R"
for arg in response5:long5 response10:ego10 response14:ego14 roll15:roll15 time18:time18;do
    g++ -O3 -march=native -fPIC -std=c++17 -shared "$V/${arg%:*}.cpp" -o "$V/${arg#*:}.so"
done
g++ -O3 -march=native -fPIC -std=c++17 -shared "$X/queue26.cpp" -o "$X/queue26.so"
case "${1:-smoke}" in
 build) exit 0;;
 smoke)
 python - "$X" <<'PY'
from pathlib import Path
import runpy,sys,tempfile,pandas as pd
X=Path(sys.argv[1])
s=runpy.run_path(str(X/'queue26.py'))['s']
# Use the full seeded draw and evaluate its first 8 cases.
sample=s.trial17.sample
s.trial17.sample=lambda kind,n,seed:sample(kind,n,seed).iloc[:8].copy()
with tempfile.TemporaryDirectory() as target:
    s.output=Path(target)
    s.run('sample','restart',15237263,576,True,'hold ref adapt queue drop direct worst'.split())
    df=pd.read_csv(s.output/'sample_restart.csv.gz')
    orig=pd.read_csv(X/'results/qtest_restart.csv.gz')
    def get(d):
        return d[d.case<8].set_index(['mode','case']).sort_index()[['stop','hit','ego','FR','FC','RC','new','success','changed']]
    pd.testing.assert_frame_equal(get(df),get(orig))
    print('Numerical smoke test passed')
PY
 if test -e "$X/test_queue26.py";then python "$X/test_queue26.py";fi;;
 full)
 N=${WORKERS:-4}
 # Each run has a dedicated directory and refuses to overwrite data.
 out="$(mktemp -d "$X/experiment.XXXXXXXX")"; echo "$out"
 cp "$X"/*25.py "$X"/*26.py "$X"/*25.sh "$X"/*26.sh "$X/queue26.so" "$out/"
 cd "$out"
 bash run25.sh dev "$N"
 bash run25.sh new "$N" hold ref legacy adapt adaptdrop adaptraw adaptlate
 bash strong25.sh independent "$N"
 bash strong25.sh factor "$N"
 bash turn25.sh turn "$N"
 bash queue26.sh qtest "$N"
 bash qrep26.sh qrep "$N"
 bash fallback26.sh side "$N"
 python analysis25.py dev new independent factor turn qtest qrep side
 python transition25.py;;
 *) echo 'Use build, smoke or full';exit 1;;
esac
