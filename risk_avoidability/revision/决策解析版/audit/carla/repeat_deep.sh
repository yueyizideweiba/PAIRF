#!/usr/bin/env bash
set -euo pipefail
src=$(realpath "$1/crash/deepaccident")
data=$(realpath "$2")
work=$(mktemp -d)
echo "Working in $work"
cd "$work"
cp "$src"/{*.py,run38.sh,env.sh,map37.pt,gap.cpp} .
for f in geo tracks confirm/tracks external/tracks; do mkdir -p "$(dirname "$f")";ln -s "$data/$f" "$f";done
mkdir third
cp "$src/third/monitor.py" third
source env.sh
bash run38.sh > first.log
(cd third && ln -s ../external/tracks tracks && ln -s ../geo geo && for p in ../{method,margin,evaluate,timely,aggregate,road_fit,road_data,detection,surface}.py ../{run38.sh,env.sh,map37.pt,gap.cpp};do ln -s "$p" "$(basename "$p")";done && bash run38.sh > second.log)
python lane_check.py > lane.log
python geometry.py
python - "$src" <<'PY'
import pandas as pd,sys,hashlib
from pathlib import Path
for sub in (Path('.'),Path('third')):
    for name in ('roles','warnings','replay','proposals','direction','direction_choices','direction_results'):
        p=sub/(name+'.csv'); q=Path(sys.argv[1])/p
        x=pd.read_csv(p); y=pd.read_csv(q)
        pd.testing.assert_frame_equal(x,y,check_dtype=False,rtol=1e-7,atol=1e-7)
        print(p,len(x),hashlib.sha256(p.read_bytes()).hexdigest(),p.read_bytes()==q.read_bytes())
PY
