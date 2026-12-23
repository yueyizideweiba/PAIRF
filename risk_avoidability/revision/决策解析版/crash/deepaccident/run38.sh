set -eu
source env.sh
export PAIRF_GAP="$(mktemp -d)/gap.so"
g++ -std=c++17 -O3 -fPIC -shared gap.cpp -o "$PAIRF_GAP"
python monitor.py
sha256sum detection.py monitor.py timely.py method.py evaluate.py road_fit.py road_data.py map37.pt margin.py surface.py gap.cpp > logic.sha256
python timely.py 0 3 > 0.log 2>&1 & p0=$!
python timely.py 1 3 > 1.log 2>&1 & p1=$!
python timely.py 2 3 > 2.log 2>&1 & p2=$!
wait "$p0"
wait "$p1"
wait "$p2"
python aggregate.py
