set -eu
export PYTHONPATH="$(pwd)"
source env.sh
export PAIRF_GAP="$(mktemp -d)/gap.so"
g++ -O3 -std=c++17 -shared -fPIC gap.cpp -o "$PAIRF_GAP"
cd confirm
ln -sfn ../map37.pt map37.pt
ln -sfn ../geo geo
python -B ../prepconf.py
python -B ../runconf.py 0 >run0.log 2>&1 &
python -B ../runconf.py 1 >run1.log 2>&1 &
wait
python -B ../ablate.py >ablog
