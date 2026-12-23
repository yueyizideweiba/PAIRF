set -eu
source env.sh
BUILD=$(mktemp -d)
export PAIRF_GAP="$BUILD/gap.so"
g++ -std=c++17 -O3 -fPIC -shared gap.cpp -o "$PAIRF_GAP"
workers=${WORKERS:-2}
for ((i=0;i<workers;i++));do python -B evaluate.py "$i" "$workers" > "replay$i.log" 2>&1 & done
wait
