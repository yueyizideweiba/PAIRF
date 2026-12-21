#!/usr/bin/env bash
# First launch server25.sh or an equivalent clean CARLA 0.9.15 world.
set -euo pipefail
cd "$(dirname "$0")"
export T=$(mktemp -d "${TMPDIR:-/tmp}"/pairf-carla.XXXXXXXX)
export D="${1:-$T/new}"
P=${CARLA_PYTHON:-/opt/carla/py37/bin/python}
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$D/logs"
echo "Simulator data $T     New outputs $D"
if [[ $D -ef . || -e $D/grid.tar || -e $D/logs/queue_mean.mp4 ]]; then
    echo "Choose a fresh output directory." >&2
    exit 1
fi
port=${PORT:-26850}
"$P" system25.py --port "$port" --cases grid.json --out "$T/grid" --modes ego noP mean direct
tar -C "$T" -cf "$D/grid.tar" grid
python grid25.py "$D/grid.tar" "$D" | tee "$D/grid.txt"
for case in queue merge; do
    "$P" system25.py --port "$port" --cases "$case.json" --out "$T/film" --film
done
"$P" system25.py --port "$port" --cases cross.json --out "$T/film" --modes coast mean --film
"$P" system25.py --port "$port" --cases cross.json --out "$T/test" --modes noP
cp "$T/test/cross/noP.json.gz" "$D/logs/cross_noP.json.gz"
python raw25.py
python verify25.py "$D" | tee "$D/validation.txt"
for case in queue merge cross; do
    python show25.py "$case" --root "$D" --raw "$T/film" --font "${SIMSUN:-/usr/local/share/fonts/simsun.ttc}"
done
