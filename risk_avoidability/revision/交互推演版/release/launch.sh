#!/bin/bash
set -eu
cd "$(dirname "$0")"
sha256sum -c frozen.sha256
out=${1:-/dev/shm/resume27}
test ! -e "$out"
mkdir -p "$out"
bash sim.sh --out "$out/film" --film --cases film.json --modes full noP
python ../carla/raw27.py "$out/film" "$out"
bash sim.sh --out "$out/panel" --cases panel.json --modes ego noP full direct
tar -C "$out" -cf "$out/panel.tar" panel
