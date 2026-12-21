#!/bin/bash
set -euo pipefail
sha256sum -c extension.sha256 frozen.sha256
folder=${1:-/dev/shm/road30/extension}
./py simulate.py --port 26892 --cases extension.json --out "$folder" --modes 111full 111ego 111noP 111direct --names leftgap0 leftgap1 leftgap2 leftgap3 &
left=$!
./py simulate.py --port 26880 --cases extension.json --out "$folder" --modes 111full 111ego 111noP 111direct --names mergegap0 mergegap1 mergegap2 mergegap3
wait "$left"
