#!/bin/bash
set -euo pipefail
sha256sum -c frozen.sha256 joint.sha256
out=${1:-/dev/shm/road30/joint}
./py coupled.py --port "${PORT:-26982}" --cases joint.json --out "$out" --modes 111ego 111noP 111direct 111full
