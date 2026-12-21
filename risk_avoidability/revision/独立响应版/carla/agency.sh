#!/bin/bash
set -euo pipefail
sumfile=agency.sha256
sha256sum -c "$sumfile" frozen.sha256
dir=${1:-/dev/shm/road30/agents}
./py background.py --port "${PORT:-26892}" --cases test.json --names merge1 merge2 --out "$dir" --modes 111full
./py background.py --port "${PORT:-26880}" --cases test.json --names occluded1 occluded2 --out "$dir" --modes 111full
