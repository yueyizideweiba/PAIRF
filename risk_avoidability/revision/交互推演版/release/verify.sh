#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c frozen.sha256 merge.sha256
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
dest=${1:-/dev/shm/mrg27}
test ! -e "$dest"
mkdir -p "$dest"
for tag in repeat check;do
 /opt/carla/py37/bin/python merge.py --port "${PORT:-26850}" --cases "$tag.json" --out "$dest/$tag" --modes ego noP full direct
 tar -C "$dest" -cf "$dest/$tag.tar" "$tag"
done
