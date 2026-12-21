#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c frozen.sha256 merge.sha256 temporal.sha256
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
dest=${1:-/dev/shm/temporal27}
test ! -e "$dest"
mkdir -p "$dest"
for tag in revisit blind;do
 /opt/carla/py37/bin/python compare.py --port "${PORT:-26942}" --cases "$tag.json" --out "$dest/$tag" --modes ego noP direct early full
 tar -C "$dest" -cf "$dest/$tag.tar" "$tag"
done
