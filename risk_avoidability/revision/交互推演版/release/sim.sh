#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
test -e town27.npz || cp ../carla/town27.npz .
exec /opt/carla/py37/bin/python execute.py --port "${PORT:-26850}" "$@"
