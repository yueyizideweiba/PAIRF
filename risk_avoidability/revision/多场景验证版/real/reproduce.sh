#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../../.."
export PYTHONPATH="$PWD/revision/triad:$PWD/revision/paper:$PWD:$PWD/.."
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ "${1:-}" == --check ]]; then
  python "$HERE/natural.py" --check round junction merge
  python -c 'import sys;sys.path.insert(0,sys.argv[1]);import fig6' "$HERE"
  exit
fi
export Z="${1:-$HERE}"
mkdir -p "$Z"
python "$HERE/fig6.py"
python "$HERE/sidepass.py"
python "$HERE/natural.py" round junction merge
