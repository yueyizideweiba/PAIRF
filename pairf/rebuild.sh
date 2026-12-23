#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export W="$PWD" ROOT="$PWD/source" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p audit media
for hash in plan.sha256 option.sha256 prospect.sha256 margin.sha256 close.sha256 isolate.sha256;do sha256sum -c "$hash";done
python checkstats.py
python grid_eval.py
python variant_eval.py all fresh
python final_eval.py
python new_eval.py close fresh
python same_eval.py
python verifycam.py
python supplement.py
if [[ "${1:-}" == "--render" ]]; then
    python media.py 01 02 03 04 05 06 07 08 09 10
    python focus.py
    python verify_media.py
fi
