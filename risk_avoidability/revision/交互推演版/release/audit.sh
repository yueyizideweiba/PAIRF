#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PARTS=4
ids=()
for ((i=0;i<PARTS;i++)); do PART=$i python audit.py --commands "$@" & ids+=($!);done
for pid in "${ids[@]}"; do wait "$pid";done
