#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
sha256sum --quiet -c checksums.sha256
python summary27.py --ppo --replay
python guard27.py --replay
