#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
for scope in freeze extra reserve continuation recovery reactive response calibration truncation trend_guard deficit
do
  sha256sum --check --quiet "${scope}.sha256"
done
python replay.py
python check_extra.py
python audit_reserve.py
python continuation.py
python recovery.py
python reactive.py
python response.py
python calibration.py
python truncation.py
python trend_guard.py
python deficit.py
python webdata.py
python plate.py
python film.py
python hybrid_film.py
python audit.py
python verify_web.py
