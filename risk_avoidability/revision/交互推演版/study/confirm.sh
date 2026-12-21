#!/bin/bash
# Confirm the nominal-vs-candidate pathwise veto on a held-back set.
# Use the frozen calculation, fixed ODD, same action library and drivers.
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c frozen_a.sha256 corridor.sha256 dominance.sha256 confirm.sha256
export PROGRAM=dominance27.py OPENBLAS_NUM_THREADS=1
for spec in 'repeat2 576 72901947' 'blind2 1152 91833551';do
 set -- $spec
 bash run.sh "$1" 8 "$2" "$3" hold ref direct worst pair raw tail diff soft drop
 python stats27.py "$1"
done
