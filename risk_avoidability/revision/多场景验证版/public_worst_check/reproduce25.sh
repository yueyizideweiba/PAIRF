#!/usr/bin/env bash
set -e
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [ "${1:-}" = --simulate ]; then
  : "${HOME25:?Choose a fresh simulation working path}"
  : "${P:?Use the second set of Waymo files}"
  : "${U:?Set the location of the BehaviorBench installation}"
  test ! -e "$HOME25/results"
  export V="$here/../public/adapter"
  (cd "$U";sha256sum --quiet -c "$here/../public/external.sha256")
  source "$here/setup25.sh"
  python "$here/prepare25.py"
  bash "$here/go25.sh" worst "${WORKERS:-2}" idm
  python "$here/compare25.py" --recheck
else
  sha256sum --quiet -c checksums.sha256
  python "$here/compare25.py"
fi
python "$here/track25.py" --check
python "$here/crosscheck25.py"
