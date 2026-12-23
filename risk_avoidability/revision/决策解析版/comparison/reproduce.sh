#!/usr/bin/env bash
# Run from the comparison directory. Results are never written over the release.
set -euo pipefail
cd "$(dirname "$0")"
export REPORT=${REPORT:-$(mktemp -d)}
mkdir -p "$REPORT"
export PYTHONDONTWRITEBYTECODE=1
export CARLA_ROOT=${CARLA_ROOT:-/opt/carla}
export PORT=${PORT:-26941}
export RESULTS=${RESULTS:-.}
if [[ ${1:-} == simulate ]]; then
  : "${CARLA_ROOT:?}"
  (cd "$CARLA_ROOT/PythonAPI/carla";sha256sum -c -) < agents.sha256
  export RESULTS="$REPORT/rerun"
  if [[ -e "$RESULTS" ]]; then echo "Use a fresh REPORT directory for new physics rollouts." >&2;exit 1;fi
  ./do --cases show.json --modes basic behavior basiceq behavioreq full --out "$RESULTS/demo"
  ./do --cases show.json --names middle --modes full behavioreq basiceq one --film --out "$RESULTS/camera"
  ./do --cases frozen.json --modes basic behavior basiceq behavioreq full --out "$RESULTS/test"
fi
"${ANALYSIS_PYTHON:-python}" compare_agents.py
"${ANALYSIS_PYTHON:-python}" event_scan.py
"${ANALYSIS_PYTHON:-python}" first_event.py
echo "Review files saved in $REPORT"
