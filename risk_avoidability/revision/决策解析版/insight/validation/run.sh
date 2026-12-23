#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export OUT=${OUT:-$(mktemp -d)}
mkdir -p "$OUT"
export PORT=${PORT:-26946}
sha256sum --quiet -c plan.sha256
here="$PWD"
cd ../../comparison
./do --cases "$here/cases.json" --modes basiceq behavioreq full --out "$OUT/agents"
cd ../carla
./py react.py --port "$PORT" --cases "$here/cases.json" --modes full direct noP --out "$OUT/reserve"
echo "$OUT"
