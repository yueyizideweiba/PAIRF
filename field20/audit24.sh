#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for manifest in study/x21/*.sha256 study/x21pub/adapter.sha256; do sha256sum --quiet -c "$manifest"; done
report=$(mktemp)
trap 'rm -f "$report"' EXIT
sha256sum study/x21/{final,paired,locked,matched,cautious,conservative}_*.csv study/x21pub/{summary,episodes,sensitivity23,motion,smarttraffic}.csv >"$report"
python final21.py main extra hidden fresh outside
python final22.py main extra hidden fresh outside final
python final23.py outside final audit
bash reproduce21pub.sh
python monitor23.py
sha256sum --quiet -c "$report"
python - <<'PY'
import verify13,formula5
from pathlib import Path
for stem in ('integrated','compact'):
 print(verify13.paper(stem))
 assert not list(formula5.check(Path(stem+'.pdf')))
PY
if [ -d carla ]; then (cd carla; sha256sum --quiet -c SHA256SUMS; python verify.py); fi
echo 'All archived checks passed.'
