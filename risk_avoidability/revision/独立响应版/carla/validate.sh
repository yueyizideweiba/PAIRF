#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
sha256sum --quiet -c frozen.sha256 tail.sha256 agency.sha256 extension.sha256 joint.sha256
for q in raw:results agents:agency camera:demo tail:tail development:failed extension:extension joint:joint; do
 out=$(mktemp)
 python check.py "${q%:*}" "$out" >/dev/null
 cmp "$out" "${q#*:}.csv"
 rm "$out"
 echo "$q matched"
done
python diagnostics.py
python historical_check.py
python opportunities.py
python joint_stats.py
python re_rank.py
python audit.py
