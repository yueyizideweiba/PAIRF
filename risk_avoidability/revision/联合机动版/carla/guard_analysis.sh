set -euo pipefail
python guard_summary.py
python - <<'PY'
from check import evaluate,save,Path
for stage in ['guard_mixed','guard_study','guard_confirm','guard_diagnostic','yielding','guard_yielding']:
    rows=[evaluate(p) for p in sorted(Path(stage).glob('*/*.json.gz'))]
    save(stage+'.csv',rows)
    print(stage,len(rows),max(row['offE_area'] for row in rows),flush=True)
PY
python overlaps.py
