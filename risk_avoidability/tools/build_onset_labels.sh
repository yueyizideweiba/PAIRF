#!/usr/bin/env bash
# 逐 recording 生成"冲突已发生"口径的真值标签（horizon 0.4 s）。
# 必须一个进程只读一个 recording：LevelX 的 CSV 在本沙箱里会因内存压力被静默
# 截断，一个进程连读多个 recording 时后面的会只解析出一小部分轨迹。
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source tools/_env.sh
export RISK_REPO_ROOT=$P
OUT=runs/benchmark/labels_parts
mkdir -p "$OUT"
for ds in highD exiD inD rounD; do
  recs=$(python3 -c "
import json
d=json.load(open('runs/benchmark/cands_${ds}.json'))
print(' '.join(str(r) for r in sorted({c['recording'] for c in d['all']})))")
  for r in $recs; do
    f="$OUT/${ds}_${r}.json"
    [ -s "$f" ] && continue
    python3 tools/labels_compound.py --cands-dir runs/benchmark --limit 200 \
      --horizon-s 0.4 --datasets "$ds" --recordings "$r" --out "$f" \
      > /dev/null 2>&1 || echo "  FAIL $ds r$r"
  done
  echo "$ds done"
done
