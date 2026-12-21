#!/usr/bin/env bash
# 为 holdout 候选池生成两套与本方法无关的真值标签：
#   pred/   horizon 3.0 s —— "未来 3 s 内会发生冲突"，用于 TPR/FPR
#   onset/  horizon 0.4 s —— "冲突已经发生"，区间起点才有提前量可言，用于 TTW/TDCR
# 一个进程只读一个 recording（LevelX 的 CSV 在本沙箱会因内存压力被静默截断），
# 但可以两个 recording 并行。可反复执行：已生成的文件会跳过。
#   用法：bash tools/build_holdout_labels.sh [本次最多处理几个任务]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source tools/_env.sh
export RISK_REPO_ROOT=$P
export OMP_NUM_THREADS=1
BUDGET=${1:-8}
done_n=0
for kind in pred onset; do
  [ "$kind" = pred ] && H=3.0 || H=0.4
  OUT=runs/benchmark/labels_$kind
  mkdir -p "$OUT"
  for ds in highD exiD inD rounD; do
    recs=$(python3 -c "
import json
d=json.load(open('runs/benchmark/holdout_${ds}.json'))
print(' '.join(str(r) for r in sorted({c['recording'] for c in d['all']})))")
    for r in $recs; do
      f="$OUT/${ds}_${r}.json"
      [ -s "$f" ] && continue
      [ "$done_n" -ge "$BUDGET" ] && { echo "本次预算用尽，重跑本脚本继续"; exit 0; }
      python3 tools/labels_independent.py --datasets "$ds" --recordings "$r" \
        --horizon-s "$H" --out "$f" > /dev/null 2>&1 || echo "  FAIL $kind $ds r$r" &
      done_n=$((done_n + 1))
      # 两个并行（沙箱 2 核）
      if [ $((done_n % 2)) -eq 0 ]; then wait; echo "  $kind $ds ... $done_n"; fi
    done
  done
  wait
  echo "$kind: 已有 $(ls "$OUT" | wc -l) 个 recording"
done
