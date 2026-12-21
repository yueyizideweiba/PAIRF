#!/usr/bin/env bash
# 分批跑"干净池"：排除预测器训练/验证 recording **以及共形标定 recording**。
# 可反复执行（断点续跑）。
#   用法：bash tools/run_clean_pool.sh <dataset> <每个worker案例数>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source tools/_env.sh
export RISK_REPO_ROOT=$P
export OMP_NUM_THREADS=1
DS=${1:-rounD}
N=${2:-3}
mkdir -p runs/benchmark/cpool
TS=$(date +%H%M%S)
B="python3 tools/benchmark_risk_methods.py --cands-tpl runs/benchmark/clean_%s.json \
   --limit 200 --datasets $DS --resume runs/benchmark/cpool/*.json"
$B --slice "0:$N"        --out "runs/benchmark/cpool/${DS}_${TS}_w0.json" > "/tmp/c${DS}_w0.log" 2>&1 &
$B --slice "$N:$((N*2))" --out "runs/benchmark/cpool/${DS}_${TS}_w1.json" > "/tmp/c${DS}_w1.log" 2>&1 &
wait
head -n2 "/tmp/c${DS}_w0.log"; tail -n1 "/tmp/c${DS}_w0.log"
tail -n1 "/tmp/c${DS}_w1.log"
