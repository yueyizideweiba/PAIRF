#!/usr/bin/env bash
# 分批跑完整候选池，可反复执行（断点续跑）。两个 worker 先用 --resume 过滤掉
# 已完成的案例，再各取剩余列表的一个**不相交切片**，因此不会重复计算。
#   用法：bash tools/run_benchmark_pool.sh <dataset> <每个worker案例数> [候选上限]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source tools/_env.sh
export RISK_REPO_ROOT=$P
export OMP_NUM_THREADS=1
DS=${1:-rounD}
N=${2:-4}
LIM=${3:-50}
mkdir -p runs/benchmark/pool
TS=$(date +%H%M%S)
B="python3 tools/benchmark_risk_methods.py --cands-dir runs/benchmark --limit $LIM --datasets $DS --resume runs/benchmark/pool/*.json"
$B --slice "0:$N"        --out "runs/benchmark/pool/${DS}_${TS}_w0.json" > "/tmp/${DS}_w0.log" 2>&1 &
$B --slice "$N:$((N*2))" --out "runs/benchmark/pool/${DS}_${TS}_w1.json" > "/tmp/${DS}_w1.log" 2>&1 &
wait
head -n2 "/tmp/${DS}_w0.log"; tail -n1 "/tmp/${DS}_w0.log"
tail -n1 "/tmp/${DS}_w1.log"
