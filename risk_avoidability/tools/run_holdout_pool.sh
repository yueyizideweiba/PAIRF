#!/usr/bin/env bash
# 分批跑 holdout 候选池（QTP 未见过的 recording），可反复执行（断点续跑）。
#   用法：bash tools/run_holdout_pool.sh <dataset> <每个worker案例数>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source tools/_env.sh
export RISK_REPO_ROOT=$P
export OMP_NUM_THREADS=1
DS=${1:-rounD}
N=${2:-4}
mkdir -p runs/benchmark/hpool
TS=$(date +%H%M%S)
B="python3 tools/benchmark_risk_methods.py --cands-tpl runs/benchmark/holdout_%s.json \
   --limit 200 --datasets $DS --resume runs/benchmark/hpool/*.json"
$B --slice "0:$N"        --out "runs/benchmark/hpool/${DS}_${TS}_w0.json" > "/tmp/h${DS}_w0.log" 2>&1 &
$B --slice "$N:$((N*2))" --out "runs/benchmark/hpool/${DS}_${TS}_w1.json" > "/tmp/h${DS}_w1.log" 2>&1 &
wait
head -n2 "/tmp/h${DS}_w0.log"; tail -n1 "/tmp/h${DS}_w0.log"
tail -n1 "/tmp/h${DS}_w1.log"
