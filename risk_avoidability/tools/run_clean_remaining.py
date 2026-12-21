#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把"干净池"里尚未跑完的候选补齐（断点续跑 + 并行 + 失败重试）。

与 run_clean_pool.sh 的区别：那边用 `--slice` 切片，切片是在 `--resume` 过滤
**之后**生效的，多个 worker 若快照时间不同就会错位，导致候选被永久跳过（实测
175 个候选只跑到 151 个）。这里改成显式枚举缺失的 (ds, rec, ego)，用
`--cases` 精确指定，不依赖切片语义，多个 worker 之间也不会互相影响。

用法：
    python tools/run_clean_remaining.py               # 补齐全部数据集
    python tools/run_clean_remaining.py --workers 5   # 并发数
    python tools/run_clean_remaining.py --dry-run     # 只报告缺多少
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = ("highD", "inD", "exiD", "rounD")
CPOOL = os.path.join(ROOT, "runs", "benchmark", "cpool")


def key_of(c):
    return (c["dataset"], int(c["recording"]), int(c["ego"]), int(c["start"]))


def done_keys(pattern=None):
    seen = set()
    for p in sorted(glob.glob(pattern or os.path.join(CPOOL, "*.json"))):
        try:
            doc = json.load(open(p, encoding="utf-8"))
        except Exception:            # 半截 JSON（被 timeout 打断）
            continue
        for c in doc.get("cases", []):
            try:
                seen.add(key_of(c))
            except KeyError:
                continue
    return seen


def pool_cases(ds):
    p = os.path.join(ROOT, "runs", "benchmark", "clean_%s.json" % ds)
    doc = json.load(open(p, encoding="utf-8"))
    items = sorted(doc["all"], key=lambda c: -float(c.get("geo_score") or 0.0))
    return [{"dataset": ds, "recording": int(c["recording"]),
             "ego": int(c["ego"]), "start": int(c["start"])} for c in items]


def child_env():
    env = dict(os.environ)
    d = os.path.join(ROOT, "highD_inD_exiD_rounD")
    env.update({
        "RISK_REPO_ROOT": ROOT,
        "AVF_DATA_HIGHD": os.path.join(d, "highD-dataset", "highD-dataset-v1.0", "data"),
        "AVF_DATA_IND": os.path.join(d, "inD-dataset", "data"),
        "AVF_DATA_ROUND": os.path.join(d, "rounD-dataset", "data"),
        "AVF_DATA_EXID": os.path.join(d, "exiD-dataset", "data"),
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    })
    return env


def run_chunk(cases, out, env, timeout):
    arg = ",".join("%s:%d:%d" % (c["dataset"], c["recording"], c["ego"])
                   for c in cases)
    ds = cases[0]["dataset"]
    cmd = [sys.executable, os.path.join(ROOT, "tools", "benchmark_risk_methods.py"),
           "--cands-tpl", "runs/benchmark/clean_%s.json", "--limit", "200",
           "--datasets", ds, "--cases", arg, "--out", out]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, cwd=ROOT, env=env, timeout=timeout,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        rc = r.returncode
        tail = (r.stdout or b"").decode("utf-8", "replace").strip().splitlines()
        tail = tail[-1] if tail else ""
    except subprocess.TimeoutExpired:
        rc, tail = -9, "timeout after %ds" % timeout
    n = 0
    try:
        n = len(json.load(open(out, encoding="utf-8"))["cases"])
    except Exception:
        n = 0
    print("[%s] %d/%d 例 → %d 例  %5.0fs  rc=%d  %s"
          % (ds, n, len(cases), n, time.time() - t0, rc, tail), flush=True)
    return rc, n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--chunk", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    os.makedirs(CPOOL, exist_ok=True)
    stamp = time.strftime("%H%M%S")
    env = child_env()
    total_missing = 0
    for rnd in range(a.rounds):
        seen = done_keys()
        missing = [c for ds in DATASETS for c in pool_cases(ds)
                   if (c["dataset"], c["recording"], c["ego"], c["start"]) not in seen]
        print("round %d: 已完成 %d，缺 %d（%s）"
              % (rnd, len(seen), len(missing),
                 "、".join("%s %d" % (ds, sum(1 for c in missing
                                             if c["dataset"] == ds))
                           for ds in DATASETS)), flush=True)
        total_missing = len(missing)
        if not missing or a.dry_run:
            break
        chunks = [missing[i:i + a.chunk] for i in range(0, len(missing), a.chunk)]
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(run_chunk, ch, os.path.join(
                CPOOL, "%s_%s_r%d_%d.json" % (ch[0]["dataset"], stamp, rnd, i)),
                env, a.timeout) for i, ch in enumerate(chunks)]
            for f in futs:
                f.result()

    seen = done_keys()
    left = []
    for ds in DATASETS:
        for c in pool_cases(ds):
            if (c["dataset"], c["recording"], c["ego"], c["start"]) not in seen:
                left.append(c)
    print("\n最终：已完成 %d，仍缺 %d" % (len(seen), len(left)), flush=True)
    for c in left:
        print("  缺 %s r%d ego %d start %d"
              % (c["dataset"], c["recording"], c["ego"], c["start"]), flush=True)
    return 0 if not left else 1


if __name__ == "__main__":
    sys.exit(main())
