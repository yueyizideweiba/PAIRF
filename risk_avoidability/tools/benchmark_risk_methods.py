#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""风险识别对比实验（本方法 vs TTC / THW / RSS / NC Field）的逐帧取数。

协议（对标 RiskNet, Liu et al., TR-E 2026, §5.2.4，但做了三处加强）：
  * 数据：四个 LevelX 数据集（highD/inD/exiD/rounD），而不是只有 highD —— 高速
    自由流里交叉冲突根本不出现，只在 highD 上比会掩盖纵向判据的真实短板；
  * 候选抽样：沿用 `tools/paper_cases.py` A 段的**纯几何**规则预筛（机动幅度 /
    最近间距 / TTC 波动 / 邻车数），与真值标签无关，等价于 RiskNet 的"基于规则
    的候选风险区间抽取"。每个数据集取预筛得分前 20 的 ego×时间窗；
  * 真值：复合冲突标签（未来 3 s 内车道内面间距 <1 m 或 DRAC >3 m/s²），由真值
    轨迹计算，与任何预测器无关，再按形态学规则连成风险区间（见 score 脚本）。

逐帧输出五个方法的连续分数，供后续在**同一误报预算**下扫阈值：
    ours  = p_hit0（概率可规避集求解器给出的接触概率）
    s_ttc = 1/TTC（二维恒速 OBB 接触时间）
    s_thw = 1/THW
    s_rss = −RSS 安全距离余量
    s_ncf = NC Field（Kolekar 驾驶员风险场）读数
所有方法共享同一帧、同一参与者集合（60 m 内最近 5 个）与同一真值状态，满足
"identical input conditions"。

用法（按案例分批，避免单次 bash 超时）：
    python3 tools/benchmark_risk_methods.py --datasets highD --limit 20 \
        --out runs/benchmark/frames_highD.json
    python3 tools/benchmark_risk_methods.py --merge runs/benchmark/frames_*.json \
        --out runs/benchmark/frames_all.json
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import glob
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG, levelx_adapter as LA  # noqa: E402
from experiments.prediction import conformal as CF  # noqa: E402
from experiments.solver import action_conditioned_solver as ACS  # noqa: E402
from tools import risk_baselines as RB  # noqa: E402

PARAMS = {"mu": 0.8, "t_react": 0.7, "jerk_mps3": 20.0, "cap_brake_mps2": 7.75,
          "cap_lat_mps2": 7.75, "lateral_clearance_margin_m": 0.2}
HORIZON, DT, EPS, MAXP = 3.0, 0.2, 0.05, 5
RADIUS_M = 60.0
GATE_TAU, GATE_K, GATE_W = 0.05, 2, 3


def gate_of(prob_hist, frame):
    frames = sorted(f for f in prob_hist if f <= frame)[-GATE_W:]
    hits = sum(1 for f in frames if prob_hist[f] > GATE_TAU)
    return {"block": bool(hits >= GATE_K), "hits": hits, "window": len(frames),
            "tau": GATE_TAU, "k": GATE_K,
            "probability": float(prob_hist.get(frame, 0.0))}


def run_case(case, qtp, cal_q, cfg, stride=2, verbose=True):
    ds = case["dataset"]
    rid, ego, start = int(case["recording"]), int(case["ego"]), int(case["start"])
    ddir = REG.resolve_data_dir(ds, cfg)
    fps = float(LA.read_recording(ds, ddir, rid).get("fps") or 25.0)
    fut = int(round(HORIZON * fps))
    frames = list(range(start, start + int(case.get("frames", 250)), stride))
    rows, prob_hist = [], {}
    t0 = time.time()
    for f in frames:
        try:
            win = LA.build_window(ds, rid, f, ego, history_frames=12,
                                  future_frames=fut, data_dir=ddir, config=cfg,
                                  require_future=False)
        except Exception:  # noqa: BLE001
            continue
        ctx = win.online_context()
        est = (ctx.tracks.get(ego) or {}).get(f)
        if est is None:
            continue
        near = []
        for t in ctx.track_ids:
            st = (ctx.tracks.get(int(t)) or {}).get(f)
            if st is None or int(t) == ego:
                continue
            near.append((math.hypot(st.position[0] - est.position[0],
                                    st.position[1] - est.position[1]), int(t)))
        pids = [t for d, t in sorted(near) if d <= RADIUS_M][:MAXP]
        if not pids:
            continue
        others = [o for o in ((ctx.tracks.get(p) or {}).get(f) for p in pids)
                  if o is not None]
        hist = [s for fr, s in sorted((ctx.tracks.get(ego) or {}).items())
                if fr <= f]
        base = RB.all_baselines(est, others, hist=hist, fps=fps)

        # --- 本方法：QTP + 共形 + 解析积分 + 可达集 r_u + 边界门控
        try:
            bq_ego = qtp.predict(ctx)
            bc_ego, _ = CF.apply_to_batch(copy.deepcopy(bq_ego), cal_q, group=ds)
        except Exception:  # noqa: BLE001
            continue
        B, ok = {}, True
        for p in pids:
            c2 = dataclasses.replace(ctx, ego_id=int(p))
            try:
                bq = qtp.predict(c2)
                bcal, _ = CF.apply_to_batch(copy.deepcopy(bq), cal_q, group=ds)
            except Exception:  # noqa: BLE001
                ok = False
                break
            B[int(p)] = bcal
        if not ok:
            continue
        # Vehicle identifiers are integers. Passing them through **kwargs
        # used to fail silently and disable every braking-boundary veto.
        from experiments.outputs import physical_lrp as PL
        phys = PL.compute(ctx, {**B, ego: bc_ego}, dt=DT, lane_aware=True)
        prob_hist[f] = float(phys.get("lrp_probability") or 0.0)
        gate = gate_of(prob_hist, f)
        try:
            r = ACS.solve(ctx, B, PARAMS, horizon_s=HORIZON, dt=DT, epsilon=EPS,
                          samples_per_mode=4, min_samples=1, seed=0,
                          estimator="analytic", unknown_policy="reachability",
                          lrp_gate=gate)
        except Exception as exc:  # noqa: BLE001
            if verbose:
                print("   solve fail f=%d %r" % (f, exc))
            continue

        # --- 同预测器消融：把 QTP 的最可能模态当作"已知未来轨迹"喂给 TTC/THW。
        # 目的是把增益拆成两块：本方法 vs 这两个量 = 风险表征的贡献；这两个量
        # vs 原版恒速 TTC/THW = 预测器的贡献。没有这一条，审稿人无法判断优势
        # 到底来自"更好的预测器"还是"更好的风险表征"。
        qtc = qthw = qg = qfg = None
        try:
            qtc, qthw, qg, qfg = RB.ttc_thw_from_prediction(est, B, ctx, f, dt=DT)
        except Exception:  # noqa: BLE001
            pass

        rows.append({
            # 与 s_ttc/s_thw 共用 RB.time_score，保证两条路径的打分构造一致
            "s_ttc_qtp": round(RB.time_score(qtc, qg), 6),
            "s_thw_qtp": round(RB.time_score(qthw, qfg), 6),
            "frame": int(f), "t_s": round((f - start) / fps, 3),
            "ours": round(float(r.p_hit0), 6),
            "phase": r.phase,
            "braking_gate": gate,
            "epsilon_used": float(r.diagnostics["epsilon_effective"]),
            "a_e": round(float(r.a_e), 6),
            "ttc": None if base["ttc"] is None else round(base["ttc"], 3),
            "s_ncf_decay": round(base["s_ncf_decay"], 6),
            "thw": None if base["thw"] is None else round(base["thw"], 3),
            "rss": None if base["rss"] is None else round(base["rss"], 3),
            "ncf": round(base["ncf"], 6),
            "s_ttc": round(base["s_ttc"], 6), "s_thw": round(base["s_thw"], 6),
            "s_rss": round(base["s_rss"], 6), "s_ncf": round(base["s_ncf"], 6),
            "n_part": len(pids), "ego_speed": round(float(np.hypot(
                est.velocity[0], est.velocity[1])), 3),
        })
    if verbose:
        print("  %-6s r%-3d ego %-5d frames %3d  %.0fs"
              % (ds, rid, ego, len(rows), time.time() - t0))
    return {"dataset": ds, "recording": rid, "ego": ego, "start": start,
            "fps": fps, "stride": stride,
            "behavior": case.get("behavior"), "rows": rows}


def load_pool(datasets, pool, limit, cands_dir=None, cands_tpl=None):
    cases = []
    for ds in datasets:
        if cands_tpl:
            p = os.path.join(ROOT, cands_tpl % ds)
        elif cands_dir:
            p = os.path.join(ROOT, cands_dir, "cands_%s.json" % ds)
        else:
            p = os.path.join(ROOT, "runs", "paper", "cases_%s.json" % ds)
        doc = json.load(open(p, encoding="utf-8"))
        items = doc["all" if (cands_dir or cands_tpl) else pool]
        # 按纯几何预筛分数排序，避免用到 B 段（求解器）的"故事性"打分
        items = sorted(items, key=lambda c: -float(c.get("geo_score") or 0.0))
        for c in items[:limit]:
            cases.append({"dataset": ds, "recording": int(c["recording"]),
                          "ego": int(c["ego"]), "start": int(c["start"]),
                          "frames": int(c.get("frames", 250)),
                          "behavior": c.get("behavior")})
    return cases


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["highD", "exiD", "inD", "rounD"])
    ap.add_argument("--pool", default="all", choices=("all", "picked"))
    ap.add_argument("--cands-dir", default=None,
                    help="改用 scan_candidates.py 的纯几何候选池目录"
                         "（如 runs/benchmark），避免用本方法的输出挑样本")
    ap.add_argument("--cands-tpl", default=None,
                    help="候选池路径模板，%s 为数据集名，如 "
                         "runs/benchmark/holdout_%s.json")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--cases", default=None, help="ds:rec:ego 逗号分隔，只跑这些")
    ap.add_argument("--slice", default=None, help="i:j 只跑案例列表的切片")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--checkpoint", default="runs/models/qtp.pt")
    ap.add_argument("--conformal-qtp", default="runs/models/conformal_qtp.json")
    ap.add_argument("--out", default="runs/benchmark/frames.json")
    ap.add_argument("--merge", nargs="*", default=None)
    ap.add_argument("--resume", nargs="*", default=None,
                    help="跳过这些文件里已经跑过的案例（断点续跑用）")
    ap.add_argument("--max-cases", type=int, default=None,
                    help="本次最多跑几个（配合 --resume 分批，避开 600 s 上限）")
    a = ap.parse_args()

    out_path = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    if a.merge:
        cases = []
        seen = set()
        for pat in a.merge:
            for p in sorted(glob.glob(pat if os.path.isabs(pat)
                                      else os.path.join(ROOT, pat))):
                if os.path.abspath(p) == os.path.abspath(out_path):
                    continue
                d = json.load(open(p, encoding="utf-8"))
                for c in d["cases"]:
                    k = (c["dataset"], c["recording"], c["ego"], c["start"])
                    if k in seen:
                        continue
                    seen.add(k)
                    cases.append(c)
        json.dump({"cases": cases}, open(out_path, "w", encoding="utf-8"))
        print("merged %d cases, %d frames → %s"
              % (len(cases), sum(len(c["rows"]) for c in cases), out_path))
        return 0

    cfg = C.load_config()
    from experiments.prediction.predictor_qtp import PredictorQTP
    qtp = PredictorQTP(os.path.join(ROOT, a.checkpoint), horizon_s=HORIZON,
                       dt=DT, max_hist=12)
    cal_q = CF.load(os.path.join(ROOT, a.conformal_qtp))

    cases = load_pool(a.datasets, a.pool, a.limit, a.cands_dir, a.cands_tpl)
    if a.resume:
        seen = set()
        for pat in a.resume:
            for p in glob.glob(pat if os.path.isabs(pat)
                               else os.path.join(ROOT, pat)):
                try:
                    d = json.load(open(p, encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    continue          # 半截 JSON（被 timeout 打断）直接忽略
                for c in d.get("cases", []):
                    seen.add((c["dataset"], c["recording"], c["ego"], c["start"]))
        n0 = len(cases)
        cases = [c for c in cases
                 if (c["dataset"], c["recording"], c["ego"], c["start"]) not in seen]
        print("resume: 已完成 %d，剩余 %d" % (n0 - len(cases), len(cases)))
    if a.cases:
        want = set(a.cases.split(","))
        cases = [c for c in cases
                 if "%s:%d:%d" % (c["dataset"], c["recording"], c["ego"]) in want]
    if a.slice:
        i, j = (int(x) if x else None for x in a.slice.split(":"))
        cases = cases[i:j]
    if a.max_cases:
        cases = cases[:a.max_cases]
    print("cases: %d" % len(cases))
    done = []
    for c in cases:
        try:
            done.append(run_case(c, qtp, cal_q, cfg, stride=a.stride))
        except Exception as exc:  # noqa: BLE001
            print("  case fail %s r%d ego %d: %r"
                  % (c["dataset"], c["recording"], c["ego"], exc))
        json.dump({"cases": done}, open(out_path, "w", encoding="utf-8"))
    print("→ %s  (%d cases, %d frames)"
          % (out_path, len(done), sum(len(c["rows"]) for c in done)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
