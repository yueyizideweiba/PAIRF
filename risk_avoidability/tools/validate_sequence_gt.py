#!/usr/bin/env python
"""用未来真值检验序列风险是否"有意义"（risk vs GT conflict）。

对每一帧：取未来 3 s 的真值轨迹，算 ego 与参与者的最小车头净距、最小 TTC；
若 min TTC < ttc_thr 或 min gap < gap_thr 记为该帧"真值冲突"。
再把 `run_sequence_figure` 产出的逐帧 p_hit0 与真值标签对齐，报：
命中率/误报率/AUC，以及高风险帧与低风险帧的 GT 最小间距中位数对比。

用法：
  python risk_avoidability/tools/validate_sequence_gt.py --dataset inD --recording 0 \
      --start 40 --frames 50 --series risk_avoidability/runs/figs/inD/inD_series.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
if os.path.join(ROOT, "studio", "backend") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "studio", "backend"))

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG  # noqa: E402
from experiments import levelx_adapter as LA  # noqa: E402


def _gap(a, b):
    from experiments.solver.primitives import obb_gap
    return float(obb_gap(a.position, float(a.yaw), a.dimensions,
                         b.position, float(b.yaw), b.dimensions))


def _speed(st):
    return math.hypot(float(st.velocity[0]), float(st.velocity[1]))


def gt_conflict(win, ego_id, horizon_s=3.0, ttc_thr=2.0, gap_thr=1.5):
    fps = float(win.fps or 25.0)
    fut_n = int(round(horizon_s * fps))
    frames = [f for f in win.future_frames if f <= win.end_frame + fut_n][:fut_n]
    ego_tr = win.future_ground_truth.get(int(ego_id)) or {}
    best = {"min_gap": None, "min_ttc": None}
    for f in frames:
        e = ego_tr.get(f)
        if e is None:
            continue
        for tid, tr in win.future_ground_truth.items():
            if int(tid) == int(ego_id):
                continue
            o = tr.get(f)
            if o is None:
                continue
            g = _gap(e, o)
            if best["min_gap"] is None or g < best["min_gap"]:
                best["min_gap"] = g
            v_e = _speed(e)
            # 只统计"前方同向"目标：横向/对向的接近不算跟车冲突
            fx, fz = math.sin(float(e.yaw)), math.cos(float(e.yaw))
            dx = float(o.position[0]) - float(e.position[0])
            dz = float(o.position[1]) - float(e.position[1])
            ahead = dx * fx + dz * fz
            v_o = float(o.velocity[0]) * fx + float(o.velocity[1]) * fz
            if ahead <= 0 or v_o < -1.0:
                continue
            rel = v_e - v_o
            ttc = (g / rel) if (rel > 0.1 and g > 0) else None
            if ttc is not None and (best["min_ttc"] is None or ttc < best["min_ttc"]):
                best["min_ttc"] = ttc
    conflict = ((best["min_ttc"] is not None and best["min_ttc"] < ttc_thr)
                or (best["min_gap"] is not None and best["min_gap"] < gap_thr))
    return best["min_gap"], best["min_ttc"], bool(conflict)


def _auc(labels, scores):
    pairs = sorted(zip(scores, labels))
    n_pos = sum(1 for y in labels if y)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            if pairs[k][1]:
                rank_sum += avg_rank
        i = j + 1
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--recording", type=int, default=0)
    ap.add_argument("--start", type=int, default=40)
    ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--ego", default=None, type=int)
    ap.add_argument("--series", required=True)
    ap.add_argument("--risk-thr", type=float, default=0.05)
    ap.add_argument("--ttc-thr", type=float, default=2.0)
    ap.add_argument("--gap-thr", type=float, default=1.5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = C.load_config()
    data_dir = REG.resolve_data_dir(args.dataset, cfg)
    with open(args.series, encoding="utf-8") as fh:
        ser = json.load(fh)
    ego = int(args.ego if args.ego is not None else ser["ego"])
    by_frame = {int(r["frame"]): r for r in ser["series"]}
    rows = []
    for f in range(int(args.start), int(args.start) + int(args.frames), int(args.stride)):
        try:
            win = LA.build_window(args.dataset, int(args.recording), f, ego,
                                  history_frames=20, future_frames=300,
                                  data_dir=data_dir, config=cfg, require_future=True)
        except Exception:  # noqa: BLE001
            continue
        gap, ttc, conflict = gt_conflict(win, ego, 3.0, args.ttc_thr, args.gap_thr)
        r = by_frame.get(int(f))
        if r is None:
            continue
        rows.append({"frame": int(f), "p_hit0": float(r["p_hit0"]),
                     "phase": r["phase"], "gt_min_gap": (None if gap is None else round(gap, 3)),
                     "gt_min_ttc": (None if ttc is None else round(ttc, 3)),
                     "gt_conflict": bool(conflict)})
    labels = [1 if r["gt_conflict"] else 0 for r in rows]
    scores = [r["p_hit0"] for r in rows]
    thr = args.risk_thr
    tp = sum(1 for r in rows if r["p_hit0"] >= thr and r["gt_conflict"])
    fp = sum(1 for r in rows if r["p_hit0"] >= thr and not r["gt_conflict"])
    fn = sum(1 for r in rows if r["p_hit0"] < thr and r["gt_conflict"])
    hi = [r["gt_min_gap"] for r in rows if r["p_hit0"] >= thr and r["gt_min_gap"] is not None]
    lo = [r["gt_min_gap"] for r in rows if r["p_hit0"] < thr and r["gt_min_gap"] is not None]
    out = {"dataset": args.dataset, "recording": int(args.recording), "ego": ego,
           "n_frames": len(rows), "n_conflict": sum(labels),
           "thresholds": {"risk": thr, "ttc_s": args.ttc_thr, "gap_m": args.gap_thr},
           "precision": (None if tp + fp == 0 else round(tp / (tp + fp), 3)),
           "recall": (None if tp + fn == 0 else round(tp / (tp + fn), 3)),
           "auc": _auc(labels, scores),
           "median_gt_gap_high_risk": (None if not hi else round(float(sorted(hi)[len(hi) // 2]), 3)),
           "median_gt_gap_low_risk": (None if not lo else round(float(sorted(lo)[len(lo) // 2]), 3)),
           "rows": rows}
    text = json.dumps(out, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"},
                     ensure_ascii=False, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
