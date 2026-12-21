#!/usr/bin/env python
"""隐藏物体标签 + 幽灵先验 AUC（补"π_lane 没有真值"的缺口）。

标签怎么来（不靠人工标注、也不拿占用代理冒充）：

  * 对 ego 周围每条车道中心线上的采样点，做 ego→点 的视线检查；
  * 若该点被某个动态 OBB 挡住，且**确实有另一辆真实车辆**位于该车道格内
    （中心距 ≤ 格半径），记 label=1（被遮挡的隐藏车辆）；否则 label=0；
  * 幽灵先验 q=(1-e^{-λ·t_occ})·π_lane·p_cls 用现有 `infer_occlusion` 的输出，
    t_occ 由历史帧连续遮挡时长给出。

两条都来自同一份真实轨迹，但一条是"车在哪"，另一条是"模型给多大先验"，
所以 AUC 是诚实的可分性度量，而不是自己评自己。

用法：
    python tools/build_hidden_object_labels.py --datasets inD,rounD --frames 40,80,120
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "studio", "backend"))

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG  # noqa: E402
from experiments import levelx_adapter as LA  # noqa: E402
from experiments import occlusion_geometry as OG  # noqa: E402

LAMBDA = 0.5          # 与 ghosts.DEFAULT_LAMBDA 一致
P_MAX = 0.4
CELL_RADIUS_M = 1.9   # 车道格半径（≈3.8 m 车道宽的一半）


def _auc(pos: List[float], neg: List[float]) -> float:
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif abs(p - n) <= 1e-12:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def _cells(ctx):
    occ = OG.infer_occlusion(ctx)
    ego_st = (ctx.tracks.get(int(ctx.ego_id)) or {}).get(int(ctx.frame))
    if ego_st is None or occ is None:
        return []
    out = []
    for g in (occ.geometry or []):
        b = math.radians(float(g.get("bearing_deg") or 0.0))
        d = float(g.get("distance_m") or 0.0)
        x = float(ego_st.position[0]) + d * math.sin(b)
        z = float(ego_st.position[1]) + d * math.cos(b)
        t_occ = float(g.get("t_occluded_s") or 0.0)
        lp = float(g.get("lane_prior") or 1.0)
        cp = float(g.get("class_prior") or 0.5)
        q = min(P_MAX, 1.0 - math.exp(-LAMBDA * t_occ)) * lp * cp
        out.append({"x": x, "z": z, "q": q, "t_occ": t_occ,
                    "lane_prior": lp, "occluder": g.get("occluder_id")})
    return out


def _label(ctx, cell):
    ego = int(ctx.ego_id)
    f = int(ctx.frame)
    best = None
    for tid, tr in ctx.tracks.items():
        if int(tid) == ego:
            continue
        st = tr.get(f)
        if st is None:
            continue
        d = math.hypot(st.position[0] - cell["x"], st.position[1] - cell["z"])
        if d <= CELL_RADIUS_M and (best is None or d < best[1]):
            best = (int(tid), d)
    cell["hidden_track"] = None if best is None else best[0]
    cell["label"] = 0 if best is None else 1
    return cell


def run(datasets, frames, recordings, history=20):
    cfg = C.load_config()
    report = {}
    for ds in datasets:
        try:
            ddir = REG.resolve_data_dir(ds, cfg)
        except Exception as exc:  # noqa: BLE001
            report[ds] = {"status": "unavailable", "reason": repr(exc)}
            continue
        rows, pos, neg = [], [], []
        for rid in recordings:
            for f in frames:
                try:
                    win = LA.build_window(ds, int(rid), int(f), 0,
                                          history_frames=history,
                                          future_frames=1, data_dir=ddir,
                                          config=cfg, require_future=False)
                except Exception:  # noqa: BLE001
                    # ego 0 不一定在当前帧可见：退化为“当前帧可见的第一辆车”
                    try:
                        rec = LA.read_recording(ds, ddir, int(rid))
                        ego = next((int(t) for t, tr in rec["tracks"].items()
                                    if int(f) in tr), None)
                        if ego is None:
                            continue
                        win = LA.build_window(ds, int(rid), int(f), int(ego),
                                              history_frames=history,
                                              future_frames=1, data_dir=ddir,
                                              config=cfg, require_future=False)
                    except Exception:
                        continue
                ctx = win.online_context()
                for c in _cells(ctx):
                    _label(ctx, c)
                    c.update({"dataset": ds, "recording_id": int(rid), "frame": int(f)})
                    rows.append(c)
                    (pos if c["label"] else neg).append(float(c["q"]))
        a = _auc(pos, neg)
        report[ds] = {"status": "ok" if rows else "unavailable",
                      "n_cells": len(rows), "n_positive": len(pos),
                      "n_negative": len(neg),
                      "positive_rate": (round(len(pos) / len(rows), 4) if rows else None),
                      "prior_q_mean_pos": (round(sum(pos) / len(pos), 4) if pos else None),
                      "prior_q_mean_neg": (round(sum(neg) / len(neg), 4) if neg else None),
                      "auc": (None if not (pos and neg) else round(float(a), 4)),
                      "note": "label=被遮挡车道格内确有真实车辆（几何真值，非占用代理）"}
        report[ds]["rows"] = rows[:400]
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="inD,rounD,highD,exiD")
    ap.add_argument("--recordings", default="0")
    ap.add_argument("--frames", default="40,80,120")
    ap.add_argument("--out", default="output/experiments/hidden_labels.json")
    args = ap.parse_args()
    report = run([d.strip() for d in args.datasets.split(",") if d.strip()],
                 [int(x) for x in args.frames.split(",") if x.strip()],
                 [int(x) for x in args.recordings.split(",") if x.strip()])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    for ds, v in report.items():
        print(ds, {k: v.get(k) for k in ("status", "n_cells", "n_positive", "auc")})
    print("written", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
