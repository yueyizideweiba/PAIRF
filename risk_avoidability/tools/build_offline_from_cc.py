#!/usr/bin/env python
"""从 Studio 拐角案例库（cc_dataset_hq / kg_cc_dataset）生成**带碰撞正例**的离线样本。

公开交通数据集（inD/rounD/highD/exiD）里几乎没有真实碰撞，实验产物因此只有安全窗
（`negatives_train.json` 0 个正例）。拐角案例库的每个 instance 有逐帧世界位姿 +
`meta.collision_frame`，可以还原成在线上下文跑一遍求解器，得到"预测 p_hit / 相态 /
动作 / 实际碰撞"四元组，用来给 r_u 做按动作类型的收敛系数。

注意：这是**参数化生成的碰撞场景**（来源写 `internal_cc_corpus`），不是 GA2AD；
离线只做校准，不注入在线 KG。

用法：
    python tools/build_offline_from_cc.py --cc output/cc_dataset_hq --out output/offline/cc_rows \
        --datasets cc_hq --max-instances 80
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "studio", "backend"))

from experiments.scene_contract import (MapData, OcclusionSpec, OnlineContext,  # noqa: E402
                                        TrackState)
from experiments.prediction.baselines import predict_baseline  # noqa: E402
from experiments.solver import action_conditioned_solver as ACS  # noqa: E402

PARAMS = {"mu": 0.8, "t_react": 0.7, "jerk_mps3": 20.0,
          "cap_brake_mps2": 7.75, "cap_lat_mps2": 7.75,
          "lateral_clearance_margin_m": 0.2}
DT = 0.2
HORIZON = 3.0


def _tracks(instance):
    fps = float(instance.get("meta", {}).get("fps") or 10.0)
    out, ego = {}, None
    for ai, a in enumerate(instance.get("actors") or []):
        tid = int(a.get("track_id") if a.get("track_id") is not None else 900000 + ai)
        if str(a.get("role")) == "ego" or str(a.get("key")) == "ego":
            ego = tid
        dims = list(a.get("dims") or [2.0, 1.6, 4.5])
        while len(dims) < 3:
            dims.append(4.5 if len(dims) < 3 else 2.0)
        tr = {}
        prev = None
        for fr in a.get("frames") or []:
            f = int(fr.get("frame"))
            pos = list(fr.get("pos") or [0.0, 0.0, 0.0])
            py = float(pos[2]) if len(pos) >= 3 else float(pos[1])
            yaw = float(fr.get("yaw") or 0.0)
            if prev is None:
                vel = (0.0, 0.0)
            else:
                vel = ((float(pos[0]) - prev[0]) * fps, (py - prev[1]) * fps)
            prev = (float(pos[0]), py)
            tr[f] = TrackState(track_id=tid, frame=f, timestamp=f / fps,
                               position=(float(pos[0]), py),
                               velocity=vel, acceleration=(float(vel[0]) * 0.0, 0.0),
                               yaw=yaw,
                               dimensions=(float(dims[0]), float(dims[1]), float(dims[2])),
                               cls=str(a.get("class") or "vehicle"))
        if tr:
            out[tid] = tr
    return out, ego, fps


def _ctx(tracks, ego, frame, fps):
    hist = tuple(range(max(0, frame - 20), frame + 1))
    return OnlineContext(dataset="cc_hq", recording_id=1, fps=fps, ego_id=int(ego),
                         frame=int(frame), history_frames=hist,
                         tracks={k: {f: v for f, v in tr.items() if f in hist}
                                 for k, tr in tracks.items()},
                         track_ids=tuple(tracks), map=MapData(),
                         occlusion=OcclusionSpec(), provenance={"test": True})


def _predict(ctx):
    return {int(tid): predict_baseline(
                _as_ego(ctx, tid), model_type="cv_baseline", horizon_s=HORIZON, dt=DT)
            for tid in ctx.track_ids if int(tid) != int(ctx.ego_id)}


def _as_ego(ctx, tid):
    return OnlineContext(dataset=ctx.dataset, recording_id=ctx.recording_id, fps=ctx.fps,
                         ego_id=int(tid), frame=ctx.frame,
                         history_frames=ctx.history_frames, tracks=ctx.tracks,
                         track_ids=ctx.track_ids, map=ctx.map, occlusion=ctx.occlusion,
                         provenance=dict(ctx.provenance))


def run_instance(instance, max_per_instance=2):
    tracks, ego, fps = _tracks(instance)
    if ego is None or ego not in tracks:
        return []
    meta = instance.get("meta") or {}
    coll = meta.get("collision_frame")
    nf = max((f for tr in tracks.values() for f in tr), default=0)
    rows = []
    frames = []
    if coll is not None:
        # 碰撞前 3/6 帧各取一个窗口（要有历史）
        frames = sorted({max(0, int(coll) - 6), max(0, int(coll) - 3)})
    for f in frames:
        ctx = _ctx(tracks, ego, f, fps)
        if int(f) not in (ctx.tracks.get(int(ego)) or {}):
            continue
        try:
            preds = _predict(ctx)
            res = ACS.solve(ctx, preds, PARAMS, horizon_s=HORIZON, dt=DT,
                            epsilon=0.05, samples_per_mode=4, min_samples=1)
        except Exception as exc:  # noqa: BLE001
            print("solve fail", meta.get("sample_id"), f, repr(exc)[:60])
            continue
        act = (res.best_uc if res.phase in ("safe", "warning")
               else (res.best_ue or res.best_emergency))
        rows.append({
            "status": "ok", "window_id": "%s::f%d" % (meta.get("sample_id"), f),
            "method": "cv", "dataset": "cc_hq", "recording_id": 1, "frame": int(f),
            "risk_label": "risk", "phase": res.phase,
            "collision": True,          # instance 的 collision_frame 存在 ⇒ 本场景确有碰撞
            "risk": {"p_hit0": round(float(res.p_hit0), 6),
                     "a_c": round(float(res.a_c), 6),
                     "a_e": round(float(res.a_e), 6),
                     "action": (None if act is None else
                                {"kind": act.action.kind,
                                 "p_hit": round(float(act.p_hit), 6)}),
                     "epsilon": round(float(res.epsilon), 6)},
            "bev": {"modes": [], "p_unknown": 0.0},
            "source_instance": meta.get("sample_id"),
            "panel_type": meta.get("panel_type")})
        if len(rows) >= max_per_instance:
            break
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc", nargs="+", default=["output/cc_dataset_hq"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-instances", type=int, default=80)
    args = ap.parse_args()
    files = []
    for root in args.cc:
        files.extend(sorted(glob.glob(os.path.join(root, "*", "instance.json"))))
    rows = []
    for p in files[:int(args.max_instances)]:
        try:
            with open(p, encoding="utf-8") as fh:
                inst = json.load(fh)
        except Exception:  # noqa: BLE001
            continue
        rows.extend(run_instance(inst))
    if not rows:
        print("没有产出任何样本")
        return 1
    outdir = os.path.join(args.out, "windows")
    os.makedirs(outdir, exist_ok=True)
    for i, r in enumerate(rows):
        with open(os.path.join(outdir, "cc_%04d.json" % i), "w", encoding="utf-8") as fh:
            json.dump(r, fh, ensure_ascii=False)
    kinds = {}
    for r in rows:
        k = ((r.get("risk") or {}).get("action") or {}).get("kind")
        kinds[str(k)] = kinds.get(str(k), 0) + 1
    print(json.dumps({"instances": len(files[:int(args.max_instances)]),
                      "rows": len(rows), "action_kinds": kinds,
                      "out": os.path.join(args.out, "windows")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
