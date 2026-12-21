#!/usr/bin/env python
"""LevelX 2D 轨迹级参数化编辑 CLI（01 的"参数化编辑"）。

示例（删掉 3 号车、把 2 号车从 t=0 起加速 1.5 倍、把 4 号车横移 1.2 m）：
    python risk_avoidability/tools/edit_scenario.py --dataset inD --recording 0 \
        --frame 40 --delete 3 --speed 2:1.5 --lateral 4:1.2 --run

也可以用 JSON spec：
    python ... --spec edit.json --run --out edited_summary.json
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
from experiments import scene_edit as SE  # noqa: E402
from experiments.prediction.baselines import predict_baseline  # noqa: E402
from experiments.solver import action_conditioned_solver as ACS  # noqa: E402

PARAMS = {"mu": 0.8, "t_react": 0.7, "jerk_mps3": 20.0,
          "cap_brake_mps2": 7.75, "cap_lat_mps2": 7.75,
          "lateral_clearance_margin_m": 0.2}


def _ids(ctx, radius=60.0, max_n=5):
    ego = (ctx.tracks.get(int(ctx.ego_id)) or {}).get(int(ctx.frame))
    if ego is None:
        return []
    cands = []
    for tid, tr in ctx.tracks.items():
        if int(tid) == int(ctx.ego_id):
            continue
        st = tr.get(int(ctx.frame))
        if st is None:
            continue
        d = math.hypot(st.position[0] - ego.position[0],
                       st.position[1] - ego.position[1])
        if d <= radius:
            cands.append((d, int(tid)))
    return [t for _, t in sorted(cands)[:max_n]]


def evaluate(ctx):
    ids = _ids(ctx)
    if not ids:
        return {"status": "no_participant"}
    batches = {}
    for pid in ids:
        c2 = ctx.__class__(**{**ctx.__dict__, "ego_id": int(pid)})
        batches[int(pid)] = predict_baseline(c2, model_type="cv_baseline",
                                             horizon_s=3.0, dt=0.2)
    res = ACS.solve(ctx, batches, PARAMS, horizon_s=3.0, dt=0.2,
                    epsilon=0.05, samples_per_mode=4, min_samples=1)
    return {"status": "ok", "phase": res.phase, "p_hit0": round(float(res.p_hit0), 6),
            "a_c": round(float(res.a_c), 6), "a_e": round(float(res.a_e), 6),
            "participants": ids}


def _parse_speed(items):
    out = []
    for x in items or []:
        p = x.split(":")
        e = {"id": int(p[0]), "factor": float(p[1])}
        if len(p) > 2:
            e["start_frame"] = int(p[2])
        out.append(e)
    return out


def _parse_lateral(items):
    out = []
    for x in items or []:
        p = x.split(":")
        e = {"id": int(p[0]), "offset_m": float(p[1])}
        if len(p) > 2:
            e["start_frame"] = int(p[2])
        out.append(e)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="inD")
    ap.add_argument("--recording", type=int, default=0)
    ap.add_argument("--frame", type=int, default=40)
    ap.add_argument("--ego", default="auto")
    ap.add_argument("--delete", action="append", default=[])
    ap.add_argument("--speed", action="append", default=[])
    ap.add_argument("--lateral", action="append", default=[])
    ap.add_argument("--spec", default=None)
    ap.add_argument("--run", action="store_true", help="编辑前后各跑一次求解器对比")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = C.load_config()
    data_dir = REG.resolve_data_dir(args.dataset, cfg)
    ego = args.ego
    if str(ego).lower() in ("auto", "none"):
        rec = LA.read_recording(args.dataset, data_dir, int(args.recording))
        best, best_n = None, -1
        for tid, tr in rec["tracks"].items():
            if int(args.frame) not in tr:
                continue
            n = sum(1 for f in tr if f >= int(args.frame))
            if n > best_n:
                best, best_n = int(tid), n
        if best is None:
            print("当前帧没有可用 ego")
            return 1
        ego = best
    win = LA.build_window(args.dataset, args.recording, args.frame, int(ego),
                          history_frames=20, future_frames=75, data_dir=data_dir,
                          config=cfg, require_future=False)
    spec = {}
    if args.spec:
        with open(args.spec, encoding="utf-8") as fh:
            spec = json.load(fh)
    spec = dict(spec or {})
    spec["delete"] = list(spec.get("delete") or []) + [int(x) for x in args.delete]
    spec["speed"] = list(spec.get("speed") or []) + _parse_speed(args.speed)
    spec["lateral"] = list(spec.get("lateral") or []) + _parse_lateral(args.lateral)
    before = win.online_context()
    after = SE.apply_to_context(before, spec)
    out = {"spec": spec, "summary": SE.summarize(before, after)}
    if args.run:
        out["before"] = evaluate(before)
        out["after"] = evaluate(after)
    text = json.dumps(out, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
