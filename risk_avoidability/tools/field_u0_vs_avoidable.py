#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对照场：不动作场 R0(x) 与可保证场 A(x)=min_u P_hit(x,u)。

背景（为什么要有这张图）
------------------------
原来那张"空间风险场"把自车**冻结**在格点 x 上，对他车未来 3 s 的预测轨迹求
接触概率。于是场值本质上等于"他车预测走廊的扫描包络"：任何一辆车往前开，
它前方 3 s 的走廊就被涂红。看图的人会说"这不就是车往前开吗"——这个批评是对的，
而且是**这一类静止自车风险场的通病**（DRIFT/RiskNet 一类同构）。

这里换一个量：把自车放在 x，但允许它执行紧急动作集 U_e 中的任一动作，取最好那个：

    R0(x) = P_hit(u0; x)                不动作场：保持当前速度直行 3 s
    A(x)  = min_{u in U_e} P_hit(u; x)  可保证场：尽力之后仍会撞的概率

两者只差"有没有把自车自己的动作算进去"。差值就是**可规避余量**：
R0 涂红的地方大部分是可规避的，真正躲不开的只有 A(x) 高的一小块。
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Sequence

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG, levelx_adapter as LA  # noqa: E402
from experiments.prediction import conformal as CF  # noqa: E402
from experiments.solver.analytic_contact import mode_contact_probability  # noqa: E402
from experiments.solver.primitives import rollout, pose_from_xz_yaw  # noqa: E402
from tools import paper_cases as PC  # noqa: E402


def _pick_actions(items: List[Dict[str, Any]], n_brake: int = 2) -> List[Dict[str, Any]]:
    """从峰值帧的候选动作里挑一组代表性动作（保持/制动两档/左右转向/联合）。"""
    u0 = [a for a in items if a["action_id"] == "u0"]
    feas = [a for a in items if a["action_id"] != "u0" and a["feasible_ue"]]
    if not feas:
        feas = [a for a in items if a["action_id"] != "u0"]
    brakes = sorted([a for a in feas if a["kind"] == "brake"],
                    key=lambda a: float(a["a_long"]))
    steer = sorted([a for a in feas if a["kind"].startswith("steer")],
                   key=lambda a: float(a["y_lat"]))
    joint = sorted([a for a in feas if a["kind"] in ("combo", "joint")],
                   key=lambda a: (float(a["a_long"]), float(a["y_lat"])))
    out = list(u0)
    if brakes:
        out.append(brakes[-1] if n_brake == 1 else brakes[len(brakes) // 2])
        if n_brake > 1:
            out.append(brakes[-1])
    if steer:
        out.append(steer[0])
        if len(steer) > 1:
            out.append(steer[-1])
    for j in (joint[:1] + joint[-1:] if joint else []):
        if j not in out:
            out.append(j)
    # 去重（同 kind + 同 y_lat + 同 a_long）
    seen, uniq = set(), []
    for a in out:
        k = (a["kind"], round(float(a["a_long"]), 3), round(float(a["y_lat"]), 3))
        if k in seen:
            continue
        seen.add(k)
        uniq.append(a)
    return uniq


def _rel_poses(action_xy: Sequence[Sequence[float]], pose0: np.ndarray):
    """把一个动作的世界系路径换成相对起始位姿的 4x4 位姿序列（可平移复用）。"""
    x0, z0 = float(pose0[0, 3]), float(pose0[2, 3])
    yaw = math.atan2(float(pose0[0, 2]), float(pose0[2, 2]))
    out = []
    for (x, z) in action_xy:
        m = pose_from_xz_yaw(float(x) - x0, float(z) - z0, yaw)
        out.append(m)
    return out


def _shift(poses: Sequence[np.ndarray], dx: float, dz: float):
    out = []
    for p in poses:
        m = np.array(p, dtype=np.float64, copy=True)
        m[0, 3] += dx
        m[2, 3] += dz
        out.append(m)
    return out


def _mode_pack(batches: Dict[int, Any], n_steps: int):
    """(modes, dims, yaw0) 列表 —— 与 risk_field.compute 完全同口径。"""
    agents = []
    for aid, b in (batches or {}).items():
        modes = []
        for m in b.modes:
            xy = np.asarray(m.xy[:n_steps], dtype=np.float64)
            if xy.shape[0] < n_steps:
                continue
            prof = (m.meta or {}).get("cov_profile") if getattr(m, "meta", None) else None
            prof = (prof or {}).get("cov")
            modes.append((xy, float(m.prob), float(m.sigma_m), prof))
        if modes:
            agents.append((modes, tuple(b.dimensions) if hasattr(b, "dimensions") else None))
    return agents


def compute_fields(ctx, batches: Dict[int, Any], actions: List[Dict[str, Any]],
                   half_m: float = 34.0, res_m: float = 1.1,
                   dt: float = 0.2, horizon_s: float = 3.0) -> Dict[str, Any]:
    ego_id = int(ctx.ego_id)
    frame = int(ctx.frame)
    st = (ctx.tracks.get(ego_id) or {}).get(frame)
    cx, cz = float(st.position[0]), float(st.position[1])
    yaw = float(st.yaw)
    dims_ego = tuple(st.dimensions)
    n_steps = int(max(1, round(horizon_s / dt)))

    n = int(2 * half_m / res_m) + 1
    xs = cx + np.linspace(-half_m, half_m, n)
    zs = cz + np.linspace(-half_m, half_m, n)

    packs = []
    for aid, b in (batches or {}).items():
        o = (ctx.tracks.get(int(aid)) or {}).get(frame)
        if o is None:
            continue
        modes = []
        for m in b.modes:
            xy = np.asarray(m.xy[:n_steps], dtype=np.float64)
            if xy.shape[0] < n_steps:
                continue
            prof = (m.meta or {}).get("cov_profile") if getattr(m, "meta", None) else None
            prof = (prof or {}).get("cov")
            modes.append((xy, float(m.prob), float(m.sigma_m), prof))
        if modes:
            packs.append((modes, tuple(o.dimensions), float(o.yaw)))

    pose0 = pose_from_xz_yaw(cx, cz, yaw)
    rels = [(_rel_poses(a["xy"], pose0), a) for a in actions]
    # 静止自车：15 步都停在原地（= 原 figure 的场口径，走廊型）
    static_rel = [pose_from_xz_yaw(0.0, 0.0, yaw) for _ in range(n_steps)]

    def _p_at(poses):
        surv = 1.0
        for modes, dims_o, yaw_o in packs:
            known = 0.0
            for xy, pk, sg, prof in modes:
                r = mode_contact_probability(
                    poses, dims_ego, xy, dims_o, dt, sigma_m=sg,
                    cov_profile=prof, other_yaw0=yaw_o)
                known += pk * float(r["p"])
            surv *= (1.0 - min(1.0, known))
        return 1.0 - surv

    RS = np.zeros((n, n))
    R0 = np.zeros((n, n))
    AH = np.zeros((n, n))
    t0 = time.time()
    ids = [a["action_id"] for a in actions]
    i_u0 = ids.index("u0") if "u0" in ids else 0
    for i, xx in enumerate(xs):
        for j, zz in enumerate(zs):
            RS[j, i] = _p_at(_shift(static_rel, float(xx), float(zz)))
            best = 1.0
            for k, (rel, _a) in enumerate(rels):
                # rel 里存的是相对起始点的偏移，放到格点 (xx,zz) 上就再加绝对坐标
                p = _p_at(_shift(rel, float(xx), float(zz)))
                if k == i_u0:
                    R0[j, i] = p
                if p < best:
                    best = p
            AH[j, i] = best
        if i % 5 == 0:
            print("    col %d/%d  %.1fs" % (i, n, time.time() - t0), flush=True)
    return {"xs": xs.tolist(), "zs": zs.tolist(),
            "R_static": np.round(RS, 5).tolist(),
            "R0": np.round(R0, 5).tolist(), "A": np.round(AH, 5).tolist(),
            "extent": [float(xs[0]), float(xs[-1]), float(zs[0]), float(zs[-1])],
            "action_ids": ids, "ms": round((time.time() - t0) * 1e3, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="rounD")
    ap.add_argument("--case", type=int, default=0)
    ap.add_argument("--checkpoint", default=os.path.join(ROOT, "runs/models/qtp.pt"))
    ap.add_argument("--half", type=float, default=34.0)
    ap.add_argument("--res", type=float, default=1.6)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    cfg = C.load_config()
    dd = REG.resolve_data_dir(a.dataset, cfg)
    src = json.load(open(os.path.join(ROOT, "runs/paper/%s.json" % a.dataset)))
    case = src["cases"][a.case]
    rec = LA.read_recording(a.dataset, dd, int(case["recording"]))
    fps = float(rec.get("fps") or 25.0)
    fut = int(round(PC.HORIZON * fps))
    ego, kf = int(case["ego"]), int(case["peak_frame"])

    predict = PC.make_predictor(a.checkpoint, history=12)
    cal = CF.load(os.path.join(ROOT, "runs/models/conformal_qtp.json"))

    win = LA.build_window(a.dataset, int(case["recording"]), kf, ego,
                          history_frames=12, future_frames=fut, data_dir=dd,
                          config=cfg, require_future=False)
    ctx = win.online_context()
    batches = {}
    row = next(s for s in case["series"] if int(s["frame"]) == kf)
    for p in row["participants"]:
        b = predict(dataclasses.replace(ctx, ego_id=int(p)))
        if cal is not None:
            b, _ = CF.apply_to_batch(b, cal, group=a.dataset)
        batches[int(p)] = b
    acts = _pick_actions(case["actions"][-1]["items"])
    print("dataset=%s case=%d ego=%d frame=%d  actions=%s"
          % (a.dataset, a.case, ego, kf, [x["action_id"] for x in acts]), flush=True)
    out = compute_fields(ctx, batches, acts, half_m=a.half, res_m=a.res)
    out.update({"dataset": a.dataset, "case": a.case, "ego": ego, "frame": kf,
                "recording": int(case["recording"]), "yaw": float(
                    (ctx.tracks.get(ego) or {})[kf].yaw)})
    dst = a.out or os.path.join(ROOT, "runs/paper/field_%s_c%d.json" % (a.dataset, a.case))
    json.dump(out, open(dst, "w"))
    print("saved", dst, out["ms"], "ms")
    RS, R0, AH = (np.asarray(out[k]) for k in ("R_static", "R0", "A"))
    print("max: static %.3f  R0 %.3f  A %.3f" % (RS.max(), R0.max(), AH.max()))
    for t in (0.2, 0.5, 0.8):
        print("  >%.1f :  static %.1f%%  R0 %.1f%%  A %.1f%%"
              % (t, 100 * (RS > t).mean(), 100 * (R0 > t).mean(),
                 100 * (AH > t).mean()))
    hi = RS > 0.5
    if hi.any():
        print("  static>0.5 的格点里：R0>0.5 占 %.0f%%，A>0.5 占 %.0f%%"
              % (100 * (R0[hi] > 0.5).mean(), 100 * (AH[hi] > 0.5).mean()))


if __name__ == "__main__":
    main()
