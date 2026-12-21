#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""为三行案例图计算**可保证场** A(x) = min_{u∈U_e∪{u0}} P_hit(x, u)。

为什么要有这个工具
------------------
原来案例图顶行铺的是 `risk_field.compute` 的 R_static(x)：把自车**冻结**在格点 x
上，对他车未来 3 s 的预测走廊求接触概率。于是场值本质上是"他车预测走廊的扫描
包络"——任何一辆车往前开，它前方 3 s 就被涂红，看图的人只能得出"车往前开"这个
结论。这正是 DRIFT / RiskNet 一类静止自车风险场的通病，也是这篇工作要超越的基线。

这里换成"允许自车选机动"的量：把自车放在 x，允许它执行代表性动作集中的任一个
（含"保持"u0），取最好那个的接触概率。两个场的差 R0 − A 就是**可规避余量**：
R0 涂红的地方大部分躲得开，真正躲不开的只有 A 高的那一小块。

与 `field_u0_vs_avoidable.py` 的关系：那个工具算正方形区域、用于单张对照图；
这里算**与出图取景框一致的矩形区域**（plot_scenario_figs.VIEW），这样热力图铺满
画面且不浪费算力在画面外的格点上。接触概率调用的是同一个 `mode_contact_probability`。
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG, levelx_adapter as LA  # noqa: E402
from experiments.prediction import conformal as CF  # noqa: E402
from experiments.solver.analytic_contact import mode_contact_probability  # noqa: E402
from experiments.solver.primitives import pose_from_xz_yaw  # noqa: E402
from tools import paper_cases as PC  # noqa: E402
from tools.field_u0_vs_avoidable import _pick_actions, _rel_poses, _shift  # noqa: E402
from tools.plot_scenario_figs import VIEW  # noqa: E402


def compute_rect(ctx, batches: Dict[int, Any], actions: List[Dict[str, Any]],
                 x0: float, x1: float, z0: float, z1: float, res_m: float,
                 dt: float = 0.2, horizon_s: float = 3.0,
                 workers: int = 1) -> Dict[str, Any]:
    """在矩形 [x0,x1]×[z0,z1] 上算 R0（不动作）与 A（可保证）两张场。

    `workers>1` 时按**列**切分并行（沙箱 2 核，实测约 1.8×）。默认 1，保持
    案例图管线的原有行为不变。
    """
    ego_id, frame = int(ctx.ego_id), int(ctx.frame)
    st = (ctx.tracks.get(ego_id) or {}).get(frame)
    cx, cz, yaw = float(st.position[0]), float(st.position[1]), float(st.yaw)
    dims_ego = tuple(st.dimensions)
    n_steps = int(max(1, round(horizon_s / dt)))

    # 让 ego 精确落在网格节点上。R0 在冲突现场的梯度极陡（实测 2.8 m 内从 0.05
    # 跳到 1.0），网格若与 ego 错开半格，图上 ego 就会坐在"看似安全"的格子里，
    # 与曲线上的 p_hit0 对不上。
    xs = np.concatenate([np.arange(cx, x0 - 1e-9, -res_m)[::-1],
                         np.arange(cx + res_m, x1 + 1e-9, res_m)])
    zs = np.concatenate([np.arange(cz, z0 - 1e-9, -res_m)[::-1],
                         np.arange(cz + res_m, z1 + 1e-9, res_m)])
    nx, nz = len(xs), len(zs)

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
    ids = [a["action_id"] for a in actions]
    i_u0 = ids.index("u0") if "u0" in ids else 0

    def _p_at(poses):
        surv = 1.0
        for modes, dims_o, yaw_o in packs:
            known = 0.0
            for xy, pk, sg, prof in modes:
                r = mode_contact_probability(poses, dims_ego, xy, dims_o, dt,
                                             sigma_m=sg, cov_profile=prof,
                                             other_yaw0=yaw_o)
                known += pk * float(r["p"])
            surv *= (1.0 - min(1.0, known))
        return 1.0 - surv

    def _column(i):
        """第 i 列的 (R0, A) —— 并行的最小单位。"""
        xx = float(xs[i])
        r0c, ac = np.zeros(nz), np.zeros(nz)
        for j, zz in enumerate(zs):
            best = 1.0
            for k, (rel, _a) in enumerate(rels):
                # `_rel_poses` 已把路径转成相对 pose0 的偏移，这里直接加**绝对**
                # 格点坐标即可；再减一次 cx/cz 会把整张场平移一个 ego 坐标。
                p = _p_at(_shift(rel, xx, float(zz)))
                if k == i_u0:
                    r0c[j] = p
                best = min(best, p)
            ac[j] = best
        return r0c, ac

    R0 = np.zeros((nz, nx))
    AH = np.zeros((nz, nx))
    t0 = time.time()
    if int(workers) > 1:
        from concurrent.futures import ThreadPoolExecutor
        # 接触概率主体在 numpy 里跑，GIL 大多时候是放开的；用线程池即可，
        # 省掉把 ctx/batches 跨进程 pickle 的麻烦。
        with ThreadPoolExecutor(max_workers=int(workers)) as ex:
            for i, (r0c, ac) in enumerate(ex.map(_column, range(nx))):
                R0[:, i], AH[:, i] = r0c, ac
                if i % 16 == 0:
                    print("    列 %d/%d  %.0fs" % (i, nx, time.time() - t0),
                          flush=True)
    else:
        for i in range(nx):
            R0[:, i], AH[:, i] = _column(i)
            if i % 8 == 0:
                print("    列 %d/%d  %.0fs" % (i, nx, time.time() - t0), flush=True)
    return {"extent": [float(xs[0]), float(xs[-1]), float(zs[0]), float(zs[-1])],
            "res_m": float(res_m),
            "ego_ij": [int(np.argmin(np.abs(zs - cz))), int(np.argmin(np.abs(xs - cx)))],
            "R0": np.round(R0, 5).tolist(), "A": np.round(AH, 5).tolist(),
            "action_ids": ids, "n_actions": len(rels),
            "ms": round((time.time() - t0) * 1e3, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--case", type=int, required=True, help="<ds>_gt.json 里的下标")
    ap.add_argument("--src", default=None)
    ap.add_argument("--checkpoint", default=os.path.join(ROOT, "runs/models/qtp.pt"))
    ap.add_argument("--conformal", default=os.path.join(ROOT, "runs/models/conformal_qtp.json"))
    ap.add_argument("--res", type=float, default=2.4)
    ap.add_argument("--margin", type=float, default=4.0, help="取景框外扩，避免边缘硬边")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    ds = a.dataset
    src = a.src or os.path.join(ROOT, "runs/paper/%s_gt.json" % ds)
    case = json.load(open(src, encoding="utf-8"))["cases"][a.case]
    cfg = C.load_config()
    dd = REG.resolve_data_dir(ds, cfg)
    rec = LA.read_recording(ds, dd, int(case["recording"]))
    fps = float(rec.get("fps") or 25.0)
    fut = int(round(PC.HORIZON * fps))
    ego, kf = int(case["ego"]), int(case["peak_frame"])

    predict = PC.make_predictor(a.checkpoint, history=12)
    cal = CF.load(a.conformal) if a.conformal else None
    win = LA.build_window(ds, int(case["recording"]), kf, ego, history_frames=12,
                          future_frames=fut, data_dir=dd, config=cfg,
                          require_future=False)
    ctx = win.online_context()
    row = next(s for s in case["series"] if int(s["frame"]) == kf)
    batches = {}
    for p in row["participants"]:
        b = predict(dataclasses.replace(ctx, ego_id=int(p)))
        if cal is not None:
            b, _ = CF.apply_to_batch(b, cal, group=ds)
        batches[int(p)] = b

    acts = _pick_actions(case["actions"][0]["items"])
    ego_agent = next(x for x in case["agents"] if x["is_ego"])
    v = VIEW.get(ds, dict(w=120.0, h=80.0))
    cx, cz = float(ego_agent["x"]), float(ego_agent["z"])
    hw, hh = v["w"] / 2 + a.margin, v["h"] / 2 + a.margin
    print("%s 案例%d ego=%d frame=%d 动作=%s 网格 %.0f×%.0f m @%.1f m"
          % (ds, a.case, ego, kf, [x["action_id"] for x in acts], 2 * hw, 2 * hh, a.res),
          flush=True)
    out = compute_rect(ctx, batches, acts, cx - hw, cx + hw, cz - hh, cz + hh, a.res)
    out.update({"dataset": ds, "case": a.case, "ego": ego, "frame": kf,
                "recording": int(case["recording"]),
                "epsilon_eff": row["epsilon_eff"], "p_hit0": row["p_hit0"],
                "phase": row["phase"]})
    dst = a.out or os.path.join(ROOT, "runs/paper/plate_field_%s_%d.json" % (ds, a.case))
    json.dump(out, open(dst, "w"))
    R0, AH = np.asarray(out["R0"]), np.asarray(out["A"])
    # 自检：ego 所在格点上的 R0 必须复现 u0 的 **known_hit**（场只对已知参与者的
    # 预测模态积分；未知风险 r_u 是个标量，没有空间分布，不进场）。对不上说明网格
    # 与 rollout 的坐标系错位——曾因在 _shift 里重复减 cx/cz 把整张场平移一个 ego 坐标。
    jz, ix = out["ego_ij"]
    probe = float(R0[jz, ix])
    u0 = next((x for x in acts if x["action_id"] == "u0"), None)
    ref = float(u0["known_hit"]) if u0 else float(row["p_hit0"])
    flag = "" if abs(probe - ref) < 0.05 else "  !! 坐标系错位"
    print("  自检：ego 格点 R0=%.3f vs u0 known_hit=%.3f%s（p_hit0=%.3f 另含未知风险 %.3f）"
          % (probe, ref, flag, row["p_hit0"],
             float(u0["unknown_risk"]) if u0 else float("nan")))
    print("写出 %s（%.0f s）  R0 max %.3f → A max %.3f；R0>0.5 的格点中 A>0.5 仅占 %.0f%%"
          % (dst, out["ms"] / 1000, R0.max(), AH.max(),
             100 * (AH[R0 > 0.5] > 0.5).mean() if (R0 > 0.5).any() else 0.0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
