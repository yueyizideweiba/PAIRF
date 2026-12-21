#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""消融对比用的**判决层场**：同一场景、同一帧，逐个关掉组件后重算四级相态分区。

为什么是这个量、而不是 R0
--------------------------
第一版铺的是 `R0(x)`——自车放在格点 x 并**保持当前动作**时的接触概率。那只是
风险表征，不含本方法的核心（在动作集上取 min、再按 1−ε 判据分四级）。实测后果
很直接：共形校准那一臂与完整方法的 `R0` 场几乎重合（|Δ|>0.1 的格点占 0.2%），
图上看不出任何差别，读者合理地得出"提升不明显"的结论。

这一版同时算四个标量场：

    p0(x)      = P_hit(x, u0)                 不动作
    Ac(x)      = min_{u∈U_c} P_hit(x, u)      舒适动作集
    Ae(x)      = min_{u∈U_e} P_hit(x, u)      紧急动作集
    A(x)       = min(p0, Ac, Ae)              可保证场（允许任选机动，也允许不动）

以及由它们按 `action_conditioned_solver.decide_phase` 的同一套互斥优先级给出的
**相态场** φ(x) ∈ {safe, warning, danger, occurrence}：

    p0 ≤ ε                  → safe
    否则 Ac ≤ ε             → warning   （存在舒适动作可证安全）
    否则 Ae ≤ ε             → danger    （只有紧急动作可证安全）
    否则                    → occurrence（找不到可证安全的动作）

ε 固定取完整方法在该帧的 `epsilon_eff`：ε 由时序知识图谱给出，不属于被消融的
组件，四个臂必须用同一个阈值，否则比较的是两件事。

动作集同理固定：动作集只取决于自车运动学与 PARAMS，不取决于预测模型，
所以四个臂复用完整方法算出的同一组 rollout 路径，唯一的变量是风险模型。

四个臂
------
    full     QTP 多模态 + 共形校准 + 可达集 r_u
    wo_qtp   改匀速外推（单模态；注意匀速基线 p_u 恒为 0，连未知风险也一并没有）
    wo_conf  QTP 但不做共形校准
    wo_ru    r_u = p_u（把"预测未命中"全部当成"会撞"）

选帧
----
**不要用峰值帧**。峰值帧 p_hit0 已饱和到 1.0，四个臂全判 occurrence，图上什么
差别都看不出来。要选相态真正分歧的起始帧（`tools/ablation_series.py` 可以扫出
哪些帧分歧）。实测 rounD 案例1 取 frame 22183（t=1.9 s，危/预/预/发）、
inD 案例1 取 frame 20273（t=3.2 s，预/危/预/发）。

用法
----
    source tools/_env.sh && export RISK_REPO_ROOT=$P
    python tools/ablation_fields.py --dataset rounD --case 1 --frame 22183 --arm full
产物：runs/paper/abl_field_<ds>_<case>_<arm>.json（含 agents，画图不必再回 case）
"""
from __future__ import annotations

import argparse
import copy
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
from experiments.prediction.baselines import predict_baseline  # noqa: E402
from experiments.solver import action_conditioned_solver as ACS  # noqa: E402
from experiments.solver.analytic_contact import (  # noqa: E402
    mode_contact_probability, unknown_contact_probability)
from tools import paper_cases as PC  # noqa: E402
from tools.field_u0_vs_avoidable import _shift  # noqa: E402
from tools.plot_scenario_figs import VIEW  # noqa: E402

HORIZON, DT = 3.0, 0.2
A_MAX_UNKNOWN = 4.0
PHASES = ("safe", "warning", "danger", "occurrence")

ARMS: Dict[str, Dict[str, Any]] = {
    "full":    dict(pred="qtp", conf=True,  unk="reachability"),
    "wo_qtp":  dict(pred="cv",  conf=False, unk="reachability"),
    "wo_conf": dict(pred="qtp", conf=False, unk="reachability"),
    "wo_ru":   dict(pred="qtp", conf=True,  unk="upper_bound"),
}


def make_batches(ctx, pids, arm, predict_qtp, cal, ds):
    """按臂构造预测批次。

    `CF.apply_to_batch` 原地改 sigma/cov/meta，必须先 deepcopy，否则 `wo_conf`
    会悄悄退化成"有共形"（`ablation_full.py` 踩过这个坑）。
    """
    v = ARMS[arm]
    out = {}
    for pid in pids:
        c2 = dataclasses.replace(ctx, ego_id=int(pid))
        if v["pred"] == "qtp":
            b = predict_qtp(c2)
            if v["conf"] and cal is not None:
                b, _ = CF.apply_to_batch(copy.deepcopy(b), cal, group=ds)
        else:
            b = predict_baseline(c2, model_type="cv_baseline",
                                 horizon_s=HORIZON, dt=DT)
        out[int(pid)] = b
    return out


def pack_batches(ctx, batches):
    """预测批次 → 场计算要用的紧凑结构。"""
    frame = int(ctx.frame)
    n_steps = int(round(HORIZON / DT))
    packs = []
    for pid, b in batches.items():
        st = (ctx.tracks.get(int(pid)) or {}).get(frame)
        if st is None:
            continue
        modes = []
        for m in b.modes:
            xy = np.asarray(m.xy[:n_steps], dtype=np.float64)
            if xy.shape[0] < n_steps:
                continue
            prof = (m.meta or {}).get("cov_profile") if getattr(m, "meta", None) else None
            prof = (prof or {}).get("cov")
            modes.append((xy, float(m.prob), float(m.sigma_m), prof))
        if not modes:
            continue
        packs.append(dict(pid=int(pid), modes=modes, dims=tuple(st.dimensions),
                          yaw=float(st.yaw),
                          p_u=float(getattr(b, "p_unknown", 0.0) or 0.0),
                          xy0=(float(st.position[0]), float(st.position[1])),
                          vel=(float(st.velocity[0]), float(st.velocity[1]))))
    return packs


def rollout_poses(res, ego_state, keep_ids):
    """每个动作的**真实 rollout 位姿序列**（含逐步航向）。

    不要用 `field_u0_vs_avoidable._rel_poses` 从 `item["xy"]` 反推位姿：那个函数
    给所有步复用同一个初始航向。u0 是直行所以看不出问题，但转向/联合动作的车身
    会一路保持初始朝向，解析接触概率算的是一个姿态错误的矩形 —— 实测 inD/307
    上 a_c 被压到 0.919（求解器 0.965），ego 格点的相态从 warning 翻成 danger。

    rollout 对 `pose0` 是刚体等变的，所以把真实位姿整体平移到格点即可
    （`_shift` 只动平移分量、保留旋转），ego 格点上能逐位复现求解器的数值。
    调用参数必须与 `_eval_action` 完全一致，否则画的不是求解器评估的那条路径。
    """
    from experiments.solver.primitives import rollout
    from experiments.solver.action_conditioned_solver import _pose_of
    ego_vel = (ego_state.velocity[0], 0.0, ego_state.velocity[1])
    pose0 = ego_state.pose if hasattr(ego_state, "pose") else _pose_of(ego_state)
    out = []
    for r in res.action_risks:
        a = r.action
        if a.action_id not in keep_ids:
            continue
        rr = rollout(pose0, ego_vel, a, HORIZON, DT, PC.PARAMS,
                     dims=ego_state.dimensions)
        out.append((rr["poses"], {"action_id": a.action_id, "set": a.set_name,
                                  "kind": a.kind, "p_hit": float(r.p_hit)}))
    return out


def compute_fields(ctx, packs, rolls, arm, eps, x0, x1, z0, z1, res_m):
    """在矩形网格上算 p0 / Ac / Ae / A 四个场与相态场。

    `rolls` 是 `rollout_poses` 给出的 [(poses, meta)]，poses 为该动作在 ego 原位
    的真实位姿（含航向），逐格平移复用。
    """
    ego_id, frame = int(ctx.ego_id), int(ctx.frame)
    st = (ctx.tracks.get(ego_id) or {}).get(frame)
    cx, cz, yaw = float(st.position[0]), float(st.position[1]), float(st.yaw)
    dims_ego = tuple(st.dimensions)
    n_steps = int(round(HORIZON / DT))
    upper = ARMS[arm]["unk"] == "upper_bound"

    # ego 精确落在网格节点上：场在冲突现场梯度极陡，错开半格图上读数就与曲线对不上。
    xs = np.concatenate([np.arange(cx, x0 - 1e-9, -res_m)[::-1],
                         np.arange(cx + res_m, x1 + 1e-9, res_m)])
    zs = np.concatenate([np.arange(cz, z0 - 1e-9, -res_m)[::-1],
                         np.arange(cz + res_m, z1 + 1e-9, res_m)])
    nx, nz = len(xs), len(zs)

    i_u0 = next(k for k, (_, a) in enumerate(rolls) if a["action_id"] == "u0")
    idx_c = [k for k, (_, a) in enumerate(rolls) if a["set"] == "uc"]
    idx_e = [k for k, (_, a) in enumerate(rolls) if a["set"] == "ue"]

    def _p_at(poses):
        surv, ru_max = 1.0, 0.0
        for p in packs:
            known = 0.0
            for xy, pk, sg, prof in p["modes"]:
                r = mode_contact_probability(poses, dims_ego, xy, p["dims"], DT,
                                             sigma_m=sg, cov_profile=prof,
                                             other_yaw0=p["yaw"])
                known += pk * float(r["p"])
            surv *= (1.0 - min(1.0, known))
            if p["p_u"] > 1e-9:
                if upper:
                    ru = p["p_u"]
                else:
                    q = unknown_contact_probability(
                        poses, dims_ego, p["xy0"], p["vel"], p["dims"], DT,
                        a_max=A_MAX_UNKNOWN, agent_yaw=p["yaw"],
                        n_steps=n_steps)["p"]
                    ru = p["p_u"] * float(q)
                ru_max = max(ru_max, min(1.0, ru))
        # 与求解器一致：未知分支取"最坏单个参与者"，不按独立事件连乘
        return min(1.0, (1.0 - surv) + ru_max)

    P0 = np.zeros((nz, nx))
    AC = np.ones((nz, nx))
    AE = np.ones((nz, nx))
    PH = np.zeros((nz, nx), dtype=np.int8)
    t0 = time.time()
    for i, xx in enumerate(xs):
        for j, zz in enumerate(zs):
            dx, dz = float(xx) - cx, float(zz) - cz
            vals = [_p_at(_shift(poses, dx, dz)) for poses, _a in rolls]
            p0 = vals[i_u0]
            ac = min([vals[k] for k in idx_c]) if idx_c else 1.0
            ae = min([vals[k] for k in idx_e]) if idx_e else 1.0
            P0[j, i], AC[j, i], AE[j, i] = p0, ac, ae
            # decide_phase 的互斥优先级（impact 与 LRP 门控是时序量，不进空间场）
            if p0 <= eps + 1e-12:
                PH[j, i] = 0
            elif ac <= eps + 1e-12:
                PH[j, i] = 1
            elif ae <= eps + 1e-12:
                PH[j, i] = 2
            else:
                PH[j, i] = 3
        if i % 6 == 0:
            print("    列 %d/%d  %.0fs" % (i, nx, time.time() - t0), flush=True)
    A = np.minimum(P0, np.minimum(AC, AE))
    return {"extent": [float(xs[0]), float(xs[-1]), float(zs[0]), float(zs[-1])],
            "res_m": float(res_m),
            "ego_ij": [int(np.argmin(np.abs(zs - cz))), int(np.argmin(np.abs(xs - cx)))],
            "p0": np.round(P0, 5).tolist(), "Ac": np.round(AC, 5).tolist(),
            "Ae": np.round(AE, 5).tolist(), "A": np.round(A, 5).tolist(),
            "phase": PH.tolist(), "n_actions": len(rolls),
            "n_uc": len(idx_c), "n_ue": len(idx_e),
            "ms": round((time.time() - t0) * 1e3, 1)}


def pick_actions(items: List[Dict[str, Any]], n_each: int = 2) -> List[Dict[str, Any]]:
    """从完整动作集里挑代表：u0 + 每个 (set, kind) 组合里 p_hit 最小的 n_each 条。

    全量 28 条动作 × 每格 5 车 × 6 模态的解析积分要跑十几分钟一臂；这里按
    (集合, 类别) 分层取最优几条。取"最优"而不是随机，是因为 Ac/Ae 都是 min，
    次优动作对结果没有贡献，去掉它们只会让 min 略微偏高（保守侧），不会翻转结论。
    """
    out = [a for a in items if a["action_id"] == "u0"]
    buckets: Dict[Any, List[Dict[str, Any]]] = {}
    for a in items:
        if a["action_id"] == "u0":
            continue
        buckets.setdefault((a["set"], a["kind"]), []).append(a)
    for _k, v in sorted(buckets.items(), key=lambda kv: str(kv[0])):
        out.extend(sorted(v, key=lambda x: float(x["p_hit"]))[:n_each])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--case", type=int, required=True)
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--frame", type=int, default=None,
                    help="默认峰值帧；峰值帧通常已饱和，出图请显式指定起始帧")
    ap.add_argument("--src", default=None)
    ap.add_argument("--checkpoint", default=os.path.join(ROOT, "runs/models/qtp.pt"))
    ap.add_argument("--conformal", default=os.path.join(ROOT, "runs/models/conformal_qtp.json"))
    ap.add_argument("--res", type=float, default=3.2)
    ap.add_argument("--margin", type=float, default=2.0)
    ap.add_argument("--n-each", type=int, default=2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    ds = a.dataset
    src = a.src or os.path.join(ROOT, "runs/paper/%s_gt.json" % ds)
    case = json.load(open(src, encoding="utf-8"))["cases"][a.case]
    cfg = C.load_config()
    dd = REG.resolve_data_dir(ds, cfg)
    rec = LA.read_recording(ds, dd, int(case["recording"]))
    fps = float(rec.get("fps") or 25.0)
    fut = int(round(HORIZON * fps))
    ego = int(case["ego"])
    kf = int(a.frame if a.frame is not None else case["peak_frame"])
    row = next(s for s in case["series"] if int(s["frame"]) == kf)
    eps = float(row["epsilon_eff"])

    predict = PC.make_predictor(a.checkpoint, history=12)
    cal = CF.load(a.conformal) if a.conformal else None
    win = LA.build_window(ds, int(case["recording"]), kf, ego, history_frames=12,
                          future_frames=fut, data_dir=dd, config=cfg,
                          require_future=False)
    ctx = win.online_context()
    pids = [int(p) for p in row["participants"]]

    # 动作集只取决于自车运动学与 PARAMS，与被消融的组件无关 → 四个臂共用
    # 完整方法算出的同一组 rollout 路径，保证唯一变量是风险模型。
    B_full = make_batches(ctx, pids, "full", predict, cal, ds)
    est = (ctx.tracks.get(ego) or {}).get(kf)
    res_full = PC.solve_at(ctx, B_full)
    items = pick_actions(PC.action_projection(ctx, res_full, est), a.n_each)
    keep = {x["action_id"] for x in items}
    rolls = rollout_poses(res_full, est, keep)

    batches = (B_full if a.arm == "full"
               else make_batches(ctx, pids, a.arm, predict, cal, ds))
    packs = pack_batches(ctx, batches)

    # 画图要用的车辆位姿：非峰值帧时 case["agents"] 对不上，这里自己建
    ex, ez = float(est.position[0]), float(est.position[1])
    agents = []
    for tid in ctx.track_ids:
        s = (ctx.tracks.get(int(tid)) or {}).get(kf)
        if s is None or math.hypot(s.position[0] - ex, s.position[1] - ez) > 90.0:
            continue
        agents.append({"id": int(tid), "x": round(float(s.position[0]), 3),
                       "z": round(float(s.position[1]), 3),
                       "yaw": round(float(s.yaw), 4),
                       "w": round(float(s.dimensions[0]), 2),
                       "l": round(float(s.dimensions[2]), 2),
                       "cls": str(s.cls), "is_ego": int(tid) == ego})

    v = VIEW.get(ds, dict(w=120.0, h=80.0))
    hw, hh = v["w"] / 2 + a.margin, v["h"] / 2 + a.margin
    print("%s 案例%d [%s] ego=%d frame=%d(t=%.1fs) ε=%.3f 动作 %d 条 参与者=%s"
          % (ds, a.case, a.arm, ego, kf, row["t_s"], eps, len(rolls), pids), flush=True)
    print("  p_u = %s" % {p["pid"]: round(p["p_u"], 3) for p in packs}, flush=True)

    out = compute_fields(ctx, packs, rolls, a.arm, eps,
                         ex - hw, ex + hw, ez - hh, ez + hh, a.res)

    # 自检：ego 格点上的四个场必须复现求解器在该帧的标量
    res_arm = ACS.solve(ctx, {p: b for p, b in batches.items()}, PC.PARAMS,
                        horizon_s=HORIZON, dt=DT, epsilon=eps,
                        samples_per_mode=4, min_samples=1, seed=0,
                        estimator="analytic", unknown_policy=ARMS[a.arm]["unk"])
    jz, ix = out["ego_ij"]
    probe = (float(np.asarray(out["p0"])[jz, ix]),
             1.0 - float(np.asarray(out["Ac"])[jz, ix]),
             1.0 - float(np.asarray(out["Ae"])[jz, ix]))
    ref = (float(res_arm.p_hit0), float(res_arm.a_c), float(res_arm.a_e))
    bad = [n for n, p, q in zip("p0 a_c a_e".split(), probe, ref) if abs(p - q) > 0.02]
    g_phase = PHASES[int(np.asarray(out["phase"])[jz, ix])]
    print("  自检 ego 格点：p0 %.3f/%.3f  a_c %.3f/%.3f  a_e %.3f/%.3f（格点/求解器）%s"
          % (probe[0], ref[0], probe[1], ref[1], probe[2], ref[2],
             "" if not bad else "  !! 不一致：" + ",".join(bad)))
    print("  相态：格点 %s / 求解器 %s%s"
          % (g_phase, res_arm.phase,
             "" if g_phase == res_arm.phase else "  !! 相态不一致"))

    out.update({"dataset": ds, "case": a.case, "arm": a.arm, "ego": ego,
                "frame": kf, "t_s": row["t_s"], "recording": int(case["recording"]),
                "epsilon_eff": eps, "agents": agents,
                "foe": case.get("gt_gap_other"),
                "p_u": {str(p["pid"]): round(p["p_u"], 5) for p in packs},
                "solver": {"p_hit0": ref[0], "a_c": ref[1], "a_e": ref[2],
                           "phase": res_arm.phase}})
    A = np.asarray(out["A"])
    PH = np.asarray(out["phase"])
    out["ego_A"] = float(A[jz, ix])
    out["mean_A"] = float(A.mean())
    out["phase_frac"] = {PHASES[k]: float((PH == k).mean()) for k in range(4)}
    dst = a.out or os.path.join(ROOT, "runs/paper/abl_field_%s_%d_%s.json"
                                % (ds, a.case, a.arm))
    json.dump(out, open(dst, "w"))
    print("写出 %s（%.0f s）ego 处 A=%.3f 均值 %.3f  相态占比 %s"
          % (dst, out["ms"] / 1000, out["ego_A"], out["mean_A"],
             {k: round(v, 3) for k, v in out["phase_frac"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
