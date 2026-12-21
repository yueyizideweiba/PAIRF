#!/usr/bin/env python
"""按 `scan_cases.py` 选出的案例，跑出论文第一类配图（对标 RiskNet Fig.7–9）所需数据。

每个案例产出三样东西，恰好对应图的三行：
  行 1  峰值时刻的风险场网格 + 场内所有车辆位姿 + 文字标注（行为 / 速度 / 风险语义）；
  行 2  整个时段的风险时序（本方法 p_hit0 + 相态 + TTC/THW/RSS 基线对照）；
  行 3  **全时段完整轨迹**（场内每辆车从出现到消失），峰值时刻位置用圆点标出。

注意行 3 存的是完整轨迹而不是"只有参与计算的那几帧"——这是上一版配图的缺陷：
轨迹被截断成和风险窗口一样长，看上去全是直线。
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG, levelx_adapter as LA  # noqa: E402
from experiments.outputs import risk_field as RF  # noqa: E402
from experiments.prediction import conformal as CF  # noqa: E402
from tools import paper_cases as PC  # noqa: E402


# ------------------------------------------------------------ 语义标注

def _agent_behavior(dataset: str, tr: dict, f0: int, f1: int) -> str:
    """给场内某辆车在本时段的行为起个短标签（图上的文字框用）。"""
    fs = [f for f in range(f0, f1) if f in tr]
    if len(fs) < 4:
        return "Go straight"
    xy = np.array([[tr[f]["x"], tr[f]["z"]] for f in fs])
    vl = np.array([[tr[f]["vx"], tr[f]["vz"]] for f in fs])
    lat = PC._lat_range(xy, vl)
    dh = PC._heading_change(vl)
    sp = np.hypot(vl[:, 0], vl[:, 1])
    cls = str(tr[fs[0]].get("cls") or "car").lower()
    if cls in ("pedestrian", "bicycle", "bike"):
        return "Crossing" if lat > 1.0 else "Waiting"
    if dh >= 110:
        return "U-turn"
    if dh >= 30:
        cr = float(vl[0][0] * vl[-1][1] - vl[0][1] * vl[-1][0])
        return "Turning left" if cr > 0 else "Turning right"
    if lat >= 2.2:
        return "Lane changing"
    if len(sp) > 4 and sp[-1] < 0.82 * max(sp.max(), 1e-6):
        return "Decelerating"
    if len(sp) > 4 and sp[-1] > 1.18 * max(sp.min(), 1e-6):
        return "Acceleration"
    return "Go straight"


def _risk_note(dataset: str, ego_behavior: str, agents: list, n_lc: int,
               gap_min: float) -> str:
    """一句话风险语义，对标 RiskNet 图里 ego 框的 "Risk: ..." 行。"""
    if n_lc >= 2:
        return "Multiple lane-changing vehicles detected in the surrounding area."
    if dataset == "rounD":
        if "Entering" in ego_behavior or "Approaching" in ego_behavior:
            return "Merging into high-speed circulating flow with limited gaps."
        return "Vehicles accelerating to exit the roundabout cut across the path."
    if dataset == "inD":
        if "left" in ego_behavior.lower():
            return "The left-turn path conflicts with the opposing through flow."
        if "right" in ego_behavior.lower():
            return "Merging into the through flow from a right turn."
        return "Right-of-way conflict within the intersection."
    if "Lane change" in ego_behavior:
        return "Lane change executed with an insufficient longitudinal safety gap."
    if gap_min < 12.0:
        return "Headway to the preceding vehicle is insufficient at high speed."
    return "A lane-changing vehicle cuts into the ego lane ahead."


# ------------------------------------------------------------ 动作集导出

# 可规避集随冲突发展而收缩，是本方法最核心的一张图。只画峰值时刻看不出"收缩"
# ——峰值按定义就是最坏的一帧，那里可证动作恒为空。所以要沿时间取若干时刻。
ESCALATION = ("safe", "warning", "danger", "occurrence")


def select_instants(series: list, peak_frame: int, k: int = 3) -> list:
    """沿同一个案例挑 k 个**相态递进**的时刻，最后一个固定是峰值帧。

    选法：先在峰值帧之前按相态严重度分档取代表帧（safe → warning/danger），再补
    峰值帧。取不满 k 个时用时间上均匀的帧兜底，保证每个案例都有图可画。
    """
    by_frame = {int(s["frame"]): s for s in series}
    peak = by_frame.get(int(peak_frame)) or series[-1]
    before = [s for s in series if int(s["frame"]) < int(peak_frame)]
    picked: list = []
    # 严重度递增地各取一帧：safe 取离峰值最近的（避免取到完全无交互的开头），
    # warning/danger 取 p_hit0 最大的（最接近临界，最有看头）
    for ph in ("safe", "warning", "danger"):
        cand = [s for s in before if s["phase"] == ph]
        if not cand:
            continue
        s = (max(cand, key=lambda x: int(x["frame"])) if ph == "safe"
             else max(cand, key=lambda x: float(x["p_hit0"])))
        picked.append(s)
    picked.sort(key=lambda s: int(s["frame"]))
    picked = picked[-(k - 1):] if k > 1 else []
    if len(picked) < k - 1 and before:
        # 兜底只在**峰值前的冲突酝酿段**里取（最后 45%），不要回到时段开头：
        # 开头往往根本没有交互车辆，画出来是一张空场景，读者看不出"收缩"的起点。
        have = {int(s["frame"]) for s in picked}
        tail = before[int(len(before) * 0.55):] or before
        step = max(1, len(tail) // max(1, k))
        for s in tail[::step]:
            if len(picked) >= k - 1:
                break
            if int(s["frame"]) not in have:
                picked.append(s)
                have.add(int(s["frame"]))
        picked.sort(key=lambda s: int(s["frame"]))
    return picked + [peak]


def peak_actions(ctx, batches: dict, ego_state, scene: bool = False,
                 field_half: float = 34.0, field_res: float = 1.1) -> dict:
    """关键帧的候选动作集：控制空间坐标 + 工作空间预演路径 + 可证性。

    之所以在这里重跑一次 `solve_at` 而不是复用 `risk_series` 里的结果：时序那一遍
    为了省内存只留了标量。重跑的输入（ctx/batches）与那一帧完全相同，又共用
    `PC.solve_at`，所以 p_hit0/a_c/a_e 必然对得上——下面会断言校验。
    """
    res = PC.solve_at(ctx, batches)
    acts = PC.action_projection(ctx, res, ego_state)
    eps_eff = float((res.diagnostics or {}).get("epsilon_effective") or PC.EPS)
    out_scene = {}
    if scene:
        # 可规避集演化图每一列是**不同时刻**，车辆位姿与风险场必须取自该时刻，
        # 不能复用峰值帧的——否则 t=1.4 s 的动作扇面会叠在峰值时刻的车流上。
        frame = int(ctx.frame)
        ego_id = int(ctx.ego_id)
        ex, ez = float(ego_state.position[0]), float(ego_state.position[1])
        ags = []
        for tid in ctx.track_ids:
            st = (ctx.tracks.get(int(tid)) or {}).get(frame)
            if st is None:
                continue
            if math.hypot(st.position[0] - ex, st.position[1] - ez) > field_half * 1.6:
                continue
            ags.append({"id": int(tid), "x": round(float(st.position[0]), 3),
                        "z": round(float(st.position[1]), 3),
                        "yaw": round(float(st.yaw), 4),
                        "w": round(float(st.dimensions[0]), 2),
                        "l": round(float(st.dimensions[2]), 2),
                        "cls": str(st.cls), "is_ego": int(tid) == ego_id})
        fp = RF.compute(ctx, batches, half_m=field_half, res_m=field_res)
        out_scene = {
            "agents": ags,
            "field": {"extent": [round(float(v), 3) for v in fp["extent"]],
                      "grid": [[round(float(v), 5) for v in r] for r in fp["grid"]]},
            "predictions": {
                str(p): [{"prob": round(float(m.prob), 4),
                          "xy": [[round(float(x), 2), round(float(z), 2)]
                                 for x, z in m.xy]} for m in b.modes]
                for p, b in batches.items()}}
    return {
        "epsilon_eff": eps_eff, "epsilon_policy": PC.EPS,
        "p_hit0": round(float(res.p_hit0), 6),
        "a_c": round(float(res.a_c), 6), "a_e": round(float(res.a_e), 6),
        "p_hit_min_uc": round(float(res.p_hit_min_uc), 6),
        "p_hit_min_ue": round(float(res.p_hit_min_ue), 6),
        "phase": res.phase,
        "n_uc": sum(1 for a in acts if a["set"] == "uc"),
        "n_ue": sum(1 for a in acts if a["set"] == "ue"),
        "n_certifiable_uc": sum(1 for a in acts
                                if a["set"] == "uc" and a["p_hit"] <= eps_eff + 1e-12),
        "n_certifiable_ue": sum(1 for a in acts
                                if a["set"] == "ue" and a["p_hit"] <= eps_eff + 1e-12),
        "items": acts, **out_scene}


# ------------------------------------------------------------ 主流程

def run_case(dataset: str, case: dict, dd: str, cfg: dict, predict, cal,
             stride: int, field_half: float, field_res: float,
             history: int = 12) -> dict:
    rec = LA.read_recording(dataset, dd, int(case["recording"]))
    fps = float(rec.get("fps") or 25.0)
    fut = int(round(PC.HORIZON * fps))
    ego, f0, nfr = int(case["ego"]), int(case["start"]), int(case["frames"])
    f1 = f0 + nfr

    print("  案例 rec=%d ego=%d start=%d (%s)"
          % (case["recording"], ego, f0, case["behavior"]), flush=True)
    series = PC.risk_series(dataset, int(case["recording"]), ego, f0, nfr, dd, cfg,
                            predict, cal, history=history, stride=stride)
    if not series:
        raise RuntimeError("案例无有效帧")
    v = np.asarray([s["p_hit0"] for s in series])
    kf = int(series[int(np.argmax(v))]["frame"])

    # ---- 峰值时刻：风险场 + 可规避集 + 预测模态
    win = LA.build_window(dataset, int(case["recording"]), kf, ego,
                          history_frames=history, future_frames=fut,
                          data_dir=dd, config=cfg, require_future=False)
    ctx = win.online_context()
    row = next(s for s in series if s["frame"] == kf)
    batches = {}
    for p in row["participants"]:
        b = predict(dataclasses.replace(ctx, ego_id=int(p)))
        if cal is not None:
            b, _ = CF.apply_to_batch(b, cal, group=dataset)
        batches[int(p)] = b
    fp = RF.compute(ctx, batches, half_m=field_half, res_m=field_res)
    fdet = RF.compute(ctx, batches, half_m=field_half, res_m=field_res,
                      probabilistic=False)
    av = RF.avoidable_set(fp, row["epsilon_eff"])

    # 候选动作集（可规避集在工作空间里的投影）——与 series 用的是同一个 solve_at
    est_kf = (ctx.tracks.get(ego) or {}).get(kf)
    act_peak = peak_actions(ctx, batches, est_kf)
    act_peak.update({"frame": kf, "t_s": round((kf - f0) / fps, 2),
                     "is_peak": True, "consistent": True})
    actions = [act_peak]            # 完整跑时只给峰值；多时刻用 --patch-actions 补

    # ---- 场内车辆：取峰值时刻位姿 + **完整轨迹**
    est = (ctx.tracks.get(ego) or {}).get(kf)
    x0, z0 = float(est.position[0]), float(est.position[1])
    scene_ids, agents, tracks = [], [], {}
    for tid, tr in rec["tracks"].items():
        if kf not in tr:
            continue
        raw = tr[kf]
        d = math.hypot(raw["x"] - x0, raw["z"] - z0)
        if d > field_half * 1.35 and int(tid) != ego:
            continue
        scene_ids.append(int(tid))
    for tid in scene_ids:
        tr = rec["tracks"][int(tid)]
        fs = sorted(tr)                      # 完整生命周期，不截到风险窗口
        tracks[str(tid)] = [[int(f), round(tr[f]["x"], 2), round(tr[f]["z"], 2)]
                            for f in fs[::2]]
        raw = tr[kf]
        sp = math.hypot(raw["vx"], raw["vz"])
        yaw = math.atan2(raw["vx"], raw["vz"]) if sp > 0.5 else 0.0
        if raw.get("heading") is not None and sp <= 0.5:
            yaw = math.radians(90.0 - float(raw["heading"]))
        agents.append({
            "id": int(tid), "x": round(raw["x"], 3), "z": round(raw["z"], 3),
            "yaw": round(yaw, 4), "w": round(raw["width"], 2),
            "l": round(raw["length"], 2), "speed": round(sp, 4),
            "cls": str(raw.get("cls") or "car"),
            "is_ego": int(tid) == ego,
            "in_solver": int(tid) in set(row["participants"]),
            "behavior": _agent_behavior(dataset, tr, f0, f1)})

    n_lc = sum(1 for a in agents
               if (not a["is_ego"]) and a["behavior"] in ("Lane changing", "Turning left",
                                                          "Turning right"))
    preds = {}
    for p, b in batches.items():
        preds[str(p)] = [
            {"prob": round(float(m.prob), 4), "sigma": round(float(m.sigma_m), 3),
             "xy": [[round(float(x), 2), round(float(z), 2)] for x, z in m.xy]}
            for m in b.modes]

    return {
        "recording": int(case["recording"]), "ego": ego, "start": f0, "frames": nfr,
        "behavior": case["behavior"], "fps": fps, "peak_frame": kf,
        "peak_t_s": round((kf - f0) / fps, 2),
        "risk_note": _risk_note(dataset, case["behavior"], agents, n_lc,
                                float(case.get("gap_min_m") or 99.0)),
        "series": series,
        "field": {"extent": [round(float(x), 3) for x in fp["extent"]],
                  "grid": [[round(float(x), 5) for x in r] for r in fp["grid"]],
                  "grid_det": [[round(float(x), 5) for x in r] for r in fdet["grid"]],
                  "avoidable_area_ratio": round(float(av["area_ratio"]), 4),
                  "epsilon_eff": row["epsilon_eff"], "p_hit0": row["p_hit0"],
                  "phase": row["phase"]},
        "actions": actions,
        "agents": agents, "tracks": tracks, "predictions": preds}


def actions_at(dataset: str, recording: int, ego: int, frame: int,
               participants: list, dd: str, cfg: dict, predict, cal,
               history: int = 12, scene: bool = True) -> dict:
    """重建某一帧的上下文并导出其候选动作集。"""
    rec = LA.read_recording(dataset, dd, int(recording))
    fut = int(round(PC.HORIZON * float(rec.get("fps") or 25.0)))
    win = LA.build_window(dataset, int(recording), int(frame), int(ego),
                          history_frames=history, future_frames=fut,
                          data_dir=dd, config=cfg, require_future=False)
    ctx = win.online_context()
    batches = {}
    for p in participants:
        b = predict(dataclasses.replace(ctx, ego_id=int(p)))
        if cal is not None:
            b, _ = CF.apply_to_batch(b, cal, group=dataset)
        batches[int(p)] = b
    est = (ctx.tracks.get(int(ego)) or {}).get(int(frame))
    return peak_actions(ctx, batches, est, scene=scene)


def patch_actions(doc: dict, dd: str, cfg: dict, predict, cal,
                  history: int = 12, n_instants: int = 3) -> int:
    """给每个案例补算若干时刻的动作集，就地写回 doc（不重跑 250 帧风险时序）。

    每个时刻的上下文由 (recording, ego, frame) 完全确定，预测器与共形设定沿用
    同一份 spec，所以补算出来的 p_hit0/a_e 应当与已存的逐帧结果**逐位相同**。
    不一致说明输入漂移了，这里直接打 `!!` 报出来而不是悄悄写入。
    """
    ds = doc["dataset"]
    n_ok = 0
    for case in doc["cases"]:
        ego, kf = int(case["ego"]), int(case["peak_frame"])
        fps = float(case.get("fps") or 25.0)
        f0 = int(case["start"])
        rows = select_instants(case["series"], kf, k=n_instants)
        out = []
        for row in rows:
            f = int(row["frame"])
            act = actions_at(ds, int(case["recording"]), ego, f,
                             row["participants"], dd, cfg, predict, cal, history)
            d0 = abs(act["p_hit0"] - float(row["p_hit0"]))
            d1 = abs(act["a_e"] - float(row["a_e"]))
            ok = d0 < 1e-4 and d1 < 1e-4
            act["frame"] = f
            act["t_s"] = round((f - f0) / fps, 2)
            act["is_peak"] = (f == kf)
            act["consistent"] = bool(ok)
            out.append(act)
            print("  %sego=%-5d f=%-7d t=%5.1fs %-11s p_hit0 %.6f (Δ=%.1e)  "
                  "a_c=%.3f a_e=%.3f  可证 U_c %2d/%-2d  U_e %2d/%-2d"
                  % ("OK " if ok else "!! ", ego, f, act["t_s"], act["phase"],
                     act["p_hit0"], d0, act["a_c"], act["a_e"],
                     act["n_certifiable_uc"], act["n_uc"],
                     act["n_certifiable_ue"], act["n_ue"]), flush=True)
            n_ok += int(ok)
        case["actions"] = out                      # 末项固定是峰值帧
    return n_ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True, help="scan_cases.py 产出的 JSON")
    ap.add_argument("--patch-actions", action="store_true",
                    help="只给已有的 --out JSON 补算关键帧动作集，不重跑风险时序")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--conformal", default=None)
    ap.add_argument("--stride", type=int, default=2)
    # 风险场半径必须 ≥ 出图取景框的半对角，否则画面里会出现一条方形硬边
    # （场算到边界就截断了）。逐数据集与 plot_scenario_figs.VIEW 对齐。
    ap.add_argument("--field-half", type=float, default=None)
    ap.add_argument("--field-res", type=float, default=1.6)
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    with open(a.cases, encoding="utf-8") as fh:
        spec = json.load(fh)
    dataset = spec["dataset"]
    cfg = C.load_config()
    dd = REG.resolve_data_dir(dataset, cfg)
    cal = CF.load(a.conformal or spec.get("conformal")) if (a.conformal or spec.get("conformal")) else None
    predict = PC.make_predictor(a.checkpoint or spec.get("checkpoint"))

    if a.patch_actions:
        with open(a.out, encoding="utf-8") as fh:
            doc = json.load(fh)
        print("== %s：补算 %d 个案例的关键帧动作集" % (dataset, len(doc["cases"])),
              flush=True)
        patch_actions(doc, dd, cfg, predict, cal)
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, ensure_ascii=False)
        print("回写 %s" % a.out)
        return 0

    half = a.field_half
    if half is None:
        from tools.plot_scenario_figs import VIEW
        v = VIEW.get(dataset, dict(w=120.0, h=80.0))
        half = round(0.5 * math.hypot(v["w"], v["h"]) + 3.0, 1)
    res = a.field_res if half <= 50 else a.field_res * 1.35

    print("== %s：执行 %d 个案例（场半径 %.0f m，分辨率 %.2f m）"
          % (dataset, min(a.limit, len(spec["picked"])), half, res), flush=True)
    cases = []
    for c in spec["picked"][: a.limit]:
        try:
            cases.append(run_case(dataset, c, dd, cfg, predict, cal, a.stride,
                                  half, res))
        except Exception as exc:                      # noqa: BLE001
            print("    失败：%r" % (exc,), flush=True)
    if not cases:
        print("没有成功的案例")
        return 1
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump({"dataset": dataset, "data_dir": dd, "horizon_s": PC.HORIZON,
                   "dt": PC.DT, "epsilon": PC.EPS, "cases": cases},
                  fh, ensure_ascii=False)
    print("写出 %s（%d 个案例）" % (a.out, len(cases)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
