"""KG-LRP 流水线：把「多阶段可规避性模型 + 场景知识图谱 + LRP 预报」串成闭环。

三层：
  1. 物理层（lrp_forecast）：逐帧 a_req、GT_LRP、t_cap 的 p10/p50/p90；
  2. 图结构层（scene_kg + kg_mutation）：时序事实、突变事件、独立/非独立标注；
  3. 决策层（本模块）：物理先验 + 图似然融合、按 p10 触发的反事实规避、数据集评测。

对单条样本/单个 TrackManager 都能跑；`evaluate_dataset` 输出闭环指标。
"""
from __future__ import annotations

import glob
import json
import math
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from lrp_forecast import (CAP_BRAKE, DictSource, PoseSource, TmSource, build_actor_series,
                          forecast_lrp, forecast_pole, forecast_trace, gt_lrp, pair_series,
                          phase_of, required_decel, state_of)
from scene_kg import SceneKG
from kg_mutation import annotate_leads, event_summary, mutation_series


# --------------------------------------------------------------------------- 配对
def infer_pair_from_instance(inst: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    meta = inst.get("meta") or {}
    actors = inst.get("actors") or []
    t2k = {int(a["track_id"]): a["key"] for a in actors if a.get("track_id") is not None}
    ct = meta.get("collision_tracks") or []
    if len(ct) >= 2 and int(ct[0]) in t2k and int(ct[1]) in t2k:
        return (t2k[int(ct[0])], t2k[int(ct[1])])
    keys = {a["key"] for a in actors}
    for cp in ((inst.get("audit") or {}).get("contact_pairs") or []):
        a, b = cp.get("pair") or []
        if a in keys and b in keys:
            return (a, b)
    return None


# --------------------------------------------------------------------------- 图似然融合
def fuse_lrp(prior: Dict[str, Any], events: Sequence[Dict[str, Any]],
             t_now: int, fusion_mode: str = "shift",
             retrieved: Optional[Any] = None) -> Dict[str, Any]:
    """物理先验 + 图突变似然。

    先验是 forecast_lrp 的 p10/p50/p90。独立前兆事件（T2/T3/T4 残差）会把分布
    往事件之后推（因为前兆应领先 LRP 1–6 帧）；非独立事件（a_req 阈值穿越）
    不参与融合——它们就是物理量本身。

    `fusion_mode`（§I15.3）：
      * "shift"：旧行为（事件平移分位数），保留供回归；
      * "prior"：**不再平移**。事件的证据已经在 `mode_posterior` 里用进先验了，
        这里再做一次平移就是双重计数；只做一致性检查（返回 `lead_observed` 供核对）；
      * "both"：两者都做，仅用于消融对比（会双重计数，不要用于正式结果）。

    `retrieved`（§I9）：`pattern_library.retrieved_prior(...)` 的返回。
    给了就把它当**第三项**按相似度混进 p50、并按邻居散度放宽 p10/p90；
    `None` 时行为与改造前**逐值一致**。
    """
    if prior.get("t_lrp_p50") is None or prior.get("abstain"):
        return {"t_lrp_p10": None, "t_lrp_p50": None, "t_lrp_p90": None,
                "source": "abstain", "events_used": 0, "fusion_mode": str(fusion_mode),
                "retrieved_used": 0}
    # 检索先验（I9）：按相似度把 p50 往邻居拉、把区间按散度放宽
    _w_ret = float((retrieved or {}).get("mean_sim") or 0.0) if retrieved else 0.0
    _w_ret = max(0.0, min(1.0, _w_ret))
    mode = str(fusion_mode or "shift").lower()
    if mode not in ("shift", "prior", "both"):
        mode = "shift"
    if mode == "prior":
        used = sum(1 for e in events if e.get("independent") and e.get("lead") is not None)
        return {"t_lrp_p10": prior["t_lrp_p10"], "t_lrp_p50": prior["t_lrp_p50"],
                "t_lrp_p90": prior["t_lrp_p90"],
                "source": "physics+prior" if used else "physics",
                "events_used": int(used), "lead_observed": [e.get("lead") for e in events
                                                            if e.get("independent")],
                "fusion_mode": mode}
    lo, mid, hi = prior["t_lrp_p10"], prior["t_lrp_p50"], prior["t_lrp_p90"]
    used = 0
    for e in events:
        if not e.get("independent"):
            continue
        lead = e.get("lead")
        if lead is None or lead <= 0 or lead > 12:
            continue
        shift = min(3.0, 0.25 * float(e.get("magnitude") or 1.0))
        mid = max(mid, float(e["frame"]) + 2.0 + shift)
        lo = max(lo, float(e["frame"]) + 1.0)
        used += 1
    if retrieved and float(retrieved.get("t_lrp_p50") or 0.0) > 0.0:
        r50 = float(retrieved["t_lrp_p50"])
        mid = (1.0 - _w_ret) * float(mid) + _w_ret * r50
        # 邻居越不一致，区间越宽（用检索到的 p10/p90 跨度与自身跨度取并）
        r_lo = float(retrieved.get("t_lrp_p10") or lo)
        r_hi = float(retrieved.get("t_lrp_p90") or hi)
        lo = min(float(lo), r_lo)
        hi = max(float(hi), r_hi)
    out = {"t_lrp_p10": float(lo), "t_lrp_p50": float(mid), "t_lrp_p90": float(hi),
           "source": "physics+graph" if used else "physics", "events_used": int(used),
           "fusion_mode": mode,
           "retrieved_used": (int(retrieved.get("n") or 0) if retrieved else 0),
           "retrieved_weight": round(float(_w_ret), 4)}
    if mode == "both":
        out["double_counted"] = True      # 消融用：事件先在先验里、又在输出端平移了一次
    return out


# --------------------------------------------------------------------------- 单源分析
_PATTERN_LIB: Dict[str, Any] = {"path": None, "lib": None}


def pattern_library(path: Optional[str] = None):
    """懒加载场景原型库（`tools/build_pattern_library.py` 的产物）。

    没有库文件时返回 None，整条流水线行为不变（检索是**可选增强**，不是前置条件）。
    路径优先级：显式参数 > 环境变量 `KG_PATTERN_LIB` > `output/pattern_library.json`。
    """
    try:
        import pattern_library as PL
    except Exception:  # noqa: BLE001
        return None
    p = path or os.environ.get("KG_PATTERN_LIB") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "output", "pattern_library.json")
    if _PATTERN_LIB["lib"] is not None and _PATTERN_LIB["path"] == p:
        return _PATTERN_LIB["lib"]
    lib = None
    if os.path.isfile(p):
        try:
            lib = PL.PatternLibrary.load(p)
        except Exception:  # noqa: BLE001
            lib = None
    _PATTERN_LIB.update({"path": p, "lib": lib})
    return lib


def _pair_series_from_kg(kg, frames: Sequence[int], pair: Tuple[Any, Any]) -> List[Dict[str, Any]]:
    """把冲突对在 KG 里的逐帧事实还原成 `(a_req, ttc, gap, level)` 序列（检索描述子用）。"""
    want = {str(pair[0]), str(pair[1])}
    rows: List[Dict[str, Any]] = []
    for f in frames:
        try:
            g = kg.build_frame(int(f))
        except Exception:  # noqa: BLE001
            continue
        for e in (g.get("conflict_edges") or []):
            if {str(e["a"]), str(e["b"])} == want:
                rows.append({"frame": int(f), "a_req": e.get("a_req"),
                             "ttc": e.get("ttc"), "gap": e.get("gap"),
                             "level": e.get("level")})
                break
    return rows


def analyze_source(source: PoseSource, pair: Optional[Tuple[Any, Any]] = None,
                   frames: Optional[Sequence[int]] = None, beta: float = 1.0,
                   observer_key: Any = None, with_facts: bool = False,
                   with_gnn: bool = True, lane_map: Any = None,
                   with_retrieval: bool = True) -> Dict[str, Any]:
    frames = [int(f) for f in (frames if frames is not None else source.frames())]
    fc = source.first_contact()
    if not source.has_collision():
        pair = None
    pre = [f for f in frames if fc is None or f < int(fc)]
    kg = SceneKG(source, frames=pre, observer_key=observer_key, collision_pair=pair,
                 lane_map=lane_map)
    snaps = kg.snapshots(pre)
    lrp_gt = None
    forecasts: List[Dict[str, Any]] = []
    if pair is not None:
        lrp_gt = gt_lrp(source, pair, frames)
        forecasts = forecast_trace(source, pair, pre, beta=beta)
    events = mutation_series(snaps, forecasts)
    events = annotate_leads(events, None if lrp_gt is None else lrp_gt["lrp"])
    # 相关性：事件必须落在碰撞对 / 其拓扑事件上；否则只是观察者之间的噪声
    pair_set = set(pair) if pair else set()
    for e in events:
        edge = set(e.get("edge") or [])
        e["relevant"] = bool(
            (pair_set and pair_set & edge)
            or e.get("type") in ("component_merge", "component_split", "chain_emerges",
                                 "resid_jump", "phi_jump")
        )
    out: Dict[str, Any] = {
        "pair": list(pair) if pair else None,
        "gt": lrp_gt,
        "kg_summary": kg.summary(),
        "events": events,
        "event_summary": event_summary(events),
        "forecast": forecasts,
        "frames": frames,
        "fps": source.fps,
    }
    if with_facts:
        out["facts"] = [f for fr in pre for f in kg.facts(fr)]
    # 学习型图模型：对每个预报帧输出 P(LRP - t <= H)
    gnn_metrics = {}
    if with_gnn and forecasts:
        try:
            from graph_model import model_metrics, predict_graph
            for row in forecasts:
                g = kg.build_frame(int(row["frame"]))
                row["gnn_p"] = predict_graph(g, pair, int(row["frame"]))
            gnn_metrics = model_metrics()
            probs = [(r["frame"], r["gnn_p"]) for r in forecasts if r.get("gnn_p") is not None]
            if probs:
                fmax, pmax = max(probs, key=lambda x: x[1])
                out["gnn_summary"] = {"max_p": float(pmax), "frame_at_max": int(fmax),
                                      "metrics": gnn_metrics, "H": 3}
        except Exception as exc:  # noqa: BLE001
            out["gnn_error"] = repr(exc)
    # 原型检索（I9 / 框架图"原型检索校正"）：τ̂ = F(τ_phys, E_indep, R_ret) 的第三项
    retrieved = None
    retrieval_info: Dict[str, Any] = {"available": False, "used": False}
    if with_retrieval and pair is not None:
        lib = pattern_library()
        if lib is not None and len(lib):
            try:
                import pattern_library as PL
                ser = _pair_series_from_kg(kg, pre, tuple(pair))
                if ser:
                    hits = lib.query(PL.scene_key_from_series(ser), k=int(8))
                    retrieved = PL.retrieved_prior(hits)
                    retrieval_info = {
                        "available": True, "used": retrieved is not None,
                        "n": len(hits),
                        "mean_sim": None if retrieved is None else round(retrieved["mean_sim"], 4),
                        "t_lrp_p50": None if retrieved is None else retrieved["t_lrp_p50"],
                        "n_library": len(lib),
                    }
            except Exception as exc:  # noqa: BLE001
                retrieval_info = {"available": False, "used": False, "error": repr(exc)}
    out["retrieval"] = retrieval_info

    if lrp_gt is not None and lrp_gt["lrp"] is not None:
        lrp = int(lrp_gt["lrp"])
        by_lead = {}
        for k in range(0, 8):
            t = lrp - k
            row = next((x for x in forecasts if x["frame"] == t), None)
            if row is None:
                continue
            by_lead[str(k)] = {
                "t": t,
                "err_p50": None if (row.get("t_lrp_p50") is None or row.get("abstain"))
                           else row["t_lrp_p50"] - lrp,
                "p10": row.get("t_lrp_p10"), "p90": row.get("t_lrp_p90"),
                "abstain": row.get("abstain"),
                "confidence": row.get("confidence"),
            }
        out["lrp_eval"] = by_lead
        out["lrp"] = lrp
        out["lrp_fused"] = fuse_lrp(
            next((x for x in forecasts if x["frame"] == lrp), {}), events, lrp,
            retrieved=retrieved)
        usable = None
        k = 0
        while True:
            row = next((x for x in forecasts if x["frame"] == lrp - k), None)
            if (row is None or row.get("t_lrp_p50") is None or row.get("abstain")
                    or abs(row["t_lrp_p50"] - lrp) > 1.0):
                break
            usable = k
            k += 1
        out["usable_lead"] = usable
        indep_frames = {e["frame"] for e in events
                        if e.get("independent") and e.get("relevant", True)}
        out["independent_coverage"] = float(len(indep_frames)) / max(1, len(pre))
    return out


def analyze_instance(inst: Dict[str, Any], beta: float = 1.0,
                     with_facts: bool = False, with_gnn: bool = True,
                     with_map: bool = False, with_retrieval: bool = True) -> Dict[str, Any]:
    src = DictSource(inst)
    pair = infer_pair_from_instance(inst)
    lane_map = None
    if with_map:
        try:
            from lane_map import get_lane_map
            sp = (inst.get("meta") or {}).get("scene_path")
            if sp:
                lane_map = get_lane_map(sp)
        except Exception:  # noqa: BLE001
            lane_map = None
    return analyze_source(src, pair=pair, beta=beta, with_facts=with_facts,
                          with_gnn=with_gnn, lane_map=lane_map,
                          with_retrieval=with_retrieval)


# --------------------------------------------------------------------------- 反事实规避
def _brake_rollout(source: PoseSource, key: Any, t0: int, frames: Sequence[int],
                   decel: float = 8.0, reaction: float = 0.2) -> Dict[int, Any]:
    s0 = state_of(source, key, t0)
    if s0 is None:
        return {}
    pos = s0.pos.copy()
    speed = float(np.linalg.norm(s0.vel))
    direction = (s0.vel / speed) if speed > 1e-6 else s0.fwd
    out = {int(t0): (pos.copy(), s0.fwd, s0.lat, s0.hl, s0.hw)}
    t = t0
    for f in frames:
        f = int(f)
        if f <= t0:
            continue
        for _ in range(max(1, f - t)):
            t += 1
            if (t - t0) / source.fps <= reaction:
                pos = pos + s0.vel / source.fps
            else:
                speed = max(0.0, speed - decel / source.fps)
                pos = pos + direction * speed / source.fps
        out[f] = (pos.copy(), s0.fwd, s0.lat, s0.hl, s0.hw)
    return out


def _sat_pose(pa, fa, la, hl, hw, pb, fb, lb, hl2, hw2) -> bool:
    d = pb - pa
    for axis in (fa, la, fb, lb):
        ra = abs(float(np.dot(axis, fa))) * hl + abs(float(np.dot(axis, la))) * hw
        rb = abs(float(np.dot(axis, fb))) * hl2 + abs(float(np.dot(axis, lb))) * hw2
        if abs(float(np.dot(d, axis))) > ra + rb:
            return False
    return True


def closed_loop(source: PoseSource, pair: Tuple[Any, Any], frames: Sequence[int],
                policy: str = "p10", lead_trigger: int = 3, decel: float = 8.0,
                reaction: float = 0.2,
                forecasts: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """在预测的 LRP 上触发最大制动，反事实回放是否避免接触。"""
    frames = [int(f) for f in frames]
    fc = source.first_contact()
    lrp_info = gt_lrp(source, pair, frames)
    lrp = lrp_info["lrp"]
    responder = lrp_info.get("responder") or pair[1]
    other = pair[0] if responder == pair[1] else pair[1]
    trigger = None
    if lrp is not None:
        if forecasts is None:
            pre = [f for f in frames if f < (fc if fc is not None else frames[-1] + 1)]
            forecasts = forecast_trace(source, pair, pre)
        # 执行器越慢，动作点必须越早：AP = LRP - (t_actuator - t_r_nominal)
        act_margin = max(0.0, float(reaction) - 0.7) * float(source.fps)
        for row in forecasts:
            t = int(row["frame"])
            base = row.get("t_lrp_p10") if policy.startswith("p10") else row.get("t_lrp_p50")
            if base is None or row.get("abstain"):
                continue
            tgt = base - (act_margin if policy == "p10_act" else 0.0)
            if tgt - t <= lead_trigger and tgt > t:
                trigger = t
                break
        if trigger is None:
            trigger = int(lrp)
    if trigger is None:
        return {"avoided": None, "trigger": None, "lrp": lrp, "responder": responder,
                "reason": "no_lrp"}
    sim_frames = [f for f in frames if f >= trigger]
    braked = _brake_rollout(source, responder, int(trigger), sim_frames,
                            decel=decel, reaction=reaction)
    hit = None
    min_gap = None
    for f in sim_frames:
        if f not in braked:
            continue
        so = state_of(source, other, f)
        if so is None:
            continue
        pa, fa, la, hl, hw = braked[f]
        ok = not _sat_pose(pa, fa, la, hl, hw, so.pos, so.fwd, so.lat, so.hl, so.hw)
        d = float(np.linalg.norm(so.pos - pa))
        min_gap = d if min_gap is None else min(min_gap, d)
        if not ok:
            hit = f
            break
    return {"avoided": hit is None, "trigger": int(trigger), "lrp": lrp,
            "responder": str(responder), "first_contact_after_trigger": hit,
            "min_center_distance_m": min_gap, "policy": policy,
            "lead_trigger_frames": lead_trigger, "reaction_s": reaction,
            "decel_mps2": decel, "trigger_lead": (None if lrp is None else int(lrp) - int(trigger)),
            "actuator_margin_frames": float(max(0.0, float(reaction) - 0.7) * float(source.fps))}


def closed_loop_controller(inst: Dict[str, Any], prediction: str = "cv",
                           action: str = "auto") -> Dict[str, Any]:
    """真闭环：把扩展轨迹灌进 TrackManager，调用 evasion_control 的滚动时域控制器。

    与 `closed_loop`（固定他车轨迹 + 最大制动回放）的区别：
      * 控制器逐帧重算动作（制动/转向/组合），带执行器延迟与 jerk 限制；
      * 用 `phase_zones` 的同一套判据，避免"判据说不可避、控制却避开"的自相矛盾；
      * 会改写 tm 轨迹，因此每条样本用独立 TrackManager。
    """
    try:
        import sys as _sys
        _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if _root not in _sys.path:
            _sys.path.insert(0, _root)
        import light_scene as L
        import evasion_control as EC
        from lrp_forecast import DictSource, gt_lrp
    except Exception as exc:  # noqa: BLE001
        return {"success": False, "detail": f"import: {exc}"}
    sp = (inst.get("meta") or {}).get("scene_path")
    if not sp:
        return {"success": False, "detail": "no scene_path"}
    pair = infer_pair_from_instance(inst)
    if pair is None:
        return {"success": False, "detail": "no collision pair"}
    src = DictSource(inst)
    gt = gt_lrp(src, pair, src.frames())
    if gt.get("lrp") is None or gt.get("responder") is None:
        return {"success": False, "detail": "no lrp/responder"}
    tid = {}
    for _i, a in enumerate(inst.get("actors") or []):
        k = a.get("key")
        if k is None:
            continue
        t = a.get("track_id")
        # 合成参与者可能没有 track_id；给一个不冲突的临时 id（TrackManager 可新建轨迹）
        tid[k] = int(t) if t is not None else int(200000 + _i)
    resp = gt["responder"]
    other = pair[0] if resp == pair[1] else pair[1]
    if resp not in tid or other not in tid:
        return {"success": False, "detail": "responder track missing"}
    pre = [f for f in src.frames() if f < int(gt.get("first_contact") or 10 ** 9)]
    # 用预测的 p10 动作点触发（与 closed_loop 的 policy 对齐），而不是从 f0 就开始控制
    trigger = None
    try:
        fcst = forecast_trace(src, pair, pre)
        for row in fcst:
            t = int(row["frame"])
            tgt = row.get("t_lrp_p10")
            if tgt is None or row.get("abstain"):
                continue
            if tgt - t <= 3 and tgt > t:
                trigger = t
                break
    except Exception:  # noqa: BLE001
        trigger = None
    if trigger is None:
        trigger = int(gt["lrp"])
    frames = [f for f in pre if f >= trigger]
    try:
        tm, _renderer = L.load_track_manager(sp, fps=float(src.fps or 10.0))
        for a in inst.get("actors") or []:
            k = a.get("key")
            if k not in tid:
                continue
            poses = [(int(fr["frame"]), np.asarray(fr["pose"], dtype=np.float32))
                     for fr in a.get("frames") or []]
            tm.set_track_trajectory(tid[k], poses)
        res = EC.apply_closed_loop(tm, tid[resp], [tid[other]], frames,
                                   fps=float(src.fps or 10.0), prediction=prediction,
                                   action=action)
    except Exception as exc:  # noqa: BLE001
        return {"success": False, "detail": repr(exc)}
    metrics = res.get("metrics") or {}
    trace = metrics.get("trace") or res.get("trace") or []
    max_decel = None
    try:
        accs = [abs(float(x.get("a") or 0)) for x in trace if x.get("a") is not None]
        max_decel = max(accs) if accs else None
    except Exception:  # noqa: BLE001
        pass
    return {"success": True, "policy": "controller", "prediction": prediction,
            "lrp": gt["lrp"], "responder": str(resp),
            "avoided": bool(res.get("avoided")),
            "action": res.get("action"), "before_zone": res.get("before_zone"),
            "after_zone": res.get("after_zone"),
            "before_collides": res.get("before_collides"),
            "after_collides": res.get("after_collides"),
            "trace_n": len(trace), "max_decel_mps2": max_decel,
            "trigger": int(trigger), "trigger_lead": int(gt["lrp"]) - int(trigger),
            "min_center_distance_m": res.get("min_center_distance_m")}


# --------------------------------------------------------------------------- 数据集评测
def evaluate_dataset(root: str, limit: int = 0, beta: float = 1.0,
                     closed_loop_eval: bool = True) -> Dict[str, Any]:
    dirs = sorted(d for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(d))
    if limit:
        dirs = dirs[:limit]
    rows = []
    for d in dirs:
        p = os.path.join(d, "instance.json")
        if not os.path.exists(p):
            continue
        try:
            inst = json.load(open(p))
            src = DictSource(inst)
            r = analyze_instance(inst, beta=beta, with_gnn=False)
        except Exception as exc:  # noqa: BLE001
            rows.append({"sample": os.path.basename(d), "error": repr(exc)})
            continue
        rec = {"sample": os.path.basename(d), "panel": (inst.get("meta") or {}).get("panel_type"),
               "channel": (inst.get("meta") or {}).get("channel"),
               "collision": src.has_collision(), "lrp": r.get("lrp"),
               "usable_lead": r.get("usable_lead")}
        for k in (0, 1, 2, 3, 4, 5):
            v = (r.get("lrp_eval") or {}).get(str(k))
            if v and v.get("err_p50") is not None:
                rec[f"err_k{k}"] = v["err_p50"]
        if closed_loop_eval and r.get("pair") and src.has_collision():
            try:
                rec["closed_loop_p10"] = closed_loop(src, tuple(r["pair"]), src.frames(), "p10",
                                                     forecasts=r.get("forecast"))
                rec["closed_loop_p50"] = closed_loop(src, tuple(r["pair"]), src.frames(), "p50",
                                                     forecasts=r.get("forecast"))
            except Exception as exc:  # noqa: BLE001
                rec["closed_loop_error"] = repr(exc)
        ev = r.get("events") or []
        rec["independent_events"] = sum(1 for e in ev if e.get("independent"))
        rec["independent_before_lrp"] = sum(1 for e in ev if e.get("independent") and (e.get("lead") or 0) > 0)
        rows.append(rec)
    def _vals(key):
        return [x[key] for x in rows if x.get(key) is not None]
    summary = {
        "root": root, "n": len(rows), "n_collision": sum(1 for x in rows if x.get("collision")),
        "n_lrp": sum(1 for x in rows if x.get("lrp") is not None),
        "usable_lead": {"n": len(_vals("usable_lead")),
                        "median": float(np.median(_vals("usable_lead"))) if _vals("usable_lead") else None},
        "err_median": {f"k{k}": (float(np.median([abs(v) for v in _vals(f"err_k{k}")]))
                                 if _vals(f"err_k{k}") else None) for k in (0, 1, 2, 3, 4, 5)},
        "closed_loop": {
            "p10_n": len([x for x in rows if (x.get("closed_loop_p10") or {}).get("avoided") is not None]),
            "p10_avoided": sum(1 for x in rows if (x.get("closed_loop_p10") or {}).get("avoided") is True),
            "p50_avoided": sum(1 for x in rows if (x.get("closed_loop_p50") or {}).get("avoided") is True),
        },
        "independent_event_rate": float(np.mean([x.get("independent_before_lrp", 0) > 0
                                                 for x in rows])) if rows else 0.0,
    }
    return {"summary": summary, "rows": rows}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="")
    ap.add_argument("--root", default="")
    ap.add_argument("--out", default="tmp/kg_pipeline_eval.json")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--no-closed-loop", action="store_true")
    args = ap.parse_args()
    if args.instance:
        inst = json.load(open(args.instance))
        r = analyze_instance(inst, beta=args.beta)
        print(json.dumps({k: v for k, v in r.items() if k not in ("forecast", "events")},
                         ensure_ascii=False, indent=1)[:4000])
        print("events:", len(r.get("events") or []))
    if args.root:
        ev = evaluate_dataset(args.root, limit=args.limit, beta=args.beta,
                              closed_loop_eval=not args.no_closed_loop)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(ev, open(args.out, "w"), ensure_ascii=False, indent=1)
        print(json.dumps(ev["summary"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
