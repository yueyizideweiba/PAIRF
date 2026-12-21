# -*- coding: utf-8 -*-
"""逐帧时序 KG（Stage 5）：实体 / 关系 / 属性，全部带来源帧与 provenance。

与旧 `scene_kg` 的关系：旧模块从 `PoseSource` 出图、边用旧 p_hit0/p_c/κ；
这里从统一 `SceneWindow/OnlineContext` 出图，边属性携带**新求解结果**
（A_c/A_e/LRP/预测误差），但只作为"事实"，**不在这里判相态**。

在线约束：`build_snapshot` 只读 `online_context()`；`assert_online` 拒绝任何
`frame > now` 的事实（未来事件哨兵）。
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

KG_SCHEMA = "temporal-kg/1.0.0"
ENTITY_TYPES = ("participant", "lane", "occluder", "region")


class FutureLeakError(ValueError):
    """在线 KG 试图读取未来帧。"""


def _hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     default=str).encode("utf-8")).hexdigest()[:16]


def _lrp_tables(lrp):
    """把 LRP 证据归一成 {(a,b): earliest_s}。

    支持两种输入：
      * int/float：旧接口（单帧号，全部参与者共享）；
      * dict：`physical_lrp.compute()` 的输出，含 `pairs:[{pair:[ego,pid], earliest_s}]`。
    没有越界（earliest_s=None）的 pair 不进表，避免把"没越界"写成 0。
    """
    if lrp is None:
        return {}, None
    if isinstance(lrp, (int, float)) and not isinstance(lrp, bool):
        return {}, float(lrp)
    out = {}
    for row in (lrp.get("pairs") or []) if isinstance(lrp, dict) else []:
        pair = row.get("pair") or []
        if len(pair) != 2:
            continue
        try:
            a, b = int(pair[0]), int(pair[1])
        except Exception:  # noqa: BLE001
            continue
        t = row.get("earliest_s")
        if t is None:
            continue
        out[(a, b) if a <= b else (b, a)] = float(t)
    glob = lrp.get("earliest_s") if isinstance(lrp, dict) else None
    return out, (None if glob is None else float(glob))


def _ctx_of(win_or_ctx):
    if hasattr(win_or_ctx, "online_context") and callable(win_or_ctx.online_context):
        return win_or_ctx.online_context()
    return win_or_ctx


def _relation(a, b) -> str:
    """相对关系（前/后/侧向/对向），只用当前帧运动学。"""
    dx = b.position[0] - a.position[0]
    dz = b.position[1] - a.position[1]
    fx, fz = math.sin(a.yaw), math.cos(a.yaw)
    along = dx * fx + dz * fz
    lateral = dx * math.cos(a.yaw) - dz * math.sin(a.yaw)
    if abs(along) >= abs(lateral):
        return "front" if along > 0 else "rear"
    return "left" if lateral > 0 else "right"


def build_snapshot(win_or_ctx, prediction: Optional[Dict[int, Any]] = None,
                   solver_result: Any = None, lrp: Optional[Any] = None,
                   pred_error: Optional[Dict[str, Any]] = None,
                   max_pair_distance_m: float = 40.0) -> Dict[str, Any]:
    """一帧 KG 快照（实体/关系/属性/facts/provenance）。

    图的边不止"冲突"：`in_lane`、`occludes` 也进 `snap["edges"]`（用 `kind` 区分），
    冲突边再带 `level/a_req/p_hit0/a_c/a_e/kappa/lrp_s/pred_error`；
    `facts` 保留同样的三元组，供只读事实的旧调用方使用。
    """
    ctx = _ctx_of(win_or_ctx)
    if hasattr(ctx, "future_ground_truth"):
        raise FutureLeakError("在线 KG 不接受带 future_ground_truth 的上下文")
    frame = int(ctx.frame)
    ts = frame / max(1e-9, float(ctx.fps))
    lrp_map, lrp_global = _lrp_tables(lrp)
    # 预测误差统一成 {str(pid): float}，节点和边都按同一套键查。
    pe_map: Dict[str, float] = {}
    for _k, _v in (pred_error or {}).items():
        if isinstance(_v, (int, float)):
            try:
                pe_map[str(int(_k))] = float(_v)
            except Exception:  # noqa: BLE001
                continue
    nodes: Dict[str, Dict[str, Any]] = {}
    for tid, tr in ctx.tracks.items():
        st = tr.get(frame)
        if st is None:
            continue
        nodes[str(int(tid))] = {
            "key": str(int(tid)), "type": "participant", "cls": str(st.cls),
            "pos": [float(st.position[0]), float(st.position[1])],
            "vel": [float(st.velocity[0]), float(st.velocity[1])],
            "yaw": float(st.yaw), "dims": [float(x) for x in st.dimensions],
            "lane_id": getattr(st, "lane_id", None),
            "is_ego": bool(int(tid) == int(ctx.ego_id)),
            "source_frame": frame, "timestamp": ts,
            "provenance": {"dataset": ctx.dataset, "recording_id": int(ctx.recording_id)},
        }
    # 车道实体（无地图时明确缺失，不编造）
    lanes = list(getattr(ctx.map, "lanes", []) or [])
    lane_source = getattr(ctx.map, "status", "unavailable")
    for i, ln in enumerate(lanes[:64]):
        if not isinstance(ln, dict):
            ln = {"lane_id": ln}
        node_key = "lane:%s" % (ln.get("lane_id", i),)
        nodes[node_key] = {"key": node_key, "type": "lane", "lane_id": ln.get("lane_id", i),
                           "source_frame": frame, "timestamp": ts,
                           "provenance": {"status": lane_source}}
    # 没有车道几何时，至少用 highD.laneId / exiD.laneletId 建“车道实体 + in_lane”关系；
    # 这不等于有车道中心线地图，但能让 KG 的 in_lane 事实可用。
    track_lanes = sorted({str(n["lane_id"]) for n in nodes.values()
                          if n.get("type") == "participant" and n.get("lane_id")})
    for lid in track_lanes:
        node_key = "lane:%s" % lid
        if node_key not in nodes:
            nodes[node_key] = {"key": node_key, "type": "lane", "lane_id": lid,
                               "source_frame": frame, "timestamp": ts,
                               "provenance": {"status": "track_lane_id",
                                              "note": "来自轨迹字段，无中心线几何"}}
    if track_lanes and not lanes:
        lane_source = "track_lane_id"
    # 遮挡物/幽灵来源实体
    occ = ctx.occlusion
    for tid, fv in (occ.first_visible or {}).items():
        node_key = "occ:fv:%s" % int(tid)
        nodes[node_key] = {"key": node_key, "type": "occluder",
                           "hidden_track": int(tid), "first_visible_frame": int(fv),
                           "source_frame": frame, "timestamp": ts,
                           "provenance": {"status": occ.status}}
    for gi, g in enumerate(occ.geometry or []):
        node_key = "occ:geo:%s" % (g.get("occluder_id", gi),)
        nodes[node_key] = {"key": node_key, "type": "occluder",
                           "occluder_id": g.get("occluder_id", gi),
                           "source_frame": frame, "timestamp": ts,
                           "provenance": {"status": occ.status}}
    # 幽灵区域：每个被遮挡车道格一个 region 节点（01 交互图里的"幽灵区域"），
    # 位置由 ego + bearing/distance 还原；同一 source_id 跨帧稳定，便于 T3 差分。
    ego_st = (ctx.tracks.get(int(ctx.ego_id)) or {}).get(frame)
    region_of_occluder: Dict[int, List[str]] = {}
    for gi, g in enumerate(occ.geometry or []):
        src = str(g.get("source_id") or ("geo:%d" % gi))
        rkey = "region:%s" % src
        lid = src.split("geo:lane:", 1)[1] if src.startswith("geo:lane:") else None
        pos = None
        if ego_st is not None:
            b = math.radians(float(g.get("bearing_deg") or 0.0))
            d = float(g.get("distance_m") or 0.0)
            pos = [round(float(ego_st.position[0]) + d * math.sin(b), 3),
                   round(float(ego_st.position[1]) + d * math.cos(b), 3)]
        nodes[rkey] = {"key": rkey, "type": "region", "role": "ghost_region",
                       "lane_id": lid, "pos": pos,
                       "occluder_id": g.get("occluder_id"),
                       "lane_prior": g.get("lane_prior"),
                       "class_prior": g.get("class_prior"),
                       "t_occluded_s": g.get("t_occluded_s"),
                       "source_frame": frame, "timestamp": ts,
                       "provenance": {"status": occ.status, "rule": g.get("note")}}
        if lid:
            lk = "lane:%s" % lid
            if lk not in nodes:
                nodes[lk] = {"key": lk, "type": "lane", "lane_id": lid,
                             "source_frame": frame, "timestamp": ts,
                             "provenance": {"status": "occlusion_cell_lane"}}
        if g.get("occluder_id") is not None:
            region_of_occluder.setdefault(int(g["occluder_id"]), []).append(rkey)
    # 关系边：冲突（预测可达）+ in_lane + occludes
    edges: Dict[Tuple[str, str], Dict[str, Any]] = {}
    keys = [k for k, n in nodes.items() if n["type"] == "participant"]
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            na, nb = nodes[a], nodes[b]
            dist = math.hypot(nb["pos"][0] - na["pos"][0], nb["pos"][1] - na["pos"][1])
            if dist > float(max_pair_distance_m):
                continue
            k = (a, b) if a <= b else (b, a)
            sem = _pair_semantics(na, nb)
            e = {"a": a, "b": b, "type": "conflict", "kind": "conflict",
                 "relation": sem["relation"],
                 "direction": sem["direction"], "lane_band": sem["lane_band"],
                 "along_m": sem["along_m"], "lateral_m": sem["lateral_m"],
                 "lat_clear_m": sem["lat_clear_m"],
                 "distance_m": round(dist, 3),
                 "source_frame": frame, "timestamp": ts,
                 "provenance": {"source": "geometry+prediction" if prediction else "geometry"}}
            reach = _pred_reachability(prediction, na, nb)
            if reach is not None:
                e.update(reach)
            edges[k] = e
    # 边自身的相态：由**该对**的预测面间距与接近速度决定，而不是借用两端
    # 参与者各自当 ego 时的风险。旧口径用 max(p_hit0(a), p_hit0(b))，于是稠密
    # 车流里几乎每条边都不是 safe，T1 只能跟着密度走。这里用同一套制动模型：
    # 预测最小面间距 ≤ d_LRP 即越界。
    import math as _m
    for e in edges.values():
        g = e.get("pred_min_gap_m")
        if g is None:
            continue
        v = float(e.get("pred_closing_mps") or 0.0)
        d_lrp = v * 0.3 + v * v / (2.0 * 6.0)
        if g <= max(0.5, d_lrp):
            e["level"] = "danger"
        elif g <= 6.0:
            e["level"] = "warn"
        else:
            e["level"] = "safe"
        e["level_source"] = "predicted_boundary"
        e["d_lrp_m"] = round(d_lrp, 3)
    facts: List[Dict[str, Any]] = []
    for k, e in edges.items():
        facts.append({"s": e["a"], "r": "conflicts_with", "o": e["b"],
                      "source_frame": frame, "timestamp": ts, "attrs": dict(e)})
    # 车道关系（最近车道，若地图可用）
    if lanes:
        try:
            import waymo_map as _WM  # 可选
            lm = _WM.MapLines(getattr(ctx.map, "source", None))
        except Exception:  # noqa: BLE001
            lm = None
        for key in keys:
            st = (ctx.tracks.get(int(key)) or {}).get(frame)
            if st is None or lm is None:
                continue
            try:
                near = lm.nearest(np.array([st.position[0], 0.0, st.position[1]]))
            except Exception:  # noqa: BLE001
                near = None
            if not near:
                continue
            nodes[key]["lane_id"] = near["lane_id"]
            facts.append({"s": key, "r": "in_lane", "o": "lane:%s" % near["lane_id"],
                          "source_frame": frame, "timestamp": ts,
                          "attrs": {"lateral_m": near.get("lateral_m")}})
    have_in_lane = {f["s"] for f in facts if f.get("r") == "in_lane"}
    for key in keys:
        lid = nodes[key].get("lane_id")
        if lid and key not in have_in_lane:
            facts.append({"s": key, "r": "in_lane", "o": "lane:%s" % lid,
                          "source_frame": frame, "timestamp": ts,
                          "attrs": {"source": "track_lane_id"}})
    for tid, fv in (occ.first_visible or {}).items():
        src = "occ:fv:%s" % int(tid)
        if src in nodes and str(int(tid)) in nodes:
            facts.append({"s": src, "r": "occludes", "o": str(int(tid)),
                          "source_frame": frame, "timestamp": ts,
                          "attrs": {"first_visible_frame": int(fv)}})
    # region 关系：遮挡物 → 区域（occludes）、区域 → 车道（in_lane）
    for oid, rkeys in sorted(region_of_occluder.items()):
        okey = "occ:geo:%s" % oid
        if okey not in nodes and str(oid) in nodes:
            okey = str(oid)
        for rkey in rkeys:
            if okey in nodes:
                facts.append({"s": okey, "r": "occludes", "o": rkey,
                              "source_frame": frame, "timestamp": ts,
                              "attrs": {"source": "geometry_region",
                                        "occluder_id": oid}})
            lid = nodes[rkey].get("lane_id")
            if lid and ("lane:%s" % lid) in nodes:
                facts.append({"s": rkey, "r": "in_lane", "o": "lane:%s" % lid,
                              "source_frame": frame, "timestamp": ts,
                              "attrs": {"source": "occlusion_cell",
                                        "lane_prior": nodes[rkey].get("lane_prior")}})
    # 把 in_lane / occludes 提升为正式边：与冲突边同表，但用 kind 区分（键带类型，
    # 避免同一对节点既冲突又在同一车道时互相覆盖）。
    for f in facts:
        rel = f.get("r")
        if rel not in ("in_lane", "occludes"):
            continue
        a, b = f["s"], f["o"]
        edges[(a, b, rel)] = {"a": a, "b": b, "type": rel, "kind": rel,
                              "level": "safe",
                              "source_frame": frame, "timestamp": ts,
                              "provenance": dict(f.get("attrs") or {})}
    # 节点属性：轨迹分布/可避度/LRP/预测误差（来自主链路，只作事实）
    if prediction:
        for pid, batch in prediction.items():
            node = nodes.get(str(int(pid)))
            if node is None:
                continue
            node["mode_probs"] = [float(m.prob) for m in batch.modes]
            node["mode_posterior"] = list(node["mode_probs"])
            node["p_unknown"] = float(batch.p_unknown)
            node["checkpoint_id"] = getattr(batch, "checkpoint_id", None)
    if solver_result is not None:
        for pid in getattr(solver_result, "per_participant", {}) or {}:
            node = nodes.get(str(int(pid)))
            if node is not None:
                node["p_hit"] = float(solver_result.per_participant[int(pid)])
        ego = nodes.get(str(int(getattr(solver_result, "ego_id", ctx.ego_id))))
        if ego is not None:
            ego["a_c"] = float(solver_result.a_c)
            ego["a_e"] = float(solver_result.a_e)
            ego["p_hit0"] = float(solver_result.p_hit0)
            ego["phase_hint"] = str(solver_result.phase)   # 只作属性，不参与判相态
        # 冲突边属性：a_req 来自相对运动学；p_hit0/p_c 来自 pair_diagnostics。
        # 没有 pair 诊断的边明确标 unavailable，不编造概率。
        diag = ((getattr(solver_result, "diagnostics", {}) or {})
                .get("pair_diagnostics") or {})
        for e in edges.values():
            if e.get("kind", "conflict") != "conflict":
                continue
            na, nb = nodes.get(e["a"], {}), nodes.get(e["b"], {})
            va = na.get("vel") or [0.0, 0.0]
            vb = nb.get("vel") or [0.0, 0.0]
            dx = (nb.get("pos") or [0, 0])[0] - (na.get("pos") or [0, 0])[0]
            dz = (nb.get("pos") or [0, 0])[1] - (na.get("pos") or [0, 0])[1]
            dist = max(1e-6, math.hypot(dx, dz))
            closing = max(0.0, ((va[0] - vb[0]) * dx + (va[1] - vb[1]) * dz) / dist)
            e["a_req"] = (None if closing <= 1e-6
                          else round(closing * closing / (2.0 * dist), 4))
            pa = diag.get(str(e["a"])) or {}
            pb = diag.get(str(e["b"])) or {}
            if pa or pb:
                e["p_hit0"] = round(max(float(pa.get("p_hit0", 0.0)),
                                        float(pb.get("p_hit0", 0.0))), 6)
                e["p_c"] = e["p_hit0"]
                e["a_c"] = round(min(float(pa.get("a_c", 1.0)),
                                     float(pb.get("a_c", 1.0))), 6)
                e["a_e"] = round(min(float(pa.get("a_e", 1.0)),
                                     float(pb.get("a_e", 1.0))), 6)
            else:
                e["p_hit0"] = None
                e["p_c"] = None
            try:
                from . import kappa as KP
                kv = KP.predict(e, nodes)
                e["kappa"] = round(float(kv), 4) if kv is not None else 1.0
                e["kappa_source"] = ("learned_edge_reliability" if kv is not None
                                     else "prior_1")
            except Exception:  # noqa: BLE001
                e["kappa"] = 1.0
                e["kappa_source"] = "prior_1"
    # 即使没有 solver_result，冲突边也始终有运动学 a_req；概率类属性标 None。
    diag = ((getattr(solver_result, "diagnostics", {}) or {}).get("pair_diagnostics") or {}
            if solver_result is not None else {})
    for e in edges.values():
        if e.get("kind", "conflict") != "conflict":
            continue
        na, nb = nodes.get(e["a"], {}), nodes.get(e["b"], {})
        va = na.get("vel") or [0.0, 0.0]
        vb = nb.get("vel") or [0.0, 0.0]
        dx = (nb.get("pos") or [0, 0])[0] - (na.get("pos") or [0, 0])[0]
        dz = (nb.get("pos") or [0, 0])[1] - (na.get("pos") or [0, 0])[1]
        dist = max(1e-6, math.hypot(dx, dz))
        closing = max(0.0, ((va[0] - vb[0]) * dx + (va[1] - vb[1]) * dz) / dist)
        e["a_req"] = (None if closing <= 1e-6
                      else round(closing * closing / (2.0 * dist), 4))
        pa = diag.get(str(e["a"])) or {}
        pb = diag.get(str(e["b"])) or {}
        if pa or pb:
            e["p_hit0"] = round(max(float(pa.get("p_hit0", 0.0)),
                                    float(pb.get("p_hit0", 0.0))), 6)
            e["p_c"] = e["p_hit0"]
            e["a_c"] = round(min(float(pa.get("a_c", 1.0)),
                                 float(pb.get("a_c", 1.0))), 6)
            e["a_e"] = round(min(float(pa.get("a_e", 1.0)),
                                 float(pb.get("a_e", 1.0))), 6)
        else:
            e["p_hit0"] = None
            e["p_c"] = None
        try:
            from . import kappa as KP
            kv = KP.predict(e, nodes)
            e["kappa"] = round(float(kv), 4) if kv is not None else 1.0
            e["kappa_source"] = "learned_edge_reliability" if kv is not None else "prior_1"
        except Exception:  # noqa: BLE001
            e["kappa"] = 1.0
            e["kappa_source"] = "prior_1"
        # 冲突边的相态分级（图突变 T1 的输入）。有 solver 的 pair 诊断时按
        # 与求解器同一口径（ε、A_c、A_e）分级；没有时退回运动学 a_req 的保守阶梯，
        # 并显式标注来源——不再让 events 层恒拿到 "safe"。
        eps = float(getattr(solver_result, "epsilon", 0.05) or 0.05)
        if e.get("level_source") == "predicted_boundary":
            pass                      # 该对自身的预测边界优先，不借 ego 的风险
        elif e.get("p_hit0") is not None and e.get("a_c") is not None:
            if float(e["p_hit0"]) <= eps + 1e-12:
                e["level"] = "safe"
            elif float(e.get("a_c", 1.0)) >= 1.0 - eps - 1e-12:
                e["level"] = "warn"
            elif float(e.get("a_e", 1.0)) >= 1.0 - eps - 1e-12:
                e["level"] = "danger"
            else:
                e["level"] = "occurrence"
            e["level_source"] = "solver_pair_diagnostics"
        else:
            ar = e.get("a_req")
            cap = 7.75
            try:
                import lrp_forecast as _LF
                cap = float(getattr(_LF, "CAP_BRAKE", cap))
            except Exception:  # noqa: BLE001
                pass
            if ar is None or float(ar) < 1.0:
                e["level"] = "safe"
            elif float(ar) <= 3.0:
                e["level"] = "warn"
            elif float(ar) <= cap:
                e["level"] = "danger"
            else:
                e["level"] = "occurrence"
            e["level_source"] = "kinematic_a_req_proxy"
        # 边级 LRP（物理越界时刻）与预测误差（最近一次兑现的 FDE）：图上的
        # "冲突边=可避度/LRP/预测误差"三项到这里才齐。
        if lrp_map:
            try:
                pa_, pb_ = int(e["a"]), int(e["b"])
                _t = lrp_map.get((pa_, pb_) if pa_ <= pb_ else (pb_, pa_))
            except Exception:  # noqa: BLE001
                _t = None
            if _t is not None:
                e["lrp_s"] = round(float(_t), 3)
        if pe_map:
            _vals = [pe_map[k] for k in (e["a"], e["b"]) if k in pe_map]
            if _vals:
                e["pred_error"] = round(max(_vals), 4)
    if lrp_map:
        for key in keys:
            try:
                pid = int(key)
            except Exception:  # noqa: BLE001
                continue
            vals = [v for (a, b), v in lrp_map.items() if a == pid or b == pid]
            if vals:
                nodes[key]["lrp_s"] = round(min(vals), 3)
                nodes[key]["lrp_source"] = "physical_lrp_pairs"
    elif lrp_global is not None:
        for key in keys:
            nodes[key]["lrp_s"] = round(float(lrp_global), 3)
            nodes[key]["lrp_source"] = "physical_lrp_global"
    if pe_map:
        for pid, err in pe_map.items():
            node = nodes.get(str(pid))
            if node is not None:
                node["pred_error"] = float(err)
                node["pred_error_source"] = "realized_min_fde"
    snap = {"schema_version": KG_SCHEMA, "frame": frame, "timestamp": ts,
            "dataset": ctx.dataset, "recording_id": int(ctx.recording_id),
            "ego_id": int(ctx.ego_id), "nodes": nodes, "edges": edges,
            # T3 的差分集合只放"遮挡物"：region 是由遮挡物+ego 位姿派生的，
            # 把逐格 region 也放进来会让每帧的格子进出都算一次 occlude/reveal，
            # 事件量随密度线性膨胀；遮挡物本身出现/消失才是感知突变。
            "facts": facts, "occlusions": sorted(
                [k for k, n in nodes.items() if n["type"] == "occluder"]),
            "n_facts": len(facts), "lanes_available": bool(lanes or track_lanes),
            "lane_source": lane_source,
            "provenance": {"source": "scene_window", "fps": float(ctx.fps)}}
    snap["snapshot_id"] = _hash({"frame": frame, "nodes": sorted(nodes),
                                 "edges": sorted([list(k) for k in edges]),
                                 "facts": facts})
    return snap


# ---------------------------------------------------------------- 边的语义
# 冲突边不能只说"近"。下面三个量决定这条边是不是一次真正的交互：
#   direction   由两车航向差给出：同向 / 交叉 / 对向；
#   lane_band   由横向净空给出：同车道 / 邻道 / 分离；
#   reachable   由预测轨迹给出：未来 3 s 内两车包围盒是否真的可能重叠。
# 没有这三项时，"同车道前车减速"与"邻道平行行驶"在图上完全同形，事件流只能
# 跟着交通密度走。
LANE_SAME_SLACK_M = 0.30
LANE_ADJ_RANGE_M = 3.20
DIR_SAME_DEG = 30.0
DIR_ONCOMING_DEG = 150.0
REACH_GAP_M = 6.0


def _pair_semantics(na: Dict[str, Any], nb: Dict[str, Any]) -> Dict[str, Any]:
    dx = float(nb["pos"][0]) - float(na["pos"][0])
    dz = float(nb["pos"][1]) - float(na["pos"][1])
    yaw = float(na.get("yaw") or 0.0)
    fx, fz = math.sin(yaw), math.cos(yaw)
    along = dx * fx + dz * fz
    lateral = dx * math.cos(yaw) - dz * math.sin(yaw)
    try:
        wa = 0.5 * float((na.get("dims") or [1.8, 1.5, 4.5])[0])
        wb = 0.5 * float((nb.get("dims") or [1.8, 1.5, 4.5])[0])
    except Exception:  # noqa: BLE001
        wa = wb = 0.9
    lat_clear = abs(lateral) - (wa + wb)
    if lat_clear <= LANE_SAME_SLACK_M:
        band = "same_lane"
    elif lat_clear <= LANE_ADJ_RANGE_M:
        band = "adjacent"
    else:
        band = "separated"
    d = abs(float(na.get("yaw") or 0.0) - float(nb.get("yaw") or 0.0)) % (2.0 * math.pi)
    d = min(d, 2.0 * math.pi - d)
    deg = math.degrees(d)
    if deg <= DIR_SAME_DEG:
        direction = "same"
    elif deg >= DIR_ONCOMING_DEG:
        direction = "oncoming"
    else:
        direction = "crossing"
    if direction == "oncoming":
        relation = "oncoming"
    elif direction == "crossing":
        relation = "crossing"
    elif band == "same_lane":
        # b 在 a 前方 → a 跟随 b；否则 a 领先 b。
        relation = "following" if along > 0 else "leading"
    elif band == "adjacent":
        relation = "adjacent"
    else:
        relation = "separated"
    return {"relation": relation, "direction": direction, "lane_band": band,
            "along_m": round(along, 3), "lateral_m": round(lateral, 3),
            "lat_clear_m": round(lat_clear, 3)}


def _pred_reachability(prediction: Optional[Dict[int, Any]],
                       na: Dict[str, Any], nb: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """预测空间里的可达性：两车包围盒在时域内是否可能横向重叠且纵向接近。

    只在两端都有预测时计算；没有预测返回 None（调用方保持旧口径，不编造）。
    这里与边界门控共用同一套随动坐标面间距，保证"图上说可达"与"边界说越界"
    是同一个几何口径。
    """
    if not prediction:
        return None
    try:
        pa = prediction.get(int(na["key"]))
        pb = prediction.get(int(nb["key"]))
    except Exception:  # noqa: BLE001
        return None
    if pa is None or pb is None or not getattr(pa, "modes", None) or not getattr(pb, "modes", None):
        return None
    try:
        from ..outputs.physical_lrp import _lane_gap_series
    except Exception:  # noqa: BLE001
        return None
    dims_a = na.get("dims") or [1.8, 1.5, 4.5]
    dims_b = nb.get("dims") or [1.8, 1.5, 4.5]
    best, best_t, best_v = float("inf"), None, 0.0
    for me in pa.modes:
        for mo in pb.modes:
            if len(me.xy) != len(mo.xy):
                continue
            gaps, _, _ahead = _lane_gap_series(me, mo, float(dims_a[0]), float(dims_b[0]),
                                               float(dims_a[2]), float(dims_b[2]))
            g0 = next((g for g, a in zip(gaps, _ahead) if math.isfinite(g) and a), None)
            for t, (g, a) in enumerate(zip(gaps, _ahead)):
                if not a:
                    continue
                if g < best:
                    best, best_t = float(g), float(t + 1) * 0.2
                    if g0 is not None and t > 0:
                        # 首段可观测的接近速度，作为该边界的相对速度
                        best_v = max(0.0, (g0 - g) / (0.2 * float(t)))
    if not math.isfinite(best):
        return {"pred_min_gap_m": None, "pred_t_conflict_s": None,
                "pred_closing_mps": None, "reachable": False}
    return {"pred_min_gap_m": round(best, 3), "pred_t_conflict_s": best_t,
            "pred_closing_mps": round(best_v, 3),
            "reachable": bool(best <= REACH_GAP_M)}


def _relation_type(na, nb) -> str:
    dx = nb["pos"][0] - na["pos"][0]
    dz = nb["pos"][1] - na["pos"][1]
    fx, fz = math.sin(na["yaw"]), math.cos(na["yaw"])
    along = dx * fx + dz * fz
    lateral = dx * math.cos(na["yaw"]) - dz * math.sin(na["yaw"])
    if abs(along) >= abs(lateral):
        return "front" if along > 0 else "rear"
    return "left" if lateral > 0 else "right"


def assert_online(snaps: Sequence[Dict[str, Any]], now_frame: int) -> None:
    for s in snaps:
        if int(s.get("frame", -1)) > int(now_frame):
            raise FutureLeakError("快照 frame=%s 晚于 now=%s" % (s.get("frame"), now_frame))
        for f in s.get("facts") or []:
            if int(f.get("source_frame", -1)) > int(now_frame):
                raise FutureLeakError("事实来源帧晚于 now")
