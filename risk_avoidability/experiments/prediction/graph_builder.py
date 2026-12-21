# -*- coding: utf-8 -*-
"""时空交互图构建器（Stage 2）。

节点：历史轨迹（逐帧局部坐标 + 速度 + 朝向 + 尺寸 + 类别 + 可见性）
边：同一帧内参与者两两之间的相对位置/速度/闭合速度/TTC/航向差
批处理：变长节点用 mask；缺帧用 `node_mask=False`（不补零轨迹）
坐标归一化：以 ego 当前位姿为原点、按 ego 朝向旋转、按 `scale_m` 缩放；
             `Normalizer.from_local()` 是唯一反变换入口，随样本一起保存。

**信息边界**：本模块只接收 `OnlineContext`（无 future 字段）。如果传入带
`future_ground_truth` 的对象，`build_graph` 直接抛错。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

CLASSES = ("car", "truck", "ped")
N_NODE = 14
N_NODE_CONTEXT = 20
N_EDGE = 8
GRAPH_VERSION = "interaction-graph/1.0.0"
GRAPH_VERSION_CONTEXT = "interaction-graph-context/1.0.0"


class GraphError(ValueError):
    pass


def _class_code(cls: str) -> int:
    c = str(cls or "").lower()
    if any(k in c for k in ("truck", "bus", "trailer", "van")):
        return 1
    if any(k in c for k in ("ped", "bike", "motor", "cycl")):
        return 2
    return 0


@dataclass
class Normalizer:
    """局部坐标 ⇄ 世界坐标（只做旋转/平移/缩放，保长度语义）。"""
    origin: Tuple[float, float]          # 世界 (x, z)
    yaw: float
    scale_m: float = 10.0

    def to_local(self, xy: np.ndarray) -> np.ndarray:
        p = np.asarray(xy, dtype=np.float64).reshape(-1, 2) - np.asarray(self.origin)
        c, s = math.cos(-self.yaw), math.sin(-self.yaw)
        # 世界 → 局部：先反旋转（-yaw），再缩放
        x = p[:, 0] * c - p[:, 1] * s
        z = p[:, 0] * s + p[:, 1] * c
        return np.stack([x, z], axis=1) / float(self.scale_m)

    def from_local(self, lxy: np.ndarray) -> np.ndarray:
        p = np.asarray(lxy, dtype=np.float64).reshape(-1, 2) * float(self.scale_m)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        x = p[:, 0] * c - p[:, 1] * s
        z = p[:, 0] * s + p[:, 1] * c
        return np.stack([x, z], axis=1) + np.asarray(self.origin)

    def to_dict(self) -> Dict[str, Any]:
        return {"origin": [float(self.origin[0]), float(self.origin[1])],
                "yaw": float(self.yaw), "scale_m": float(self.scale_m),
                "frame": "world_xz"}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Normalizer":
        return cls(origin=(float(d["origin"][0]), float(d["origin"][1])),
                   yaw=float(d["yaw"]), scale_m=float(d.get("scale_m", 10.0)))


@dataclass
class GraphSample:
    node_feat: np.ndarray            # [T, N, F]
    node_mask: np.ndarray            # [T, N] bool
    edge_index: np.ndarray           # [T, 2, E] int64
    edge_feat: np.ndarray            # [T, E, Fe]
    edge_mask: np.ndarray            # [T, E] bool
    ego_index: int
    track_ids: Tuple[int, ...]
    normalizer: Normalizer
    frames: Tuple[int, ...]
    meta: Dict[str, Any] = field(default_factory=dict)

    def check(self) -> None:
        for name in ("node_feat", "node_mask", "edge_index", "edge_feat", "edge_mask"):
            arr = getattr(self, name)
            if not np.all(np.isfinite(arr.astype(np.float64))):
                raise GraphError("%s 含 NaN/Inf" % name)
        if not (0 <= self.ego_index < len(self.track_ids)):
            raise GraphError("ego_index 越界")


def _sorted_tracks(ctx, max_nodes: int) -> List[int]:
    ego = int(ctx.ego_id)
    cur = int(ctx.frame)
    ego_state = (ctx.tracks.get(ego) or {}).get(cur)
    if ego_state is None:
        raise GraphError("ego 在当前帧不可见")
    ex, ez = ego_state.position
    scored = []
    for tid, tr in ctx.tracks.items():
        st = tr.get(cur)
        d = math.hypot(st.position[0] - ex, st.position[1] - ez) if st else 1e9
        scored.append((0 if int(tid) == ego else 1, d, int(tid)))
    scored.sort()
    ids = [t for _, _, t in scored[:max(1, int(max_nodes))]]
    if ego not in ids:
        ids = [ego] + ids[:max(0, int(max_nodes) - 1)]
    return ids


def _edge_feats(sa, sb) -> Tuple[List[float], bool]:
    dx = sb.position[0] - sa.position[0]
    dz = sb.position[1] - sa.position[1]
    dist = math.hypot(dx, dz)
    ux, uz = (dx / dist, dz / dist) if dist > 1e-6 else (0.0, 0.0)
    rvx = sa.velocity[0] - sb.velocity[0]
    rvz = sa.velocity[1] - sb.velocity[1]
    closing = -(rvx * ux + rvz * uz)          # >0 表示在靠近
    ttc = min(20.0, dist / closing) if closing > 0.1 else 20.0
    dy = (sb.yaw - sa.yaw + math.pi) % (2 * math.pi) - math.pi
    same = 1.0 if abs(dy) < math.radians(45) else 0.0
    return [dx / 10.0, dz / 10.0, dist / 20.0, closing / 10.0, ttc / 20.0,
            math.cos(dy), math.sin(dy), same], True


def recommended_scale(ctx, horizon_s: float, min_m: float = 10.0,
                      max_m: float = 250.0) -> float:
    """按 ego 当前速度 × horizon 推荐归一化尺度（训练与推理共用同一规则）。

    固定 scale_m=10 只能表示 11 m/5 s 左右；highD/inD 的 5 s 位移常达 50–150 m。
    这里只使用在线可得的当前速度，不读未来 GT，训练/推理不会出现尺度不一致。
    """
    ego = int(ctx.ego_id)
    st = (ctx.tracks.get(ego) or {}).get(int(ctx.frame))
    speed = math.hypot(float(st.velocity[0]), float(st.velocity[1])) if st else 0.0
    # 停车场景也保留足够量程，避免起步/低速时目标超过 1.0。
    span = max(3.0, speed) * max(0.1, float(horizon_s))
    return float(max(min_m, min(max_m, 1.2 * span)))


CONTEXT_GRAPH_VERSION = "context-graph/1.0.0"


def build_context_graph(ctx, max_lanes: int = 16, max_occluders: int = 16) -> Dict[str, Any]:
    """框架图 01 的**上下文图**：参与者 + 车道 + 遮挡物 + 关系边。

    注意：这不改变 GNN 张量（v6 只见参与者节点）；它是给 KG/可视化/审计用的
    显式上下文图。无地图时 lane 节点为空，并在 `missing` 里写明原因。
    """
    ego = int(ctx.ego_id)
    f = int(ctx.frame)
    nodes: Dict[str, Dict[str, Any]] = {}
    edges: List[Dict[str, Any]] = []
    for tid, tr in ctx.tracks.items():
        st = tr.get(f)
        if st is None:
            continue
        key = str(int(tid))
        nodes[key] = {"key": key, "type": "participant",
                      "pos": [float(st.position[0]), float(st.position[1])],
                      "vel": [float(st.velocity[0]), float(st.velocity[1])],
                      "yaw": float(st.yaw), "cls": str(st.cls),
                      "is_ego": bool(int(tid) == ego),
                      "lane_id": getattr(st, "lane_id", None)}
    lanes = list(getattr(ctx.map, "lanes", []) or [])[:max(1, int(max_lanes))]
    for i, lane in enumerate(lanes):
        lid = str(lane.get("lane_id", i)) if isinstance(lane, dict) else str(lane)
        key = "lane:%s" % lid
        nodes[key] = {"key": key, "type": "lane", "lane_id": lid,
                      "centerline": (lane.get("centerline") if isinstance(lane, dict) else None)}
    # 近似的 lane 拓扑：A 的末端靠近 B 的起点 → lane_successor（仅拓扑候选）
    lane_nodes = [(k, n) for k, n in nodes.items() if n.get("type") == "lane"]
    for ai, (ak, an) in enumerate(lane_nodes):
        ca = an.get("centerline") or []
        if len(ca) < 2:
            continue
        for bk, bn in lane_nodes[ai + 1:]:
            cb = bn.get("centerline") or []
            if len(cb) < 2:
                continue
            d_ab = math.hypot(ca[-1][0] - cb[0][0], ca[-1][1] - cb[0][1])
            d_ba = math.hypot(cb[-1][0] - ca[0][0], cb[-1][1] - ca[0][1])
            if min(d_ab, d_ba) <= 3.0:
                a, b = (ak, bk) if d_ab <= d_ba else (bk, ak)
                edges.append({"a": a, "b": b, "type": "lane_successor",
                              "gap_m": round(min(d_ab, d_ba), 3)})
    for tid, st in list(nodes.items()):
        if st.get("type") != "participant":
            continue
        best = None
        for lk, ln in lane_nodes:
            cl = ln.get("centerline") or []
            if len(cl) < 2:
                continue
            d = min(math.hypot(p[0] - st["pos"][0], p[1] - st["pos"][1]) for p in cl)
            if best is None or d < best[0]:
                best = (d, lk)
        if best is not None:
            st["lane_prior"] = round(math.exp(-0.5 * (best[0] / 1.5) ** 2), 4)
            st["nearest_lane"] = best[1]
            try:
                from .. import lane_prior as LP
                lk, ln = next((k, n) for k, n in lane_nodes if k == best[1])
                cl = ln.get("centerline") or []
                if len(cl) >= 2:
                    p = min(cl, key=lambda q: math.hypot(q[0] - st["pos"][0],
                                                         q[1] - st["pos"][1]))
                    idx = cl.index(p)
                    j = min(len(cl) - 1, idx + 1)
                    lane_yaw = math.atan2(cl[j][1] - cl[idx][1],
                                          cl[j][0] - cl[idx][0])
                    ego_st = (ctx.tracks.get(int(ctx.ego_id)) or {}).get(int(ctx.frame))
                    fv = LP.feature_vector(best[0],
                                           math.atan2(p[0] - st["pos"][0],
                                                      p[1] - st["pos"][1]),
                                           lane_yaw, float(ego_st.yaw) if ego_st else 0.0,
                                           float(ln.get("width_m") or 3.5),
                                           math.hypot(*st["vel"]),
                                           len(nodes))
                    pr = LP.predict(fv)
                    if pr is not None:
                        st["lane_prior"] = round(float(pr), 4)
                        st["lane_prior_source"] = "learned_lane_following"
            except Exception:  # noqa: BLE001
                pass
        if st.get("lane_id") is None:
            continue
        lk = "lane:%s" % st["lane_id"]
        if lk in nodes:
            edges.append({"a": tid, "b": lk, "type": "in_lane"})
    occ = getattr(ctx, "occlusion", None)
    for tid, fv in list((getattr(occ, "first_visible", {}) or {}).items())[:max_occluders]:
        key = "occ:fv:%s" % int(tid)
        nodes[key] = {"key": key, "type": "occluder", "hidden_track": int(tid),
                      "first_visible_frame": int(fv)}
        if str(int(tid)) in nodes:
            edges.append({"a": key, "b": str(int(tid)), "type": "occludes"})
    ego_st = (ctx.tracks.get(int(ctx.ego_id)) or {}).get(f)
    for gi, g in enumerate(list(getattr(occ, "geometry", []) or [])[:max_occluders]):
        key = "occ:geo:%s" % (g.get("occluder_id", gi) if isinstance(g, dict) else gi)
        nodes[key] = {"key": key, "type": "occluder", "geometry": g}
        if not isinstance(g, dict):
            continue
        # 幽灵区域：被遮挡车道格的显式 region 节点（与 KG 的 region 同一套 key）
        src = str(g.get("source_id") or ("geo:%d" % gi))
        rkey = "region:%s" % src
        pos = None
        if ego_st is not None:
            b = math.radians(float(g.get("bearing_deg") or 0.0))
            d = float(g.get("distance_m") or 0.0)
            pos = [round(float(ego_st.position[0]) + d * math.sin(b), 3),
                   round(float(ego_st.position[1]) + d * math.cos(b), 3)]
        lid = src.split("geo:lane:", 1)[1] if src.startswith("geo:lane:") else None
        nodes[rkey] = {"key": rkey, "type": "region", "role": "ghost_region",
                       "pos": pos, "lane_id": lid,
                       "lane_prior": g.get("lane_prior"),
                       "t_occluded_s": g.get("t_occluded_s"),
                       "occluder": key}
        edges.append({"a": key, "b": rkey, "type": "occludes"})
        if lid and ("lane:%s" % lid) in nodes:
            edges.append({"a": rkey, "b": "lane:%s" % lid, "type": "in_lane"})
    return {"schema_version": CONTEXT_GRAPH_VERSION, "frame": f,
            "nodes": nodes, "edges": edges,
            "lanes_available": bool(lanes),
            "missing": [] if lanes else ["map_lane_geometry_unavailable"],
            "note": "上下文图，不进入 v6 GNN 张量；GNN 仍只吃参与者节点"}


def build_graph(ctx, max_nodes: int = 16, max_hist: int = 10,
                scale_m: float = 10.0, include_context: bool = False,
                max_context_nodes: int = 6) -> GraphSample:
    """从 `OnlineContext` 构图（只读历史）。

    `include_context=True` 时在参与者之后追加 lane/occluder/region 节点，
    节点特征扩到 `N_NODE_CONTEXT`（20）；v6 默认 14 维，保持兼容。
    """
    if hasattr(ctx, "future_ground_truth"):
        raise GraphError("build_graph 只接受 OnlineContext（禁止 future_ground_truth 进入在线输入）")
    ego = int(ctx.ego_id)
    cur = int(ctx.frame)
    frames = tuple(sorted(int(f) for f in ctx.history_frames if int(f) <= cur))[-max(1, int(max_hist)):]
    if not frames or frames[-1] != cur:
        raise GraphError("历史帧必须以当前帧结尾")
    ids = _sorted_tracks(ctx, max_nodes)
    ego_state = (ctx.tracks.get(ego) or {}).get(cur)
    node_dim = N_NODE_CONTEXT if include_context else N_NODE
    ctx_nodes = []
    if include_context:
        from types import SimpleNamespace
        ego_xy = np.asarray(ego_state.position, dtype=np.float64)
        lane_cands = []
        for lane in (getattr(ctx.map, "lanes", []) or []):
            cl = lane.get("centerline") or []
            if len(cl) < 2:
                continue
            best = min(range(len(cl)), key=lambda i: math.hypot(cl[i][0] - ego_xy[0],
                                                                   cl[i][1] - ego_xy[1]))
            p = np.asarray(cl[best], dtype=np.float64)
            d = float(np.linalg.norm(p - ego_xy))
            if d > 60.0:
                continue
            j = min(len(cl) - 1, best + 1)
            yaw = math.atan2(cl[j][1] - cl[best][1], cl[j][0] - cl[best][0])
            lane_cands.append((d, lane.get("lane_id"), p, yaw))
        lane_cands.sort(key=lambda x: x[0])
        for d, lid, p, yaw in lane_cands[:max(0, max_context_nodes - 2)]:
            ctx_nodes.append(("lane:%s" % lid, "lane", p, yaw, (3.5, 1.5, 10.0)))
        occ = getattr(ctx, "occlusion", None)
        for gi, g in enumerate(list(getattr(occ, "geometry", []) or [])[:2]):
            b = math.radians(float(g.get("bearing_deg", 0.0)))
            dist = float(g.get("distance_m", 15.0))
            p = ego_xy + np.array([math.sin(b) * dist, math.cos(b) * dist])
            ctx_nodes.append(("occ:%s" % gi, "occluder", p, b,
                              (3.0, 1.5, 5.0)))
    ids_all = [int(t) for t in ids] + [-i - 1 for i in range(len(ctx_nodes))]
    ego_yaw = float(ego_state.yaw)
    norm = Normalizer(origin=(float(ego_state.position[0]), float(ego_state.position[1])),
                      yaw=ego_yaw, scale_m=float(scale_m))
    T, N = len(frames), len(ids_all)
    node_feat = np.zeros((T, N, node_dim), dtype=np.float32)
    node_mask = np.zeros((T, N), dtype=bool)
    max_e = max(1, N * (N - 1))
    edge_index = np.zeros((T, 2, max_e), dtype=np.int64)
    edge_feat = np.zeros((T, max_e, N_EDGE), dtype=np.float32)
    edge_mask = np.zeros((T, max_e), dtype=bool)
    for ti, f in enumerate(frames):
        states = [(ctx.tracks.get(t) or {}).get(f) for t in ids]
        participants = list(states)
        for ni, st in enumerate(states):
            if st is None:
                continue
            loc = norm.to_local(np.asarray(st.position, dtype=np.float64).reshape(1, 2))[0]
            rel_yaw = (float(st.yaw) - ego_yaw + math.pi) % (2 * math.pi) - math.pi
            sp = math.hypot(st.velocity[0], st.velocity[1])
            node_feat[ti, ni, :14] = [loc[0], loc[1], st.velocity[0] / scale_m,
                                 st.velocity[1] / scale_m, sp / scale_m, rel_yaw,
                                 math.cos(rel_yaw), math.sin(rel_yaw),
                                 st.dimensions[0] / 2.0, st.dimensions[2] / 5.0,
                                 float(_class_code(st.cls) == 0),
                                 float(_class_code(st.cls) == 1),
                                 float(_class_code(st.cls) == 2),
                                 float(ni == 0)]
            node_mask[ti, ni] = True
        # context nodes are static in the current frame; repeated over history
        for ci, (key, typ, p, yaw, dims) in enumerate(ctx_nodes):
            ni = len(ids) + ci
            loc = norm.to_local(np.asarray(p, dtype=np.float64).reshape(1, 2))[0]
            rel_yaw = (float(yaw) - ego_yaw + math.pi) % (2 * math.pi) - math.pi
            node_feat[ti, ni, :14] = [loc[0], loc[1], 0.0, 0.0, 0.0, rel_yaw,
                                      math.cos(rel_yaw), math.sin(rel_yaw),
                                      float(dims[0]) / 2.0, float(dims[2]) / 5.0,
                                      0.0, 0.0, 0.0, 0.0]
            if node_dim > 14:
                node_feat[ti, ni, 14:] = [float(typ == "lane"), float(typ == "occluder"),
                                          float(typ == "region"), 1.0, 0.0, 0.0]
            node_mask[ti, ni] = True
            participants.append(type("CtxState", (), {
                "position": (float(p[0]), float(p[1])), "velocity": (0.0, 0.0),
                "yaw": float(yaw), "dimensions": dims, "cls": typ})())
        k = 0
        for i in range(N):
            for j in range(N):
                if i == j or participants[i] is None or participants[j] is None:
                    continue
                feats, ok = _edge_feats(participants[i], participants[j])
                edge_index[ti, 0, k] = i
                edge_index[ti, 1, k] = j
                edge_feat[ti, k] = feats
                edge_mask[ti, k] = ok
                k += 1
    sample = GraphSample(node_feat=node_feat, node_mask=node_mask, edge_index=edge_index,
                         edge_feat=edge_feat, edge_mask=edge_mask,
                         ego_index=ids.index(ego), track_ids=tuple(ids_all), normalizer=norm,
                         frames=frames,
                         meta={"graph_version": (GRAPH_VERSION_CONTEXT if include_context
                                                 else GRAPH_VERSION),
                               "node_dim": int(node_dim),
                               "n_context_nodes": int(len(ctx_nodes)),
                               "max_nodes": int(max_nodes),
                               "max_hist": int(max_hist),
                               "dataset": ctx.dataset,
                               "recording_id": int(ctx.recording_id),
                               "frame": cur, "n_nodes": int(N), "n_frames": int(T)})
    sample.check()
    return sample
