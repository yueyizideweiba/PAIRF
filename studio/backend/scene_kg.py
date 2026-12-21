"""场景知识图谱（Scene KG）：把「多阶段可规避性模型」的逐帧状态写成时序四元组。

与 `scene_graph.py` 的区别：
  * `scene_graph.py` 是**单帧**的轻量关系图，`criticality` 是手调加权和；
  * 本模块是**时序**的：事实为 `(s, r, o, t, attrs)`（TKG quad），可直接对接
    MIDAS / AnoT / TLogic 一类时序图方法；
  * 关系不是独立的启发式，而是与 `lrp_forecast` 的 `a_req` 共用同一套能力包络；
  * 增加本体层：实体类型、关系类型、规则型关系（让行/路权）、遮挡关系，
    这样它才配叫 KG，而不只是一张 scene graph。

不引入 torch / GPU；只依赖 numpy 与 `lrp_forecast`。
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from lrp_forecast import (A_COMFORT, CAP_BRAKE, PoseSource, State, gap_between,
                          phase_of, phase_of_v2, required_decel, state_of,
                          support_radius, ttc_constant_velocity)

# --------------------------------------------------------------------------- 本体
ENTITY_TYPES = {
    "actor": {"attrs": ["cls", "dims", "pos", "vel", "yaw", "role"]},
    "lane": {"attrs": ["centerline", "width", "direction", "speed_limit"]},
    # I15-C：v2 的四条概率量。旧路径（level_source="a_req"）里全部为 None，
    # 下游必须容忍 None——这样同一个图谱快照能被两套定义共用，不必分叉 schema。
    "conflict": {"attrs": ["a_req", "level", "ttc", "gap", "responder",
                           "p_hit0", "p_c", "kappa", "worst_mode", "confidence",
                           "mode_posterior"]},
    "occluder": {"attrs": ["blocked_ids"]},
}
RELATIONS = {
    # 运动学关系
    "following", "leading", "adjacent_parallel", "oncoming", "crossing", "stationary",
    # 冲突（挂 conflict 属性）
    "conflicts_with",
    # 遮挡（感知）
    "occludes", "occluded_by",
    # 规则（路权）
    "has_right_of_way", "must_yield", "yield_violated",
    "in_lane", "lane_conflicts",
    # 链式
    "chain_precedes",
}
RELATION_FAMILY = {
    "following": "kinematic", "leading": "kinematic", "adjacent_parallel": "kinematic",
    "oncoming": "kinematic", "crossing": "kinematic", "stationary": "kinematic",
    "conflicts_with": "conflict", "occludes": "perception", "occluded_by": "perception",
    "has_right_of_way": "rule", "must_yield": "rule", "yield_violated": "rule",
    "lane_conflicts": "rule",
    "chain_precedes": "topology",
}


def actor_class(dims: Sequence[float]) -> str:
    """轻量分类：不依赖 light_scene / torch。dims=[W,H,L]。"""
    try:
        w, h, l = float(dims[0]), float(dims[1]), float(dims[2])
    except Exception:  # noqa: BLE001
        return "vehicle"
    if l < 2.0 and h > 1.2:
        return "pedestrian"
    if l < 2.8 and w < 1.2:
        return "two_wheeler"
    if l >= 6.5:
        return "truck"
    return "vehicle"


def relation_of(a: State, b: State) -> str:
    """无向运动学关系（与 phase_zones / scene_graph 的 7 类对齐）。"""
    sa, sb = float(np.linalg.norm(a.vel)), float(np.linalg.norm(b.vel))
    if sa < 0.5 and sb < 0.5:
        return "stationary"
    va, vb = (b.vel, a.vel) if sa < 0.5 else (a.vel, b.vel)
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    if na < 1e-6 or nb < 1e-6:
        return "stationary"
    cosang = float(np.dot(va, vb)) / (na * nb)
    ang = math.degrees(math.acos(max(-1.0, min(1.0, cosang))))
    if ang <= 35.0:
        d = b.pos - a.pos
        lat = abs(float(np.dot(d, a.lat)))
        return "adjacent_parallel" if lat > 1.9 else "following"
    if ang >= 145.0:
        return "oncoming"
    return "crossing"


def _point_in_obb(p: np.ndarray, s: State) -> bool:
    d = p - s.pos
    return (abs(float(np.dot(d, s.fwd))) <= s.hl + 0.05
            and abs(float(np.dot(d, s.lat))) <= s.hw + 0.05)


def occluder_of(observer: State, target: State, others: Sequence[Tuple[Any, State]]) -> Optional[Any]:
    """observer 看向 target 的视线上，最近的那个挡住它的主体（2D 采样）。"""
    v = target.pos - observer.pos
    dist = float(np.linalg.norm(v))
    if dist < 1e-6:
        return None
    n = max(8, int(dist / 0.5))
    best = None
    best_d = dist
    for key, s in others:
        if dist <= 1e-6:
            continue
        for i in range(1, n):
            p = observer.pos + v * (i / float(n))
            if _point_in_obb(p, s):
                d = float(np.linalg.norm(p - observer.pos))
                if d < best_d - 1e-6:
                    best, best_d = key, d
                break
    return best


def _motion_series_source(source: PoseSource, key: Any, frames: Sequence[int],
                          fps: float) -> Dict[int, np.ndarray]:
    """与 `phase_zones._motion_series` **同口径**的逐帧速度（中心差分 + 类别限幅 + 中位回退）。

    为什么必须同口径：KG 原先用 `state_of` 的单帧中心差分，遇到重复跟踪/跳变的
    track 会给出 0 m/s 或 147 m/s 这种速度，而判据侧有类别限幅（行人 8 / 自行车 16 /
    车辆 45）和"超限则整段用中位速度"的回退。两边喂不同的速度进同一个求解器，
    `level` 与 `zone` 就不可能一致（实测 T31 有 29/105 不一致，全部来自这里）。
    这里只用 PoseSource 接口实现，不依赖 TrackManager，DictSource 也照样能用。
    """
    from phase_zones import _class_of
    dt = 1.0 / float(fps)
    centers: Dict[int, np.ndarray] = {}
    for f in frames:
        p = source.pose(key, f)
        if p is not None:
            centers[int(f)] = np.asarray(p, dtype=np.float64)[:3, 3].copy()
    fs = sorted(centers)
    if not fs:
        return {}
    vel: Dict[int, np.ndarray] = {}
    for i, f in enumerate(fs):
        if 0 < i < len(fs) - 1:
            v = (centers[fs[i + 1]] - centers[fs[i - 1]]) / (2.0 * dt)
        elif i < len(fs) - 1:
            v = (centers[fs[i + 1]] - centers[f]) / dt
        elif i > 0:
            v = (centers[f] - centers[fs[i - 1]]) / dt
        else:
            v = np.zeros(3, dtype=np.float64)
        vel[f] = v.astype(np.float64)
    cls = _class_of(list(source.dims(key)))
    cap = {"pedestrian": 8.0, "cyclist": 16.0}.get(cls, 45.0)
    vs = np.asarray([vel[f] for f in fs], dtype=np.float64)
    vmed = np.median(vs, axis=0)
    n = float(np.linalg.norm(vmed))
    if n > cap:
        vmed = vmed * (cap / n)
    for f in fs:
        if float(np.linalg.norm(vel[f])) > cap:
            vel[f] = vmed.copy()
    return vel


def _pair_avoid(sa: State, sb: State, params: Dict[str, Any],
                dims_a, dims_b,
                vel_a: Optional[np.ndarray] = None,
                vel_b: Optional[np.ndarray] = None,
                evidence: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """用 `avoid_solver` 算一对参与者的 p_hit0 / p_c / κ（I15-A）。

    KG 的边原先只有 `a_req → level` 这一条确定性口径；v2 之后主模型的 zone 由
    机会约束给出，两边若各算一套就会静默漂移（同一帧同一对，图上 danger、判据 warning）。
    这里把 State 还原成 4x4 位姿交给同一个求解器，`level` 再走 `phase_of_v2`。
    失败返回 None（调用方保留 a_req 口径），绝不因为图算不出来就打断整条时间线。
    """
    try:
        import avoid_solver as _A
        import mode_set as _M
        import phase_zones as _P
    except Exception:  # noqa: BLE001
        return None
    import numpy as _np
    try:
        z = _np.zeros(3, dtype=_np.float64)
        # 速度先取定（外部传进来的是与判据同口径的序列；否则退回 State 的差分值）
        va = _np.asarray(sa.vel if vel_a is None else vel_a, dtype=_np.float64)
        vb = _np.asarray(sb.vel if vel_b is None else vel_b, dtype=_np.float64)
        da = list(dims_a)
        db = list(dims_b)
        # 反应主体必须与 `phase_zones` 选同一个（速度更快的一方），否则同一对会得到
        # 两套 p_hit0/p_c/κ（"谁躲"不同），T31 的一致性就无从谈起。
        if float(_np.linalg.norm(vb)) > float(_np.linalg.norm(va)):
            sa, sb = sb, sa
            va, vb = vb, va
            da, db = db, da

        def _pose(st):
            m = _np.eye(4, dtype=_np.float64)
            m[0, 0], m[0, 2] = float(st.lat[0]), float(st.fwd[0])
            m[2, 0], m[2, 2] = float(st.lat[1]), float(st.fwd[1])
            m[0, 3], m[2, 3] = float(st.pos[0]), float(st.pos[1])
            return m

        # 速度向量有两种形态：`State.vel` 是 2D (x, z)，而 `_motion_series_source`
        # 返回 3D (x, y, z)。取错分量会把 45 m/s 读成 0.09 m/s（实测 p_hit0 直接归零）。
        def v3(v):
            v = _np.asarray(v, dtype=_np.float64).ravel()
            return _np.array([float(v[0]), 0.0,
                              float(v[2] if v.size > 2 else v[1])], dtype=_np.float64)
        p = dict(_P.PHASE_PARAMS_DEFAULT)
        p["legacy_mode"] = False
        p.update({k: v for k, v in (params or {}).items() if v is not None})
        pa_pose, pb_pose = _pose(sa), _pose(sb)
        # 模态先验必须用**同一个语境**（同向/侧向/车道宽）：`_modes_context` 会据此
        # 修正 cut_in 概率。这里若传空 ctx，同一对的 p_hit0 就会和判据侧差一截
        # （实测 0.57 vs 0.00，原因就是 cut_in 先验没被 ×2）。
        ctx = _P._modes_context(pa_pose, pb_pose, v3(va), v3(vb), p)
        ms, _diag = _M.build_modes(_P._pair_params(p, db), ctx)
        post: Dict[str, Any] = {"updated": False}
        if evidence and bool(p.get("use_mode_posterior", True)):
            try:
                import mode_posterior as _MP
                ms, post = _MP.update_posterior(ms, evidence, p)
            except Exception:  # noqa: BLE001
                post = {"updated": False}
        r = _A.solve_pair(pa_pose, v3(va), z, da, pb_pose, v3(vb), z, db,
                          _P._class_of(db), p, modes=ms)
        return {"p_hit0": float(r.p_hit0), "p_c": float(r.p_c), "kappa": float(r.kappa),
                "worst_mode": r.worst_mode, "confidence": 1.0,
                "posterior_updated": bool(post.get("updated")),
                "posterior_map_mode": post.get("map_mode")}
    except Exception:  # noqa: BLE001
        return None


def _jsonable(v: Any) -> Any:
    if isinstance(v, (np.floating, np.integer)):
        return float(v)
    if isinstance(v, np.ndarray):
        return [float(x) for x in v]
    return v


class SceneKG:
    def __init__(self, source: PoseSource, frames: Optional[Sequence[int]] = None,
                 observer_key: Any = None, collision_pair: Optional[Tuple[Any, Any]] = None,
                 lane_provider: Any = None, rule_provider: Any = None,
                 lane_map: Any = None, max_pair_distance_m: float = 90.0,
                 level_source: str = "a_req", residual_risk_eps: float = 0.05,
                 phase_params: Optional[Dict[str, Any]] = None):
        self.source = source
        self.frames = [int(f) for f in (frames if frames is not None else source.frames())]
        keys = list(source.keys())
        self.observer_key = observer_key
        if self.observer_key is None:
            for cand in ("ego", 900000):
                if cand in keys:
                    self.observer_key = cand
                    break
            if self.observer_key is None and keys:
                self.observer_key = keys[0]
        self.collision_pair = tuple(collision_pair) if collision_pair else None
        self.lane_provider = lane_provider
        self.rule_provider = rule_provider
        self.lane_map = lane_map
        self.max_pair_distance_m = float(max_pair_distance_m)
        # I15-A：边属性 `level` 的口径。默认 "a_req"（旧，回归用）；"kappa" 与主模型同源。
        self.level_source = str(level_source or "a_req").lower()
        self.residual_risk_eps = float(residual_risk_eps)
        self.phase_params = dict(phase_params or {})
        self._cache: Dict[int, Dict[str, Any]] = {}
        self._vel_cache: Dict[Any, Dict[int, np.ndarray]] = {}

    def _vel(self, key: Any, f: int) -> Optional[np.ndarray]:
        """该 key 在 f 帧的速度（与判据同口径，按 key 缓存一次）。"""
        if key not in self._vel_cache:
            self._vel_cache[key] = _motion_series_source(
                self.source, key, self.frames, float(getattr(self.source, "fps", 10.0)))
        return self._vel_cache[key].get(int(f))

    # ------------------------------------------------------------------ 单帧
    def build_frame(self, frame: int) -> Dict[str, Any]:
        f = int(frame)
        if f in self._cache:
            return self._cache[f]
        keys = [k for k in self.source.keys() if self.source.pose(k, f) is not None]
        states = {k: state_of(self.source, k, f) for k in keys}
        states = {k: s for k, s in states.items() if s is not None}
        nodes = {}
        for k, s in states.items():
            # 统一用字符串键：边/快照/前端都用 str；TrackManager 的 int track_id 也转 str
            nodes[str(k)] = {"key": str(k), "cls": actor_class(self.source.dims(k)),
                        "pos": [float(s.pos[0]), float(s.pos[1])],
                        "speed": float(np.linalg.norm(s.vel)),
                        "vel": [float(s.vel[0]), 0.0, float(s.vel[1])],
                        "yaw": float(math.atan2(float(s.fwd[0]), float(s.fwd[1]))),
                        "dims": [float(x) for x in self.source.dims(k)],
                        "is_observer": bool(k == self.observer_key)}
        # 关系 / 冲突边
        edges = []
        ks = list(states.keys())
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                a, b = ks[i], ks[j]
                sa, sb = states[a], states[b]
                dist = float(np.linalg.norm(sb.pos - sa.pos))
                if dist > self.max_pair_distance_m:
                    continue
                a_ab = required_decel(sa, sb)
                a_ba = required_decel(sb, sa)
                a_req = min(a_ab, a_ba)
                rel = relation_of(sa, sb)
                level = phase_of(a_req)
                av = None
                if self.level_source == "kappa":
                    va_k = self._vel(a, f)
                    vb_k = self._vel(b, f)
                    # 02 行为证据 → 模态后验：用非反应主体上一帧到本帧的观测
                    # （横向位移 / 加速度符号 / 航向变化），与判据侧 `_mode_evidence` 同义。
                    ev = None
                    try:
                        import mode_posterior as _MP
                        fa_prev = int(f) - 1
                        if fa_prev >= 0:
                            prev = {k: state_of(self.source, k, fa_prev) for k in (a, b)}
                            sr = prev[b] if np.linalg.norm(vb_k) <= np.linalg.norm(va_k) else prev[a]
                            cur = states[b] if np.linalg.norm(vb_k) <= np.linalg.norm(va_k) else states[a]
                            if sr is not None and cur is not None:
                                ev = _MP.evidence_from_states(
                                    sr, cur, 1.0 / max(1e-6, float(getattr(self.source, "fps", 10.0))))
                    except Exception:  # noqa: BLE001
                        ev = None
                    av = _pair_avoid(sa, sb, self.phase_params,
                                     self.source.dims(a), self.source.dims(b),
                                     vel_a=va_k, vel_b=vb_k, evidence=ev)
                    if av is not None:
                        level = phase_of_v2(av["p_hit0"], av["p_c"], av["kappa"],
                                            self.residual_risk_eps)
                edges.append({
                    "a": str(a), "b": str(b), "relation": rel, "a_req": a_req,
                    "a_ab": a_ab, "a_ba": a_ba, "level": level,
                    "p_hit0": None if av is None else round(av["p_hit0"], 6),
                    "p_c": None if av is None else round(av["p_c"], 6),
                    "kappa": None if av is None else round(av["kappa"], 6),
                    "worst_mode": None if av is None else av["worst_mode"],
                    "confidence": None if av is None else av["confidence"],
                    "mode_posterior": None if av is None else {
                        "updated": bool(av.get("posterior_updated")),
                        "map_mode": av.get("posterior_map_mode")},
                    "ttc": ttc_constant_velocity(sa, sb), "gap": gap_between(sa, sb),
                    "distance": dist,
                    "responder": str(a) if a_ab <= a_ba else str(b),
                    "criticality": float(1.0 - min(1.5, a_req / CAP_BRAKE))
                    if math.isfinite(a_req) else 1.5,
                })
        # 车道 / 路权事实（可选；需要 waymo_map）
        lane_facts = []
        rules = []
        if self.lane_map is not None:
            lane_of = {}
            for k, st in states.items():
                lm = self.lane_map.nearest(np.array([st.pos[0], 0.0, st.pos[1]]))
                if lm is None:
                    continue
                lane_of[str(k)] = lm
                nodes[str(k)]["lane_id"] = lm["lane_id"]
                nodes[str(k)]["lane_lateral_m"] = lm["lateral_m"]
                lane_facts.append({"s": str(k), "r": "in_lane", "o": str(lm["lane_id"]),
                                   "attrs": {"lateral_m": round(lm["lateral_m"], 3),
                                             "dist_m": round(lm["dist_m"], 3),
                                             "lane_heading_deg": round(lm["lane_heading_deg"], 2),
                                             "speed_limit_mps": round(lm["lane_speed_limit_mps"], 2)}})
            edge_by_pair = {tuple(sorted((e["a"], e["b"]))): e for e in edges}
            for i in range(len(ks)):
                for j in range(i + 1, len(ks)):
                    a, b = str(ks[i]), str(ks[j])
                    la, lb = lane_of.get(a), lane_of.get(b)
                    if not la or not lb or la["lane_id"] == lb["lane_id"]:
                        continue
                    must, hops = self.lane_map.relation(la["lane_id"], lb["lane_id"])
                    if must:
                        edge = edge_by_pair.get(tuple(sorted((a, b))))
                        a_req = None if edge is None else edge.get("a_req")
                        lane_facts.append({"s": a, "r": "must_yield", "o": b,
                                           "attrs": {"lane_from": la["lane_id"],
                                                     "lane_to": lb["lane_id"],
                                                     "hops": hops}})
                        violated = bool(a_req is not None and math.isfinite(float(a_req))
                                       and float(a_req) > A_COMFORT and edge["level"] in ("danger", "occurrence"))
                        rules.append({"s": a, "r": "yield_violated", "o": b,
                                      "violated": violated,
                                      "attrs": {"a_req": None if a_req is None else float(a_req)}})
                    lane_facts.append({"s": a, "r": "lane_conflicts", "o": b,
                                       "attrs": {"lane_a": la["lane_id"], "lane_b": lb["lane_id"]}})
        # 冲突子图（level != safe）
        conflict = [e for e in edges if e["level"] != "safe"]
        # 遮挡：observer 视角
        occl = []
        if self.observer_key in states:
            obs = states[self.observer_key]
            for k, s in states.items():
                if k == self.observer_key:
                    continue
                others = [(kk, ss) for kk, ss in states.items()
                          if kk not in (self.observer_key, k)]
                o = occluder_of(obs, s, others)
                if o is not None:
                    occl.append({"occluder": str(o), "occluded": str(k)})
        # 规则（可选：外部 rule_provider 追加）
        if self.rule_provider is not None:
            try:
                rules = self.rule_provider.build_frame(f, states) or []
            except Exception:  # noqa: BLE001
                rules = []
        graph = {"frame": f, "nodes": nodes, "edges": edges, "conflict_edges": conflict,
                 "occlusions": occl, "rules": rules, "lane_facts": lane_facts}
        self._cache[f] = graph
        return graph

    # ------------------------------------------------------------------ 事实流
    def facts(self, frame: int) -> List[Dict[str, Any]]:
        g = self.build_frame(frame)
        f = int(frame)
        out: List[Dict[str, Any]] = []
        for k, n in g["nodes"].items():
            out.append({"s": k, "r": "has_class", "o": n["cls"], "t": f,
                        "attrs": {"speed": n["speed"], "dims": n["dims"],
                                  "observer": n["is_observer"]}})
        for e in g["edges"]:
            attrs = {"a_req": None if not math.isfinite(e["a_req"]) else float(e["a_req"]),
                     "a_ab": None if not math.isfinite(e["a_ab"]) else float(e["a_ab"]),
                     "a_ba": None if not math.isfinite(e["a_ba"]) else float(e["a_ba"]),
                     "level": e["level"], "ttc": e["ttc"], "gap": e["gap"],
                     "distance": e["distance"], "responder": e["responder"],
                     "criticality": e["criticality"]}
            out.append({"s": e["a"], "r": e["relation"], "o": e["b"], "t": f, "attrs": attrs})
            if e["level"] != "safe":
                out.append({"s": e["a"], "r": "conflicts_with", "o": e["b"], "t": f,
                            "attrs": attrs})
        for o in g["occlusions"]:
            out.append({"s": o["occluder"], "r": "occludes", "o": o["occluded"], "t": f, "attrs": {}})
            out.append({"s": o["occluded"], "r": "occluded_by", "o": o["occluder"], "t": f, "attrs": {}})
        for r in g["lane_facts"]:
            out.append({"s": r["s"], "r": r["r"], "o": r["o"], "t": f,
                        "attrs": r.get("attrs") or {}})
        for r in g["rules"]:
            out.append({"s": r["s"], "r": r["r"], "o": r["o"], "t": f, "attrs": r.get("attrs") or {}})
        return out

    def snapshots(self, frames: Optional[Sequence[int]] = None) -> List[Dict[str, Any]]:
        frames = frames if frames is not None else self.frames
        snaps = []
        for f in frames:
            g = self.build_frame(int(f))
            snaps.append({
                "frame": int(f),
                "nodes": list(g["nodes"].keys()),
                "edges": {
                    tuple(sorted((e["a"], e["b"]))): {
                        "level": e["level"], "relation": e["relation"],
                        "a_req": e["a_req"], "responder": e["responder"],
                    } for e in g["edges"]
                },
                "dom": (min(g["conflict_edges"],
                            key=lambda e: e["a_req"] if math.isfinite(e["a_req"]) else math.inf)
                        if g["conflict_edges"] else None),
                "occlusions": [tuple(sorted((o["occluder"], o["occluded"])))
                               for o in g["occlusions"]],
                "rules": list(g.get("rules") or []),
            })
        return snaps

    def summary(self) -> Dict[str, Any]:
        levels, n_edges, n_occl = {}, 0, 0
        for f in self.frames:
            g = self.build_frame(int(f))
            n_edges += len(g["edges"])
            n_occl += len(g["occlusions"])
            for e in g["edges"]:
                levels[e["level"]] = levels.get(e["level"], 0) + 1
        return {"frames": len(self.frames), "entities": len(self.source.keys()),
                "relations": len(RELATIONS), "edge_instances": n_edges,
                "occlusion_instances": n_occl, "level_counts": levels}


def facts_to_jsonl(facts: Iterable[Dict[str, Any]], path: str) -> int:
    import json
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for fact in facts:
            fh.write(json.dumps({k: _jsonable(v) for k, v in fact.items()}, ensure_ascii=False) + "\n")
            n += 1
    return n
