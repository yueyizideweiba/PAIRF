# -*- coding: utf-8 -*-
"""M1/M2 的数据集：历史图序列 → 6 类模态伪标签。

伪标签（与 `docs/method_v2.md` §2 的表一致，未来 3 s）
----------------------------------------------------
    keep        |Δv| < 1 且 |Δlat| < 0.3
    brake_comf  −3 ≤ Δv < −1
    brake_hard  Δv < −3
    accel       Δv > 1
    cut_in      横向位移 > 0.8 m 且**朝观察者车道**
    turn        横向位移 > 0.8 m 且远离

`Δlat` 取"参与者自身航向的横向位移"，正负按其相对观察者的横向位置定向
（朝观察者 = 正）。先判横向（cut_in/turn），再判纵向。

节点/边特征
----------
节点 12 维：[dx, dz, vx, vz, speed, accel_long, w, l, is_ped, is_veh, missing, yaw_rel]
边 8 维：  [dx_ij, dz_ij, dist, closing, ttc, cos_dyaw, sin_dyaw, same_dir]
关系 4 类：0 同车道/同向、1 对向、2 交叉、3 其他。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

MODES = ["keep", "brake_comf", "brake_hard", "accel", "cut_in", "turn"]
N_NODE = 12
N_EDGE = 8


def _yaw_of(state) -> float:
    return math.atan2(float(state.fwd[0]), float(state.fwd[1]))


def mode_label(fut: List[Tuple[float, float]], state, obs_state) -> Optional[int]:
    """按未来 3 s 的位移给模态伪标签；样本不足返回 None。"""
    if len(fut) < 3 or state is None or obs_state is None:
        return None
    dv = float(fut[-1][2]) - float(fut[0][2])          # (x,z,speed)
    yaw = _yaw_of(state)
    fwd = (math.sin(yaw), math.cos(yaw))
    lat_axis = (fwd[1], -fwd[0])
    d = (float(fut[-1][0]) - float(fut[0][0]), float(fut[-1][1]) - float(fut[0][1]))
    dlat = d[0] * lat_axis[0] + d[1] * lat_axis[1]
    # 朝观察者：参与者在观察者左侧(y>0)时，向右(-lat)才是靠近
    o = _yaw_of(obs_state)
    ofwd = (math.sin(o), math.cos(o))
    olat = (ofwd[1], -ofwd[0])
    rel = (float(state.pos[0]) - float(obs_state.pos[0]),
           float(state.pos[1]) - float(obs_state.pos[1]))
    side = rel[0] * olat[0] + rel[1] * olat[1]
    toward = -1.0 if side > 0.3 else (1.0 if side < -0.3 else 1.0)
    lat_toward = dlat * toward
    if lat_toward > 0.8:
        return MODES.index("cut_in")
    if lat_toward < -0.8:
        return MODES.index("turn")
    if abs(dv) < 1.0 and abs(dlat) < 0.3:
        return MODES.index("keep")
    if -3.0 <= dv < -1.0:
        return MODES.index("brake_comf")
    if dv < -3.0:
        return MODES.index("brake_hard")
    if dv > 1.0:
        return MODES.index("accel")
    return MODES.index("keep")


def _node_feat(state, obs_state, missing: bool = False) -> List[float]:
    if missing or state is None or obs_state is None:
        return [0.0] * N_NODE
    dx = float(state.pos[0]) - float(obs_state.pos[0])
    dz = float(state.pos[1]) - float(obs_state.pos[1])
    vx, vz = float(state.vel[0]), float(state.vel[1])
    sp = math.hypot(vx, vz)
    hw = float(getattr(state, "hw", 0.9))
    hl = float(getattr(state, "hl", 2.25))
    is_ped = 1.0 if (hw * 2.0 < 1.0 and hl * 2.0 < 2.2) else 0.0
    dyaw = (math.atan2(float(state.fwd[0]), float(state.fwd[1]))
            - math.atan2(float(obs_state.fwd[0]), float(obs_state.fwd[1]))
            + math.pi) % (2 * math.pi) - math.pi
    # 第 6 维（纵向加速度）在 State 里没有观测，保留为 0：特征位留好，等有数据再填
    return [dx, dz, vx, vz, sp, 0.0, hw * 2.0, hl * 2.0,
            is_ped, 1.0 - is_ped, 0.0, dyaw]


def _edge_feats(si, sj) -> Tuple[List[float], int]:
    dx = float(sj.pos[0]) - float(si.pos[0])
    dz = float(sj.pos[1]) - float(si.pos[1])
    dist = max(1e-3, math.hypot(dx, dz))
    vi, vj = np.asarray(si.vel, float), np.asarray(sj.vel, float)
    closing = float(np.dot(vi - vj, np.array([dx, dz]) / dist))
    ttc = min(20.0, dist / closing) if closing > 0.1 else 20.0
    yi, yj = _yaw_of(si), _yaw_of(sj)
    dy = (yj - yi + math.pi) % (2 * math.pi) - math.pi
    ad = abs(dy)
    same = 1.0 if ad < math.radians(45) else 0.0
    if ad < math.radians(45):
        rel = 0
    elif ad > math.radians(135):
        rel = 1
    elif ad > math.radians(45):
        rel = 2 if dist < 25.0 else 3
    else:
        rel = 3
    return [dx / 50.0, dz / 50.0, dist / 50.0, closing / 20.0, ttc / 20.0,
            math.cos(dy), math.sin(dy), same], int(rel)


def build_samples(inst: Dict[str, Any], hist: int = 10, horizon_s: float = 3.0,
                  stride: int = 5, max_nodes: int = 8, fps: float = 10.0
                  ) -> List[Dict[str, Any]]:
    """从一条 instance 抽若干样本（每个样本 = 一段历史图序列 + 各节点标签）。"""
    from lrp_forecast import DictSource, state_of
    src = DictSource(inst)
    frames = [int(f) for f in src.frames()]
    if len(frames) < hist + int(horizon_s * fps) + 2:
        return []
    keys_all = [k for k in src.keys()]
    pair = ((inst.get("kg") or {}).get("gt") or {}).get("pair") or []
    obs = pair[0] if len(pair) == 2 and pair[0] in keys_all else keys_all[0]
    H = int(round(horizon_s * fps))
    out: List[Dict[str, Any]] = []
    last_t = frames[-1]
    for t in frames[max(hist - 1, 0): max(hist, last_t - H + 1): max(1, int(stride))]:
        t = int(t)
        if t + H > last_t:
            continue
        st_last = state_of(src, obs, t)
        if st_last is None:
            continue
        # 节点集 = t 帧存在的参与者（最多 max_nodes），跨帧保持同一顺序以便 GRU 对齐
        keys = [k for k in keys_all if state_of(src, k, t) is not None][:max_nodes]
        if obs in keys:
            keys.remove(obs)
            keys.insert(0, obs)
        seq_nodes, seq_edges, labels = [], [], {}
        for tt in range(t - hist + 1, t + 1):
            obs_tt = state_of(src, obs, tt)
            nodes = []
            states = []
            for k in keys:
                st = state_of(src, k, tt)
                states.append(st)
                nodes.append({"x": _node_feat(st, obs_tt, missing=st is None)})
            edges = []
            for i in range(len(keys)):
                for j in range(len(keys)):
                    if i == j or states[i] is None or states[j] is None:
                        continue
                    f, rel = _edge_feats(states[i], states[j])
                    edges.append({"src": i, "dst": j, "f": f, "rel": rel})
            seq_nodes.append(nodes)
            seq_edges.append(edges)
        for i, k in enumerate(keys):
            if k == obs:
                continue
            st = state_of(src, k, t)
            fut = []
            for ff in range(t, t + H + 1, max(1, H // 3)):
                s = state_of(src, k, ff)
                if s is not None:
                    fut.append((float(s.pos[0]), float(s.pos[1]), float(np.linalg.norm(s.vel))))
            lab = mode_label(fut, st, st_last)
            if lab is not None:
                labels[i] = int(lab)
        if not labels:
            continue
        out.append({"scene": str(inst.get("meta", {}).get("sample_id") or ""),
                    "frame": t, "seq_nodes": seq_nodes, "seq_edges": seq_edges,
                    "labels": labels})
    return out



def build_one(source, frame: int, keys: Sequence[Any], hist: int = 10):
    """推理用：给定帧与参与者列表，构一段历史图序列。

    返回 `(seq_nodes, seq_edges, keys_present)`；`keys_present` 是**最后一帧**存在的
    参与者，顺序与图节点顺序一致（GRU 的输出行与之对应）。
    """
    from lrp_forecast import state_of
    frame = int(frame)
    present = [k for k in keys if state_of(source, k, frame) is not None]
    if not present:
        return [], [], []
    obs = present[0]
    seq_nodes, seq_edges = [], []
    for tt in range(max(0, frame - int(hist) + 1), frame + 1):
        obs_tt = state_of(source, obs, tt)
        states = [state_of(source, k, tt) for k in present]
        nodes = [{"x": _node_feat(st, obs_tt, missing=st is None)} for st in states]
        edges = []
        for i in range(len(present)):
            for j in range(len(present)):
                if i == j or states[i] is None or states[j] is None:
                    continue
                f, rel = _edge_feats(states[i], states[j])
                edges.append({"src": i, "dst": j, "f": f, "rel": rel})
        seq_nodes.append(nodes)
        seq_edges.append(edges)
    return seq_nodes, seq_edges, present
