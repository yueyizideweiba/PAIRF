# -*- coding: utf-8 -*-
"""训练/评测样本构建（Stage 2）：窗口 → (交互图, 未来 GT)。

* 只用 `SceneWindow.online_context()` 构图；GT 来自 `future_ground_truth`，只进标签。
* 未来 GT 按 `dt_pred` 线性重采样（默认 0.2 s，5 Hz），与模型解码长度一致。
* 划分按 **recording**，并记录 manifest 与 split hash（`split_hash`），测试集不参与训练/校准。
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .. import dataset_registry as reg
from .. import levelx_adapter as LA
from ..scene_contract import SceneWindow, SceneWindowError
from .graph_builder import GraphSample, build_graph

PREPROCESS_VERSION = "preprocess/1.0.0"


def resample_polyline(xy: Sequence[Sequence[float]], times: Sequence[float],
                      dt: float, horizon_s: float) -> Optional[np.ndarray]:
    """把稀疏的 (时刻, 位置) 线性重采样到 dt 网格；覆盖不足返回 None。"""
    t = np.asarray(times, dtype=np.float64)
    p = np.asarray(xy, dtype=np.float64)
    if t.size < 2 or p.shape[0] != t.size:
        return None
    want = np.arange(1, int(round(float(horizon_s) / float(dt))) + 1) * float(dt)
    if want[-1] > t[-1] + 1e-9:
        return None
    out = np.stack([np.interp(want, t, p[:, 0]), np.interp(want, t, p[:, 1])], axis=1)
    return out.astype(np.float64)


@dataclass
class Sample:
    graph: GraphSample
    gt_xy: np.ndarray                     # [Tf,2] 世界
    meta: Dict[str, Any]


def sample_from_window(win: SceneWindow, dt_pred: float = 0.2,
                       max_hist: int = 20, max_nodes: int = 16,
                       horizon_s: Optional[float] = None,
                       include_context: bool = False) -> Optional[Sample]:
    """一个窗口 → 一个训练/评测样本（ego 的 GT 必须覆盖整个 horizon）。"""
    ctx = win.online_context()
    ego = int(win.ego_id)
    gt_states = win.future_ground_truth.get(ego) or {}
    if not gt_states:
        return None
    frames = sorted(gt_states)
    t0 = float(win.end_frame) / float(win.fps)         # 当前帧的绝对时刻
    times = [float(gt_states[f].timestamp) - t0 for f in frames]   # 相对当前帧
    xy = np.asarray([gt_states[f].position for f in frames], dtype=np.float64)
    # 实际覆盖时长 = 最后一帧相对当前帧的时间；不足 horizon 的窗口直接丢弃，
    # 否则同一 batch 里会出现 24/25 点混排，模型输出长度也无法对齐。
    coverage = float(times[-1]) if times else 0.0
    hz = float(horizon_s if horizon_s is not None else coverage)
    if coverage < hz - 1e-6:
        return None
    gt = resample_polyline(xy, times, float(dt_pred), hz)
    if gt is None:
        return None
    from .graph_builder import recommended_scale

    g = build_graph(ctx, max_nodes=max_nodes, max_hist=max_hist,
                    scale_m=recommended_scale(ctx, hz),
                    include_context=bool(include_context))
    return Sample(graph=g, gt_xy=gt,
                  meta={"dataset": win.dataset, "recording_id": int(win.recording_id),
                        "ego_id": ego, "frame": int(win.end_frame),
                        "fps": float(win.fps), "dt_pred": float(dt_pred),
                        "gt_frames": [int(f) for f in frames],
                        "preprocess_version": PREPROCESS_VERSION})


def windows_for_recording(dataset: str, recording_id: int, data_dir: Optional[str] = None,
                          config: Optional[Dict[str, Any]] = None,
                          n_samples: int = 40, stride: int = 25,
                          history_frames: int = 20, horizon_s: float = 3.0,
                          ego_candidates: int = 3) -> List[SceneWindow]:
    """在一个 recording 里按固定步长取窗口；ego 取"当前帧存在且未来足够"的轨迹。"""
    rec = LA.read_recording(dataset, data_dir or reg.resolve_data_dir(dataset, config),
                            int(recording_id))
    nf = int(rec["num_frames"])
    fut_n = int(round(float(horizon_s) * float(rec["fps"])))
    out: List[SceneWindow] = []
    if nf <= fut_n + history_frames:
        return out
    frames = list(range(history_frames, max(history_frames + 1, nf - fut_n),
                        max(1, int(stride))))
    if not frames:
        return out
    # 关键修复：先找出“整段 recording 内所有有效帧”，再在其中均匀取 n_samples 帧。
    # 旧实现从前往后取满 n_samples，3 个 ego 候选会占满前 2–3 个时间点，导致 test
    # 里 8/13 是同一段静止场景；现在每帧只取未来覆盖最好的一条 ego，且覆盖全段。
    valid = []
    for f in frames:
        move = slow = None
        for tid, tr in rec["tracks"].items():
            st = tr.get(f)
            if st is None:
                continue
            fut = sum(1 for x in range(f + 1, f + fut_n + 1) if x in tr)
            if fut < max(2, int(0.8 * fut_n)):
                continue
            speed = math.hypot(float(st.get("vx", 0.0)), float(st.get("vz", 0.0)))
            score = float(fut) + 5.0 * min(speed, 20.0)
            if speed < 1.0:
                if slow is None or score > slow[0]:
                    slow = (score, int(tid))
            elif move is None or score > move[0]:
                move = (score, int(tid))
        if move is not None or slow is not None:
            valid.append({"frame": int(f), "move": move, "slow": slow})
    if not valid:
        return out
    if len(valid) > int(n_samples):
        idx = np.linspace(0, len(valid) - 1, int(n_samples)).round().astype(int)
        picked = [valid[int(i)] for i in idx]
    else:
        picked = valid
    for j, item in enumerate(picked):
        # 约 1/3 取静止目标、2/3 取运动目标，避免整段 test 全是零位移或全是高速。
        use_slow = (j % 3 == 2) and item["slow"] is not None
        chosen = item["slow"] if use_slow else (item["move"] or item["slow"])
        if chosen is None:
            continue
        f, tid = int(item["frame"]), int(chosen[1])
        try:
            win = LA.build_window(dataset, int(recording_id), current_frame=f,
                                  ego_id=tid, history_frames=history_frames,
                                  future_frames=fut_n, data_dir=rec["data_dir"],
                                  config=config)
        except SceneWindowError:
            continue
        out.append(win)
        if len(out) >= int(n_samples):
            return out
    return out


def split_recordings(recordings: Sequence[int], seed: int = 0,
                     ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15)
                     ) -> Dict[str, List[int]]:
    ids = sorted(int(r) for r in recordings)
    rng = np.random.RandomState(int(seed))
    perm = rng.permutation(len(ids))
    n = len(ids)
    # 至少各 1 条 recording（n ≥ 3）；n < 3 时无法划分，val/test 为空
    if n >= 3:
        n_va = max(1, int(round(n * ratios[1])))
        n_te = max(1, int(round(n * ratios[2])))
        n_va = min(n_va, n - 2)
        n_te = min(n_te, n - 1 - n_va)
    else:
        n_va = n_te = 0
    n_tr = n - n_va - n_te
    tr = [ids[i] for i in perm[:n_tr]]
    va = [ids[i] for i in perm[n_tr:n_tr + n_va]]
    te = [ids[i] for i in perm[n_tr + n_va:]]
    return {"train": sorted(tr), "val": sorted(va), "test": sorted(te)}


def split_hash(split: Dict[str, List[int]], seed: int, preprocess: Dict[str, Any]) -> str:
    blob = json.dumps({"split": split, "seed": int(seed), "preprocess": preprocess},
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def batch_tensors(samples: Sequence[Sample]):
    """把若干样本拼成 batch（节点数/帧数取样本内最大值，不足补零 + mask）。"""
    import torch
    T = max(s.graph.node_feat.shape[0] for s in samples)
    N = max(s.graph.node_feat.shape[1] for s in samples)
    E = max(s.graph.edge_feat.shape[1] for s in samples)
    B = len(samples)
    F = samples[0].graph.node_feat.shape[2]
    Fe = samples[0].graph.edge_feat.shape[2]
    node_feat = np.zeros((B, T, N, F), dtype=np.float32)
    node_mask = np.zeros((B, T, N), dtype=bool)
    edge_index = np.zeros((B, T, 2, E), dtype=np.int64)
    edge_feat = np.zeros((B, T, E, Fe), dtype=np.float32)
    edge_mask = np.zeros((B, T, E), dtype=bool)
    ego = np.zeros((B,), dtype=np.int64)
    gt = np.zeros((B, samples[0].gt_xy.shape[0], 2), dtype=np.float32)
    ego_vel_local = np.zeros((B, 2), dtype=np.float32)
    ego_acc_local = np.zeros((B, 2), dtype=np.float32)
    domain_id = np.zeros((B,), dtype=np.int64)
    for i, s in enumerate(samples):
        t, n, e = s.graph.node_feat.shape[0], s.graph.node_feat.shape[1], s.graph.edge_feat.shape[1]
        # 历史帧右对齐（最近的一帧落在 T-1）
        node_feat[i, T - t:T, :n] = s.graph.node_feat
        node_mask[i, T - t:T, :n] = s.graph.node_mask
        edge_index[i, T - t:T, :, :e] = s.graph.edge_index
        edge_feat[i, T - t:T, :e] = s.graph.edge_feat
        edge_mask[i, T - t:T, :e] = s.graph.edge_mask
        _DOM = {"inD": 0, "rounD": 1, "highD": 2, "exiD": 3}
        domain_id[i] = _DOM.get(str(s.meta.get("dataset")), 0)
        ego[i] = s.graph.ego_index
        gt[i] = s.gt_xy
        eg = int(s.graph.ego_index)
        vw = np.asarray(s.graph.node_feat[-1, eg, 2:4], dtype=np.float64)
        c, sn = np.cos(-float(s.graph.normalizer.yaw)), np.sin(-float(s.graph.normalizer.yaw))
        ego_vel_local[i] = [vw[0] * c - vw[1] * sn, vw[0] * sn + vw[1] * c]
        if s.graph.node_feat.shape[0] >= 2:
            vprev = np.asarray(s.graph.node_feat[-2, eg, 2:4], dtype=np.float64)
            a_world = (vw - vprev) * float(s.meta.get("fps", 10.0))
            # 物理夹紧：速度帧间跳变时不能把 CA base 推到无穷
            if np.linalg.norm(a_world) > 1.5:
                a_world = np.zeros(2)   # 速度跳变，CA 不可信 -> 退回 CV
            ego_acc_local[i] = [a_world[0] * c - a_world[1] * sn,
                                a_world[0] * sn + a_world[1] * c]
    return {"node_feat": torch.from_numpy(node_feat), "node_mask": torch.from_numpy(node_mask),
            "edge_index": torch.from_numpy(edge_index), "edge_feat": torch.from_numpy(edge_feat),
            "edge_mask": torch.from_numpy(edge_mask), "ego_index": torch.from_numpy(ego),
            "gt": torch.from_numpy(gt), "ego_vel_local": torch.from_numpy(ego_vel_local),
            "ego_acc_local": torch.from_numpy(ego_acc_local),
            "domain_id": torch.from_numpy(domain_id)}
