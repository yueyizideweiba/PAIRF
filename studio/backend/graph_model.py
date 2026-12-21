"""学习型图模型：在场景 KG 快照上做边条件消息传递（GINE 风格），预测 LRP 临近风险。

不依赖 PyTorch Geometric：用掩码张量在 N≤8、E≤28 的小图上手写消息传递，
避免为 319 条样本引入额外依赖。模型输出 `P(LRP - t <= h)`，h 默认 3 帧（0.3 s）。

设计取舍
--------
* 输入是**当前帧图**，不含任何未来信息：节点=主体属性，边=关系/冲突/遮挡等；
* 与物理基线对比：物理基线只用 [min a_req, ttc, gap]，GNN 用全图；
  如果 GNN 的 held-out AUC 高于物理基线，才说明"图结构"有增量；
* 小样本：按 scene 分组 CV，报 OOF AUC/AP；模型 ≤100k 参数，强 dropout。
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:  # noqa: BLE001
    torch = None
    nn = None
    F = None

NODE_DIM = 12
EDGE_DIM = 18
GLOBAL_DIM = 5
CLASSES = ("vehicle", "pedestrian", "two_wheeler", "truck")
RELATIONS = ("following", "adjacent_parallel", "oncoming", "crossing", "stationary", "other")
LEVELS = ("safe", "warn", "danger", "occurrence")
MAX_NODES = 8
H = 3


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


def graph_to_tensors(graph: Dict[str, Any], pair: Optional[Sequence[str]] = None,
                     frame: int = 0) -> Dict[str, np.ndarray]:
    """把 SceneKG.build_frame 的输出变成定长节点/边/全局特征。"""
    nodes = graph.get("nodes") or {}
    keys = sorted(nodes.keys())
    n = len(keys)
    pair_set = set(str(x) for x in (pair or []))
    # 以碰撞对中点为参考
    ref = np.zeros(2)
    pm = [nodes[k]["pos"] for k in keys if str(k) in pair_set]
    if pm:
        ref = np.mean(np.asarray(pm, dtype=np.float64), axis=0)
    x = np.zeros((MAX_NODES, NODE_DIM), dtype=np.float32)
    for i, k in enumerate(keys[:MAX_NODES]):
        nd = nodes[k]
        cls = nd.get("cls", "vehicle")
        pos = np.asarray(nd.get("pos", [0, 0]), dtype=np.float64)
        dims = nd.get("dims") or [2, 1.6, 4.5]
        x[i] = [
            _clip(float(nd.get("speed", 0)) / 15.0, 0, 2),
            _clip(float(dims[0]) / 3.0, 0, 2),
            _clip(float(dims[1]) / 2.0, 0, 2),
            _clip(float(dims[2]) / 6.0, 0, 2),
            1.0 if str(k) in ("ego", "900000") else 0.0,
            *[1.0 if cls == c else 0.0 for c in CLASSES],
            _clip((pos[0] - ref[0]) / 50.0, -2, 2),
            _clip((pos[1] - ref[1]) / 50.0, -2, 2),
            1.0 if str(k) in pair_set else 0.0,
        ]
    node_mask = np.zeros(MAX_NODES, dtype=np.float32)
    node_mask[:min(n, MAX_NODES)] = 1.0
    # 边：所有 i<j
    e = np.zeros((MAX_NODES, MAX_NODES, EDGE_DIM), dtype=np.float32)
    emask = np.zeros((MAX_NODES, MAX_NODES), dtype=np.float32)
    idx = {k: i for i, k in enumerate(keys[:MAX_NODES])}
    edge_list = []
    for ed in graph.get("edges") or []:
        a, b = str(ed.get("a")), str(ed.get("b"))
        if a not in idx or b not in idx:
            continue
        i, j = idx[a], idx[b]
        if i == j:
            continue
        if i > j:
            i, j = j, i
        rel = ed.get("relation", "other")
        lvl = ed.get("level", "safe")
        a_req = ed.get("a_req")
        is_inf = 0.0 if (a_req is not None and math.isfinite(float(a_req))) else 1.0
        a_val = _clip(float(a_req) / 10.0, 0, 2) if not is_inf else 2.0
        ttc = ed.get("ttc")
        ttc_none = 0.0 if ttc is not None else 1.0
        ttc_val = _clip(float(ttc) / 5.0, 0, 2) if ttc is not None else 2.0
        gap = ed.get("gap")
        gap_val = _clip(float(gap) / 50.0, -1, 2) if gap is not None else 1.0
        crit = _clip(float(ed.get("criticality", 0)), -0.5, 1.5)
        dist = _clip(float(ed.get("distance", 0)) / 50.0, 0, 2)
        is_pair = 1.0 if (a in pair_set and b in pair_set) else 0.0
        feat = [
            *[1.0 if rel == r else 0.0 for r in RELATIONS],
            *[1.0 if lvl == l else 0.0 for l in LEVELS],
            a_val, is_inf, ttc_val, ttc_none, gap_val, crit, dist, is_pair,
        ]
        e[i, j] = feat
        e[j, i] = feat
        emask[i, j] = emask[j, i] = 1.0
        edge_list.append((i, j))
    # 全局
    a_vals = [ed.get("a_req") for ed in (graph.get("edges") or [])]
    finite = [float(v) for v in a_vals if v is not None and math.isfinite(float(v))]
    min_a = min(finite) if finite else 10.0
    phi = 1.0 - min(1.5, min_a / 8.0) if finite else -0.5
    g = np.array([
        _clip(min_a / 10.0, 0, 2),
        _clip(phi, -1, 2),
        _clip(len(nodes) / 4.0, 0, 2),
        _clip(frame / 60.0, 0, 2),
        _clip(len(edge_list) / 4.0, 0, 2),
    ], dtype=np.float32)
    return {"x": x, "node_mask": node_mask, "e": e, "edge_mask": emask, "g": g,
            "n": np.array([min(n, MAX_NODES)], dtype=np.int64),
            "keys": keys}


class EdgeMP(nn.Module):
    """一层边条件消息传递：m_ij = MLP([h_i,h_j,e_ij])，h_i' = MLP([h_i, Σm_ij])。"""

    def __init__(self, hidden: int = 64, edge_dim: int = EDGE_DIM, dropout: float = 0.1):
        super().__init__()
        self.msg = nn.Sequential(
            nn.Linear(2 * hidden + edge_dim, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.ReLU())
        self.upd = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h, e, node_mask, edge_mask):
        # h: [B,N,H], e: [B,N,N,E]
        n = h.shape[1]
        hi = h.unsqueeze(2).expand(-1, -1, n, -1)
        hj = h.unsqueeze(1).expand(-1, n, -1, -1)
        m = self.msg(torch.cat([hi, hj, e], dim=-1))          # [B,N,N,H]
        m = m * edge_mask.unsqueeze(-1)
        agg = m.sum(dim=2)                                    # [B,N,H]
        out = self.upd(torch.cat([h, agg], dim=-1))
        h = self.norm(h + out)
        return h * node_mask.unsqueeze(-1)


class GraphHazardNet(nn.Module):
    def __init__(self, hidden: int = 64, node_dim: int = NODE_DIM,
                 edge_dim: int = EDGE_DIM, global_dim: int = GLOBAL_DIM,
                 layers: int = 2, dropout: float = 0.15):
        super().__init__()
        self.node_enc = nn.Sequential(nn.Linear(node_dim, hidden), nn.ReLU())
        self.edge_enc = nn.Sequential(nn.Linear(edge_dim, hidden), nn.ReLU())
        self.layers = nn.ModuleList([EdgeMP(hidden, hidden, dropout) for _ in range(layers)])
        self.head = nn.Sequential(
            nn.Linear(2 * hidden + global_dim, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x, e, g, node_mask, edge_mask):
        h = self.node_enc(x) * node_mask.unsqueeze(-1)
        ee = self.edge_enc(e) * edge_mask.unsqueeze(-1)
        for layer in self.layers:
            h = layer(h, ee, node_mask, edge_mask)
        denom = node_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean = h.sum(dim=1) / denom
        mx = (h + (1.0 - node_mask.unsqueeze(-1)) * -1e9).max(dim=1).values
        z = torch.cat([mean, mx, g], dim=-1)
        return self.head(z).squeeze(-1)


# --------------------------------------------------------------------------- 推理
_MODEL_CACHE: Dict[str, Any] = {}


def model_path() -> str:
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(root, "pretrained", "kg_graph_model.pt")


def metrics_path() -> str:
    return model_path().replace(".pt", ".json")


def load_model(device: str = "cpu"):
    if torch is None:
        return None, None
    key = model_path()
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key], _MODEL_CACHE.get(key + ":meta")
    if not os.path.exists(key):
        return None, None
    ckpt = torch.load(key, map_location=device, weights_only=False)
    cfg = ckpt.get("config") or {}
    model = GraphHazardNet(**{k: v for k, v in cfg.items() if k in
                              ("hidden", "node_dim", "edge_dim", "global_dim", "layers", "dropout")})
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    meta = ckpt.get("meta") or {}
    _MODEL_CACHE[key] = model
    _MODEL_CACHE[key + ":meta"] = meta
    return model, meta


def model_metrics() -> Dict[str, Any]:
    p = metrics_path()
    if os.path.exists(p):
        try:
            return json.load(open(p))
        except Exception:  # noqa: BLE001
            pass
    return {}


@torch.no_grad() if torch is not None else (lambda f: f)
def predict_graph(graph: Dict[str, Any], pair: Optional[Sequence[str]] = None,
                  frame: int = 0) -> Optional[float]:
    model, _ = load_model()
    if model is None:
        return None
    t = graph_to_tensors(graph, pair, frame)
    x = torch.from_numpy(t["x"]).unsqueeze(0)
    e = torch.from_numpy(t["e"]).unsqueeze(0)
    g = torch.from_numpy(t["g"]).unsqueeze(0)
    nm = torch.from_numpy(t["node_mask"]).unsqueeze(0)
    em = torch.from_numpy(t["edge_mask"]).unsqueeze(0)
    logit = model(x, e, g, nm, em)
    return float(torch.sigmoid(logit).item())
