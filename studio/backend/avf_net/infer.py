# -*- coding: utf-8 -*-
"""M2 推理：把 `pretrained/avf_mode_prior.pt` 接成"逐帧、逐参与者的 6 路模态先验"。

与判据的关系
------------
`phase_zones` 里 `params["mode_prior_model"]` 给到权重路径时，时间线每帧算一次
`{参与者: [p_keep, p_brake_comf, p_brake_hard, p_accel, p_cut_in, p_turn]}`，
逐对传给 `analyze_pair(prior=...)`，替换 `mode_set` 的常数表。关掉即回退常数表。

失败语义：缺权重、torch 不可用、图构不出来 → 返回 None，调用方用常数表（不报错）。
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

_CACHE: Dict[str, Any] = {"path": None, "model": None, "err": None}


def _model(path: str):
    if _CACHE.get("path") == path and (_CACHE.get("model") is not None or _CACHE.get("err")):
        return _CACHE.get("model")
    try:
        import torch
        from avf_net.graph_encoder import AVFNet
        ck = torch.load(path, map_location="cpu")
        m = AVFNet(d=int(ck.get("d", 64)))
        m.load_state_dict(ck["state_dict"])
        m.eval()
        _CACHE.update({"path": path, "model": m, "err": None})
        return m
    except Exception as exc:  # noqa: BLE001
        _CACHE.update({"path": path, "model": None, "err": repr(exc)})
        return None


def priors_for(source, frame: int, keys: Sequence[Any], path: Optional[str],
               hist: int = 10) -> Optional[Dict[Any, List[float]]]:
    """返回 `{key: 6 路概率}`；不可用时 None。"""
    if not path or not os.path.isfile(str(path)):
        return None
    model = _model(str(path))
    if model is None:
        return None
    try:
        import torch
        from avf_net.dataset import build_one
        seq_nodes, seq_edges, order = build_one(source, int(frame), list(keys), hist=hist)
        if not order:
            return None
        from avf_net.graph_encoder import make_graph
        seq = [make_graph(n, e) for n, e in zip(seq_nodes, seq_edges)]
        with torch.no_grad():
            logits = model(seq, None)
        prob = torch.softmax(logits, dim=-1).numpy()
        if prob.shape[0] != len(order):
            return None
        return {k: [float(x) for x in prob[i]] for i, k in enumerate(order)}
    except Exception:  # noqa: BLE001
        return None
