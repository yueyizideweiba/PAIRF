# -*- coding: utf-8 -*-
"""事件 → 模态后验（I15.3）：把观测到的行为证据转成模态概率的更新。

为什么需要它
------------
`mode_set` 的先验是**场景级的**（同向/对向/车道宽…），但运行中还会拿到**逐帧行为证据**：
"对方已经横向移动了 1.2 m"、"刹车灯亮了"、"打了左转灯"。这些都是对某个模态的
直接支持，应该按贝叶斯更新进 `p_m`，而不是只改先验表。

与规格的关系（§I15.3）：先验来自 I13-A 的标定表，似然来自这里的证据模型；
`kg_pipeline.fuse_lrp(fusion_mode="prior")` 用它替代"事件平移分位数"，避免双重计数。

退化语义（T34）：模态集退化（单 keep）或证据为空时，`update_posterior` **不改变任何输出**。
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from mode_set import Mode, normalize

# 每个模态对各类证据的"期望观测"；似然用高斯（σ 见下），证据缺失 = 中性（似然 1）
_EXPECT = {
    #  name        lateral_m   brake_light  turn_signal  accel_sign
    "keep":       (0.0,        0.0,         0.0,         0.0),
    "brake_comf": (0.0,        1.0,         0.0,        -1.0),
    "brake_hard": (0.0,        1.0,         0.0,        -1.0),
    "accel":      (0.0,        0.0,         0.0,         1.0),
    "cut_in":     (1.0,        0.0,         0.5,        -0.5),
    "turn":       (0.4,        0.0,         1.0,         0.0),
}
SIGMA_LAT_M = 1.0
SIGMA_SIGNAL = 0.5
SIGMA_ACCEL = 0.8


def _likelihood(mode_name: str, ev: Dict[str, Any]) -> float:
    """单个模态对一条证据的似然；缺的字段跳过（中性）。"""
    exp = _EXPECT.get(mode_name)
    if exp is None:
        return 1.0
    e_lat, e_brake, e_turn, e_acc = exp
    like = 1.0
    if ev.get("lateral_m") is not None:
        z = (float(ev["lateral_m"]) - e_lat) / SIGMA_LAT_M
        like *= math.exp(-0.5 * z * z)
    if ev.get("brake_light") is not None:
        z = (float(bool(ev["brake_light"])) - e_brake) / SIGMA_SIGNAL
        like *= math.exp(-0.5 * z * z)
    if ev.get("turn_signal") is not None:
        # 证据取 {-1,0,+1}（右/无/左），模态期望取 {0,0.5,1}；按"有没有打灯"匹配
        z = (float(abs(float(ev["turn_signal"]))) - e_turn) / SIGMA_SIGNAL
        like *= math.exp(-0.5 * z * z)
    if ev.get("accel_sign") is not None:
        z = (float(ev["accel_sign"]) - e_acc) / SIGMA_ACCEL
        like *= math.exp(-0.5 * z * z)
    return float(max(1e-12, like))


def update_posterior(modes: Sequence[Mode], evidence: Optional[Dict[str, Any]],
                     params: Optional[Dict[str, Any]] = None
                     ) -> Tuple[List[Mode], Dict[str, Any]]:
    """按证据做一次贝叶斯更新，返回 (新模态集, 诊断信息)。

    退化（`len(modes)==1` 且是 keep）或证据为空 → **原样返回**（T34）。
    温度 `param["posterior_temperature"]` 控制更新强度（1 = 标准贝叶斯；
    <1 更保守，>1 更激进），供消融。
    """
    p = dict(params or {})
    info: Dict[str, Any] = {"updated": False, "n_evidence": 0}
    ms = list(modes or [])
    if len(ms) <= 1 or not evidence:
        return ms, info
    ev = {k: v for k, v in (evidence or {}).items() if v is not None}
    if not ev:
        return ms, info
    info["n_evidence"] = len(ev)
    temp = max(1e-3, float(p.get("posterior_temperature", 1.0)))
    post = []
    for m in ms:
        like = _likelihood(m.name, ev) ** (1.0 / temp)
        post.append(float(m.prob) * like)
    tot = sum(post)
    if not (tot > 0.0):
        return ms, info
    from dataclasses import replace as _replace
    out = [_replace(m, prob=q / tot) for m, q in zip(ms, post)]
    out = normalize(out)
    info.update({"updated": True,
                 "map_mode": max(out, key=lambda m: m.prob).name,
                 "evidence": {k: (round(float(v), 3) if isinstance(v, (int, float)) else v)
                              for k, v in ev.items()}})
    return out, info


def evidence_from_states(prev, cur, dt: float, params: Optional[Dict[str, Any]] = None
                         ) -> Dict[str, Any]:
    """从相邻两帧的 State（或位姿）抽一份证据：横向位移 / 加速度符号。

    只给**能用几何算出来**的证据；刹车灯/转向灯需要感知输入，缺省不给（中性）。
    """
    p = dict(params or {})
    try:
        d = (np.asarray(cur.pos, dtype=np.float64) - np.asarray(prev.pos, dtype=np.float64))
        fwd = np.asarray(prev.fwd, dtype=np.float64)
        lat = np.asarray([fwd[1], -fwd[0]], dtype=np.float64)
        lateral = float(np.dot(d, lat))
        v0 = float(np.linalg.norm(prev.vel))
        v1 = float(np.linalg.norm(cur.vel))
        acc = (v1 - v0) / max(1e-6, float(dt))
        return {"lateral_m": round(lateral, 3),
                "accel_sign": int(np.sign(acc)) if abs(acc) > 0.3 else 0}
    except Exception:  # noqa: BLE001
        return {}
