# -*- coding: utf-8 -*-
"""最小合成夹具（Stage 0）：六类几何关系，只用于单元测试，**不冒充真实实验**。

约定与 `phase_zones` 一致：世界坐标地面平面 (x, z)，y 向上；yaw 绕 +y，
前向 = (sin yaw, cos yaw)；主车在原点朝 +z，对方在与主车同一条纵向轴上。

六类
----
1. `no_conflict`    ：对方在前方且更快，永不相遇 → safe
2. `straight_approach`：同向缓慢接近，4 s 内无接触、THW 正常 → safe
3. `comfort_brake` ：对方静止、间距让"舒适制动"刚好够 → warning
4. `emergency_only`：只有紧急制动够（舒适不够、转向也不够）→ danger
5. `unavoidable`   ：紧急+转向都不够 → occurrence
6. `already_contact`：包围盒已重叠 → impact

期望相态是**旧链路（legacy_pairwise_v1）**的结论；新链路接进来后这些期望值要另存一套，
不得复用本文件的 `expect_zone` 当新标准。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

EGO_DIMS = [2.0, 1.7, 4.5]
OTHER_DIMS = [2.0, 1.7, 4.5]


def pose(x: float, z: float, yaw: float = 0.0):
    import numpy as np
    c, s = math.cos(yaw), math.sin(yaw)
    m = np.eye(4, dtype=np.float64)
    m[0, 0], m[0, 2] = c, s
    m[2, 0], m[2, 2] = -s, c
    m[0, 3], m[2, 3] = float(x), float(z)
    return m


def _case(name: str, ego_z: float, ego_v: float, other_x: float, other_z: float,
          other_v: float, expect_zone: str, why: str) -> Dict[str, Any]:
    return {
        "name": name,
        "ego": {"pose": pose(0.0, ego_z), "vel": [0.0, 0.0, ego_v], "acc": [0.0, 0.0, 0.0],
                "dims": list(EGO_DIMS)},
        "other": {"pose": pose(other_x, other_z), "vel": [0.0, 0.0, other_v],
                  "acc": [0.0, 0.0, 0.0], "dims": list(OTHER_DIMS), "cls": "vehicle"},
        "expect_zone": expect_zone,
        "why": why,
    }


def cases() -> List[Dict[str, Any]]:
    """六个夹具（参数选择见 `why`）。"""
    return [
        _case("no_conflict", 0.0, 12.0, 0.0, 80.0, 15.0, "safe",
              "对方在前方且更快，间距随时间增大"),
        _case("straight_approach", 0.0, 12.0, 0.0, 30.0, 11.0, "safe",
              "同向缓慢接近：闭合 1 m/s，4 s 内追不上，THW 约 2.3 s"),
        _case("comfort_brake", 0.0, 12.0, 0.0, 40.0, 0.0, "warning",
              "对方静止：a_req ≈ 2.7 m/s² ≤ 舒适 3.0"),
        _case("emergency_only", 0.0, 12.0, 0.0, 24.0, 0.0, "danger",
              "对方静止：a_req ≈ 6.5 m/s²，超舒适、仍在紧急 8.0 内"),
        _case("unavoidable", 0.0, 12.0, 0.0, 15.0, 0.0, "occurrence",
              "对方静止且太近：制动与转向都不够"),
        _case("already_contact", 0.0, 12.0, 0.0, 3.0, 0.0, "impact",
              "包围盒已重叠（中心距 3 m < 半长之和 4.5 m）"),
    ]


def by_name(name: str) -> Dict[str, Any]:
    for c in cases():
        if c["name"] == name:
            return c
    raise KeyError(name)


def pair_args(case: Dict[str, Any]) -> Tuple[Any, ...]:
    """给 `phase_zones.analyze_pair` 的位置参数（不含 params）。速度/加速度转成 ndarray。"""
    import numpy as np
    e, o = case["ego"], case["other"]
    return (e["pose"], np.asarray(e["vel"], dtype=np.float64),
            np.asarray(e["acc"], dtype=np.float64), list(e["dims"]),
            o["pose"], np.asarray(o["vel"], dtype=np.float64),
            np.asarray(o["acc"], dtype=np.float64), list(o["dims"]),
            o.get("cls", "vehicle"))
