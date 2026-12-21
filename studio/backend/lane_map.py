"""轻量车道/路权事实源：把 waymo_map 的车道几何投影到主体上。

用途（KG 的 T3 规则层）：
  * `in_lane`：主体在哪个车道、横向偏移、与车道朝向差；
  * `must_yield` / `yield_violated`：启发式路权——若 A 的车道经 successor 汇入 B 的车道
    （A 在合流/入口上游），则 A 应让 B；若此时 A 对 B 的 a_req 已进入 danger，则记违反。

注意：这是**启发式**，没有信号灯/让行标志的语义；只用于给 KG 补结构，
不用于真实责任判定。无地图的场景返回 None，调用方自动跳过。
"""
from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_CACHE: Dict[str, Optional["LaneMap"]] = {}


class LaneMap:
    def __init__(self, scene_path: str):
        import waymo_map
        m = waymo_map.load_scene_map(scene_path)
        if not m:
            raise ValueError("no map")
        self.map = m
        self.lanes: Dict[str, Dict[str, Any]] = {}
        for lid, l in (m.get("lanes") or {}).items():
            pts = np.asarray(l.get("pts") or [], dtype=np.float64)
            if len(pts) < 2:
                continue
            self.lanes[str(lid)] = {
                "id": str(lid), "pts": pts[:, [0, 2]],
                "speed_limit": float(l.get("speed_limit_mph") or 0.0) * 0.44704,
                "lane_type": l.get("lane_type") or "",
            }
        # 车道图：successor / neighbor
        self.succ: Dict[str, set] = {}
        self.nbr: Dict[str, set] = {}
        for e in (m.get("lane_graph_info") or {}).get("edges") or []:
            a, b = str(e.get("from")), str(e.get("to"))
            (self.succ if e.get("kind") == "successor" else self.nbr).setdefault(a, set()).add(b)

    def nearest(self, pos: np.ndarray, max_dist: float = 8.0) -> Optional[Dict[str, Any]]:
        best = None
        xz = np.asarray(pos, dtype=np.float64)[[0, 2]] if len(pos) >= 3 else np.asarray(pos, dtype=np.float64)
        for lid, l in self.lanes.items():
            pts = l["pts"]
            d = np.linalg.norm(pts - xz, axis=1)
            j = int(np.argmin(d))
            if d[j] > max_dist:
                continue
            if best is None or d[j] < best["dist_m"]:
                j0, j1 = max(0, j - 1), min(len(pts) - 1, j + 1)
                tangent = pts[j1] - pts[j0]
                n = float(np.linalg.norm(tangent))
                if n < 1e-6:
                    continue
                tangent = tangent / n
                lat = np.array([tangent[1], -tangent[0]])
                lateral = float(np.dot(xz - pts[j], lat))
                heading = math.degrees(math.atan2(tangent[0], tangent[1]))
                best = {"lane_id": lid, "dist_m": float(d[j]), "lateral_m": lateral,
                        "lane_heading_deg": heading, "lane_speed_limit_mps": l["speed_limit"]}
        return best

    def downstream(self, lane_id: str, hops: int = 2) -> set:
        seen = {str(lane_id)}
        frontier = {str(lane_id)}
        for _ in range(max(1, hops)):
            nxt = set()
            for x in frontier:
                nxt |= self.succ.get(x, set())
            nxt -= seen
            if not nxt:
                break
            seen |= nxt
            frontier = nxt
        return seen - {str(lane_id)}

    def relation(self, a: str, b: str, hops: int = 2) -> Tuple[bool, int]:
        """A 的车道是否汇入 B 的车道（A 应让 B）；返回 (must_yield, hops)。"""
        if a == b:
            return False, 0
        d = self.downstream(a, hops)
        if b in d:
            return True, 1
        # B 在上游、A 在下游 → A 有路权（B 应让 A）
        return False, 0


def get_lane_map(scene_path: str) -> Optional[LaneMap]:
    key = os.path.abspath(scene_path)
    if key in _CACHE:
        return _CACHE[key]
    try:
        lm = LaneMap(key)
    except Exception:  # noqa: BLE001
        lm = None
    _CACHE[key] = lm
    return lm
