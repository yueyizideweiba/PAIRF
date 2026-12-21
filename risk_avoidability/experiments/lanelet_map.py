# -*- coding: utf-8 -*-
"""Lanelet2 / OSM map loader for inD and rounD.

The LevelX packages ship Lanelet2 `.osm` files under `<dataset>/lanelets/`.
We only need the lane geometry/topology for the graph/occlusion layer; this
module converts lat/lon to the local UTM zone used by LevelX.
"""
from __future__ import annotations

import functools
import math
import os
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _utm(lat: float, lon: float) -> Tuple[float, float]:
    from pyproj import Transformer
    # inD/rounD are in Germany (UTM 32N); fall back to a local tangent plane.
    try:
        tr = Transformer.from_crs(4326, 32632, always_xy=True)
        x, y = tr.transform(lon, lat)
        return float(x), float(y)
    except Exception:  # pragma: no cover
        r = 6378137.0
        return (math.radians(lon) * r * math.cos(math.radians(lat)),
                math.radians(lat) * r)


def _resample(points: np.ndarray, n: int = 12) -> np.ndarray:
    if len(points) < 2:
        return points
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 1e-9:
        return np.repeat(points[:1], n, axis=0)
    t = np.linspace(0.0, s[-1], n)
    x = np.interp(t, s, points[:, 0])
    y = np.interp(t, s, points[:, 1])
    return np.stack([x, y], axis=1)


@functools.lru_cache(maxsize=16)
def _parse(path: str) -> Dict[str, Any]:
    root = ET.parse(path).getroot()
    nodes: Dict[str, Tuple[float, float]] = {}
    for nd in root.findall("node"):
        try:
            nodes[nd.attrib["id"]] = _utm(float(nd.attrib["lat"]), float(nd.attrib["lon"]))
        except Exception:  # noqa: BLE001
            continue
    ways: Dict[str, List[str]] = {}
    for way in root.findall("way"):
        refs = [n.attrib["ref"] for n in way.findall("nd") if n.attrib.get("ref") in nodes]
        if refs:
            ways[way.attrib["id"]] = refs
    lanes = []
    for rel in root.findall("relation"):
        tags = {t.attrib.get("k"): t.attrib.get("v") for t in rel.findall("tag")}
        if tags.get("type") != "lanelet":
            continue
        members = {m.attrib.get("role"): m.attrib.get("ref")
                   for m in rel.findall("member") if m.attrib.get("type") == "way"}
        left_id, right_id = members.get("left"), members.get("right")
        if not left_id or not right_id or left_id not in ways or right_id not in ways:
            continue
        left = np.asarray([nodes[r] for r in ways[left_id]], dtype=np.float64)
        right = np.asarray([nodes[r] for r in ways[right_id]], dtype=np.float64)
        if len(left) < 2 or len(right) < 2:
            continue
        n = max(2, min(24, max(len(left), len(right))))
        lr = _resample(left, n)
        rr = _resample(right, n)
        center = (lr + rr) / 2.0
        width = float(np.mean(np.linalg.norm(lr - rr, axis=1)))
        lanes.append({"lane_id": str(rel.attrib.get("id")),
                      "centerline": center.round(3).tolist(),
                      "left": lr.round(3).tolist(), "right": rr.round(3).tolist(),
                      "width_m": round(width, 3),
                      "subtype": tags.get("subtype"),
                      "one_way": tags.get("one_way") == "yes",
                      "location": tags.get("location")})
    return {"schema": "lanelet2-osm/1.0", "path": path, "lanes": lanes,
            "n_nodes": len(nodes), "n_ways": len(ways), "n_lanes": len(lanes)}


def _shift(m: Dict[str, Any], origin: Optional[Tuple[float, float]]) -> Dict[str, Any]:
    """UTM → LevelX 局部坐标（减 xUtmOrigin/yUtmOrigin）。"""
    if origin is None or m is None:
        return m
    ox, oy = float(origin[0]), float(origin[1])
    lanes = []
    for lane in m["lanes"]:
        ln = dict(lane)
        for key in ("centerline", "left", "right"):
            if ln.get(key):
                ln[key] = [[round(float(p[0]) - ox, 3), round(float(p[1]) - oy, 3)]
                           for p in ln[key]]
        lanes.append(ln)
    out = dict(m)
    out["lanes"] = lanes
    out["origin_utm"] = [ox, oy]
    return out


def load_lanelet_map(dataset: str, data_dir: str,
                     location_id: Optional[int],
                     origin: Optional[Tuple[float, float]] = None
                     ) -> Optional[Dict[str, Any]]:
    """Load `<dataset>/lanelets/location<id>.osm`; return None when absent.

    `origin` is the LevelX `xUtmOrigin/yUtmOrigin`; lane geometry is shifted
    from UTM to the local coordinates used by LevelX tracks.
    """
    if location_id is None:
        return None
    base = os.path.abspath(os.path.join(data_dir, "..", "lanelets"))
    path = os.path.join(base, "location%d.osm" % int(location_id))
    if not os.path.isfile(path):
        return None
    m = _parse(path)
    return _shift(m, origin)


def load_exid_lanelet(data_dir: str, location_id: Optional[int],
                      origin: Optional[Tuple[float, float]] = None
                      ) -> Optional[Dict[str, Any]]:
    """exiD 官方 lanelet2：`<dataset>/maps/lanelet2/<locationId>_<city>.osm`。

    exiD 的目录布局与 inD/rounD 不同（不是 `lanelets/location<id>.osm`），
    所以单独一个入口；找不到就返回 None，由 `_lane_map` 退化为近似中心线。
    """
    if location_id is None:
        return None
    base = os.path.abspath(os.path.join(data_dir, "..", "maps", "lanelet2"))
    if not os.path.isdir(base):
        return None
    pref = "%d_" % int(location_id)
    cands = [p for p in sorted(os.listdir(base))
             if p.endswith(".osm") and p.startswith(pref)]
    if not cands:
        return None
    m = _parse(os.path.join(base, cands[0]))
    return _shift(m, origin)


def lane_graph(lanes: List[Dict[str, Any]], max_gap_m: float = 3.0) -> List[Dict[str, Any]]:
    """Endpoint-adjacency successor graph (approximate; no regulatory elements)."""
    out = []
    for i, a in enumerate(lanes):
        ca = a.get("centerline") or []
        if len(ca) < 2:
            continue
        for b in lanes[i + 1:]:
            cb = b.get("centerline") or []
            if len(cb) < 2:
                continue
            d_ab = math.hypot(ca[-1][0] - cb[0][0], ca[-1][1] - cb[0][1])
            d_ba = math.hypot(cb[-1][0] - ca[0][0], cb[-1][1] - ca[0][1])
            if min(d_ab, d_ba) <= max_gap_m:
                out.append({"a": a["lane_id"], "b": b["lane_id"],
                            "type": "successor", "gap_m": round(min(d_ab, d_ba), 3)})
    return out
