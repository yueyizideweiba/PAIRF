# -*- coding: utf-8 -*-
"""HighD Lanelet2 loader: highD maps use local lat/lon near (0,0), not UTM.

The third-party highD OSM files encode a local schematic map. We fit a linear
lon/lat -> LevelX x/z transform to the recording bounds; this is an
**approximate** lane graph, explicitly marked as such.
"""
from __future__ import annotations

import functools
import os
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _resample(points: np.ndarray, n: int = 12) -> np.ndarray:
    if len(points) < 2:
        return points
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 1e-9:
        return np.repeat(points[:1], n, axis=0)
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, points[:, 0]),
                     np.interp(t, s, points[:, 1])], axis=1)


@functools.lru_cache(maxsize=16)
def _parse_fit(path: str, x0: float, x1: float, z0: float, z1: float) -> Dict[str, Any]:
    root = ET.parse(path).getroot()
    raw = {}
    for nd in root.findall("node"):
        try:
            raw[nd.attrib["id"]] = (float(nd.attrib["lat"]), float(nd.attrib["lon"]))
        except Exception:  # noqa: BLE001
            continue
    if not raw:
        return {"lanes": [], "path": path, "fit": None}
    lats = [v[0] for v in raw.values()]
    lons = [v[1] for v in raw.values()]
    la0, la1 = min(lats), max(lats)
    lo0, lo1 = min(lons), max(lons)
    def conv(lat, lon):
        x = x0 + (lon - lo0) / max(1e-12, lo1 - lo0) * (x1 - x0)
        z = z0 + (lat - la0) / max(1e-12, la1 - la0) * (z1 - z0)
        return float(x), float(z)
    nodes = {k: conv(*v) for k, v in raw.items()}
    ways = {}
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
        lid, rid = members.get("left"), members.get("right")
        if not lid or not rid or lid not in ways or rid not in ways:
            continue
        left = np.asarray([nodes[r] for r in ways[lid]], dtype=np.float64)
        right = np.asarray([nodes[r] for r in ways[rid]], dtype=np.float64)
        if len(left) < 2 or len(right) < 2:
            continue
        n = max(2, min(24, max(len(left), len(right))))
        lr, rr = _resample(left, n), _resample(right, n)
        center = (lr + rr) / 2.0
        lanes.append({"lane_id": str(rel.attrib.get("id")),
                      "centerline": center.round(3).tolist(),
                      "left": lr.round(3).tolist(), "right": rr.round(3).tolist(),
                      "width_m": round(float(np.mean(np.linalg.norm(lr - rr, axis=1))), 3),
                      "subtype": tags.get("subtype"),
                      "one_way": tags.get("one_way") == "yes"})
    return {"schema": "highd-lanelet2-fit/1.0", "path": path, "lanes": lanes,
            "fit": {"x0": x0, "x1": x1, "z0": z0, "z1": z1,
                    "lat": [la0, la1], "lon": [lo0, lo1]}}


def load_highd_lanelet(dataset_dir: str, location_id: int,
                       x_range: Tuple[float, float], z_range: Tuple[float, float]
                       ) -> Optional[Dict[str, Any]]:
    path = os.path.join(dataset_dir, "lanelets", "highD_%d.osm" % int(location_id))
    if not os.path.isfile(path):
        return None
    return _parse_fit(path, float(x_range[0]), float(x_range[1]),
                      float(z_range[0]), float(z_range[1]))
