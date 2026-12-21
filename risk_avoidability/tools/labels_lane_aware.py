#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""车道感知的危险标签：未来 3 s 内 ego 与任一参与者的**可达面间距**。

旧标签是"3 s 内中心距 < 6 m"。在高速/匝道场景里，邻道并排行驶的中心距
本身就是 3.5–4 m，于是"邻道平行"会被记为危险，"同车道前车减速"反而不一定
被记为危险——标签与碰撞风险不同构，任何接近型检测器都会在它上面虚高。

这里换成与边界同一个几何：把参与者投影到 ego 的随动坐标系，只有横向
包围盒重叠时才有面间距；取未来 3 s 的最小值。默认阈值 1.0 m。

产物：runs/kg_cases/labels_lane.json
      {dataset: {case_key: {frame: gap_m}}}
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG, levelx_adapter as LA  # noqa: E402


def _yaw(st):
    h = st.get("heading")
    if h is not None:
        try:
            h = float(h)
            # 与 levelx_adapter 一致：inD/rounD/exiD 原始为度
            if abs(h) > 6.5:
                h = math.radians(h)
            return h
        except Exception:  # noqa: BLE001
            pass
    vx, vz = float(st.get("vx") or 0.0), float(st.get("vz") or 0.0)
    return math.atan2(vx, vz) if (abs(vx) + abs(vz)) > 1e-6 else 0.0


def _gap_at(ego_st, oth_st, dt_step):
    """单步随动坐标面间距；横向不重叠返回 inf。输入是原始轨迹字典。"""
    ex, ez = float(ego_st["x"]), float(ego_st["z"])
    ox, oz = float(oth_st["x"]), float(oth_st["z"])
    yaw = _yaw(ego_st)
    fx, fz = math.sin(yaw), math.cos(yaw)
    lon = (ox - ex) * fx + (oz - ez) * fz
    lat = (ox - ex) * fz - (oz - ez) * fx
    we, wo = float(ego_st.get("width") or 1.8), float(oth_st.get("width") or 1.8)
    le, lo = float(ego_st.get("length") or 4.5), float(oth_st.get("length") or 4.5)
    if abs(lat) - 0.5 * (we + wo) > 0.30:
        return float("inf")
    return max(0.0, abs(lon) - 0.5 * (le + lo))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "kg_cases", "labels_lane.json"))
    ap.add_argument("--horizon-s", type=float, default=3.0)
    ap.add_argument("--datasets", nargs="+", default=["highD", "exiD", "inD", "rounD"])
    a = ap.parse_args()
    cfg = C.load_config()
    out = {}
    for ds in a.datasets:
        ddir = REG.resolve_data_dir(ds, cfg)
        case_doc = json.load(open(os.path.join(ROOT, "runs", "paper", "%s.json" % ds),
                                  encoding="utf-8"))
        out[ds] = {}
        for c in case_doc["cases"]:
            rid, ego = int(c["recording"]), int(c["ego"])
            rec = LA.read_recording(ds, ddir, rid)
            tracks = rec["tracks"]
            fps = float(rec.get("fps") or 25.0)
            fut = int(round(a.horizon_s * fps))
            key = "r%d_%s" % (rid, ego)
            # 只算案例窗口内的帧（runs/paper 的 case tracks 就是 250 帧窗口）
            frames = sorted(int(x[0]) for x in c["tracks"].get(str(ego), []))
            if not frames:
                continue
            lab = {}
            for f in frames:
                e0 = tracks[ego][f]
                best = float("inf")
                for pid, tr in tracks.items():
                    if int(pid) == ego:
                        continue
                    for k in range(0, fut + 1, 2):
                        o = tr.get(f + k)
                        e = tracks[ego].get(f + k)
                        if o is None or e is None:
                            continue
                        g = _gap_at(e, o, k)
                        if g < best:
                            best = g
                            if best <= 0.05:
                                break
                    if best <= 0.05:
                        break
                lab[f] = (None if not math.isfinite(best) else round(best, 3))
            out[ds][key] = lab
            print(ds, key, "frames", len(lab),
                  "haz(<1m)", sum(1 for v in lab.values() if v is not None and v < 1.0))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print("→", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
