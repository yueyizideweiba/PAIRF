#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""risk_baselines 的边界行为自检（无 pytest，直接 python3 跑）。

检查项都是"这个判据按定义必须满足"的性质，而不是对着实现写的回归值：
  1. 正前方同车道接近 → TTC 有限、THW 有限、RSS 余量随间距单调、NC Field > 0；
  2. 同向等速远距 → TTC 为 None（无接触）、RSS 余量 > 0；
  3. 后方来车 → NC Field = 0（DRF 无后向建模，这是它的结构性局限，必须保留）；
  4. 正交交叉冲突 → TTC 有限（二维判据必须认得出），THW 为 None（纵向判据认不出）；
  5. 间距越小，四个"越大越危险"的分数都不减。
"""
from __future__ import annotations

import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.scene_contract import TrackState  # noqa: E402
from tools import risk_baselines as RB  # noqa: E402

DIMS = (1.8, 1.5, 4.5)


def st(tid, x, z, vx, vz, yaw=None):
    if yaw is None:
        yaw = math.atan2(vx, vz) if abs(vx) + abs(vz) > 1e-6 else 0.0
    return TrackState(track_id=tid, frame=0, timestamp=0.0, position=(x, z),
                      velocity=(vx, vz), acceleration=(0.0, 0.0), yaw=yaw,
                      dimensions=DIMS)


def check(name, cond, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + name + ("   " + detail if detail else ""))
    return bool(cond)


def main():
    ok = True
    # 1) 前车慢行，ego 30 m/s 接近，净距 20 m
    ego = st(0, 0.0, 0.0, 0.0, 30.0)
    lead = st(1, 0.0, 24.5, 0.0, 20.0)
    b = RB.all_baselines(ego, [lead])
    ok &= check("跟驰：TTC 有限", b["ttc"] is not None and 1.5 < b["ttc"] < 2.5,
                "ttc=%s" % b["ttc"])
    ok &= check("跟驰：THW 有限", b["thw"] is not None and 0.5 < b["thw"] < 0.8,
                "thw=%.3f" % b["thw"])
    ok &= check("跟驰：RSS 违规（余量<=0）", b["rss"] is not None and b["rss"] <= 0,
                "rss=%.2f" % b["rss"])
    ok &= check("跟驰：RSS 违规帧分数 > 0", b["s_rss"] > 0, "s_rss=%.2f" % b["s_rss"])
    ok &= check("跟驰：NC Field > 0", b["ncf"] > 0, "ncf=%.4f" % b["ncf"])

    # 2) 同向等速、远距
    far = st(2, 0.0, 120.0, 0.0, 30.0)
    b2 = RB.all_baselines(ego, [far])
    ok &= check("等速远距：TTC 为 None", b2["ttc"] is None)
    ok &= check("等速远距：RSS 不构成危险情形", b2["rss"] is None or b2["rss"] > 0,
                "rss=%s" % b2["rss"])
    ok &= check("等速远距：TTC 无接触但分数 < 最小\"会撞\"分数",
                0.0 < b2["s_ttc"] < 0.2, "s_ttc=%.4f" % b2["s_ttc"])

    # 3) 后方快车
    rear = st(3, 0.0, -25.0, 0.0, 40.0)
    b3 = RB.all_baselines(ego, [rear])
    ok &= check("后方来车：NC Field = 0（无后向建模）", b3["ncf"] == 0.0,
                "ncf=%.4f" % b3["ncf"])
    ok &= check("后方来车：TTC 有限（二维判据认得出）",
                b3["ttc"] is not None, "ttc=%s" % b3["ttc"])

    # 4) 正交交叉：ego 沿 +z，他车沿 +x 从右侧驶来，约 2 s 后交会
    ego4 = st(0, 0.0, 0.0, 0.0, 10.0)
    cross = st(4, 20.0, 20.0, -10.0, 0.0)
    b4 = RB.all_baselines(ego4, [cross])
    ok &= check("交叉冲突：TTC 有限", b4["ttc"] is not None, "ttc=%s" % b4["ttc"])
    ok &= check("交叉冲突：THW 为 None（纵向判据认不出）", b4["thw"] is None)

    # 5) 间距单调性
    prev = None
    mono = True
    for gap in (60.0, 40.0, 25.0, 15.0, 8.0):
        bb = RB.all_baselines(ego, [st(9, 0.0, gap + 4.5, 0.0, 20.0)])
        cur = (bb["s_ttc"], bb["s_thw"], bb["s_rss"], bb["s_ncf_decay"])
        if prev is not None:
            mono &= all(c >= p - 1e-9 for c, p in zip(cur, prev))
        prev = cur
    # NC Field 用 decay 变体检查单调性：paper 变体的幅值按原文随弧长二次**增长**，
    # 在"同一前车逐渐逼近"时读数本来就会下降，这是该模型的性质而非实现错误。
    ok &= check("间距变小时 TTC/THW/RSS/NCF(decay) 分数都不减", mono)

    # 6) 相邻车道并排超车不应判 RSS 违规（纵向重叠但横向隔着一条车道）
    ego6 = st(0, 0.0, 0.0, 0.0, 30.0)
    side = st(5, 3.6, 2.0, 0.0, 34.0)
    b6 = RB.all_baselines(ego6, [side])
    ok &= check("相邻车道并排：RSS 不违规", b6["rss"] is not None and b6["rss"] > 0,
                "rss=%.2f" % b6["rss"])

    # 7) 同一几何下，补了反应期加速项的 RSS 所需距离必须更大（基线不被削弱）
    d_new = RB._rss_d_long(30.0, 20.0, RB.RSS_RHO_S, RB.RSS_A_MAX,
                           RB.RSS_B_MIN, RB.RSS_B_MAX)
    d_old = 30.0 * RB.RSS_RHO_S + 30.0 ** 2 / (2 * RB.RSS_B_MIN) - 20.0 ** 2 / (2 * RB.RSS_B_MAX)
    ok &= check("RSS 含反应期加速项后所需距离更大", d_new > d_old,
                "%.1f > %.1f" % (d_new, d_old))

    print("\n全部通过" if ok else "\n存在失败项")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
