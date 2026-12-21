#!/usr/bin/env python
"""从 `scan_cases.py` 已评分的全量候选里**重新挑选**最终案例（不重跑求解器）。

存在的理由：B 段复评很贵（每个候选约 20 s），而"什么样的案例好看"是会反复调的。
扫描结果里的 `all` 已经保存了每个候选的峰值、峰位、相态等指标，重挑只是改筛选
规则，没必要重算。

默认的硬性条件（都是被图逼出来的）：
  * `peak_pos ∈ [lo, hi]` —— 峰值贴在时段两端时，第一行渲染图取不到有代表性的
    时刻，第三行的圆点也会落在轨迹端点上，很难看；
  * `risk_peak ≥ min_peak` —— 全程近零的片段说明不了方法；
  * `saturation ≤ max_sat` —— 长期贴 1.0 是退化解，不是风险刻画；
  * 行为互不相同 —— 每一列讲一个不同的故事。
"""
from __future__ import annotations

import argparse
import json
import sys


def pick(rows, keep, lo, hi, min_peak, max_sat, min_phases, min_neigh=3,
         diverse=True):
    ok = [d for d in rows
          if lo <= d.get("peak_pos", 0.5) <= hi
          and d.get("risk_peak", 0.0) >= min_peak
          and d.get("saturation", 0.0) <= max_sat
          and len(d.get("phases") or []) >= min_phases
          and d.get("n_neigh", 0) >= min_neigh]
    # 排序时额外奖励"看得见的机动"：横向行程越大，第三行轨迹图越有说服力。
    # 只按 total_score 排会挑到"风险峰值高但轨迹几乎是直线"的案例，图上看不出
    # 风险从哪来。
    ok.sort(key=lambda d: -(d["total_score"]
                            + 1.6 * min(d.get("maneuver_m", 0.0) / 3.5, 1.5)))
    out, beh, egos = [], set(), set()
    for d in ok:
        if d["ego"] in egos:
            continue
        if diverse and d["behavior"] in beh:
            continue
        out.append(d)
        beh.add(d["behavior"])
        egos.add(d["ego"])
        if len(out) >= keep:
            break
    for d in ok:                      # 行为去重太严时放宽
        if len(out) >= keep:
            break
        if d["ego"] not in egos:
            out.append(d)
            egos.add(d["ego"])
    return out, len(ok)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--peak-lo", type=float, default=0.25)
    ap.add_argument("--peak-hi", type=float, default=0.78)
    ap.add_argument("--min-peak", type=float, default=0.20)
    ap.add_argument("--max-sat", type=float, default=0.22)
    ap.add_argument("--min-phases", type=int, default=2)
    ap.add_argument("--min-neigh", type=int, default=4,
                    help="场内至少几辆邻车 —— 太少的话第一/三行画面空荡荡")
    a = ap.parse_args()

    for path in a.cases:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
        rows = doc.get("all") or []
        picked, n_ok = pick(rows, a.keep, a.peak_lo, a.peak_hi, a.min_peak,
                            a.max_sat, a.min_phases, a.min_neigh)
        if len(picked) < a.keep:      # 条件太苛刻时逐级放宽，保证总能出图
            picked, n_ok = pick(rows, a.keep, a.peak_lo - 0.12, a.peak_hi + 0.12,
                                a.min_peak * 0.5, min(a.max_sat + 0.2, 1.0), 1,
                                max(a.min_neigh - 2, 0))
        doc["picked"] = picked
        doc["repick"] = {"peak_range": [a.peak_lo, a.peak_hi],
                         "min_peak": a.min_peak, "max_sat": a.max_sat,
                         "n_eligible": n_ok, "n_all": len(rows)}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, ensure_ascii=False, indent=1)
        print("%s：%d/%d 合格，选中 %d" % (doc["dataset"], n_ok, len(rows), len(picked)))
        for d in picked:
            print("   rec=%d ego=%-5d %-34s peak=%.2f pos=%.2f sat=%.2f n=%d %s"
                  % (d["recording"], d["ego"], d["behavior"], d["risk_peak"],
                     d["peak_pos"], d["saturation"], d.get("n_neigh", 0),
                     "/".join(d["phases"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
