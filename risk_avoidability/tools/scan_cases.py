#!/usr/bin/env python
"""扫描数据集，挑出适合做论文配图的案例（A 段几何预筛 + B 段求解器复评）。

用法：
  python3 tools/scan_cases.py --dataset highD --recordings 1 2 3 \
      --checkpoint runs/models/qtp.pt --conformal runs/models/conformal_qtp.json \
      --out runs/paper/cases_highD.json

挑选标准（与 RiskNet Fig.7–9 的取材逻辑一致）：
  * ego 有明确可叙述的行为（变道 / 转弯 / 进出环岛 / 跟车减速）；
  * 风险曲线**波动大且有明显单峰**，峰值不贴在时段边缘（否则第一行渲染图没法取到
    有代表性的时刻）；
  * 相态不单一（能体现四级分级确实在动）；
  * 周边车辆 3–8 辆（太少没戏，太多渲染图会糊）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG  # noqa: E402
from experiments.prediction import conformal as CF  # noqa: E402
from tools import paper_cases as PC  # noqa: E402


def score_b(series, frames_start: int, frames_len: int) -> dict:
    """B 段打分：风险曲线"讲不讲得出故事"。"""
    if len(series) < 8:
        return {"score": -1.0}
    v = np.asarray([float(s["p_hit0"]) for s in series])
    peak, std = float(v.max()), float(v.std())
    prom = float(v.max() - np.median(v))
    i = int(np.argmax(v))
    pos = i / max(len(v) - 1, 1)
    # 峰值落在时段中部 15%–85% 才好取渲染时刻
    center = 1.0 if 0.15 <= pos <= 0.85 else max(0.0, 1.0 - 3.0 * min(abs(pos - 0.15),
                                                                     abs(pos - 0.85)))
    phases = {s["phase"] for s in series}
    # 峰值过饱和（长期贴 1.0）说明是退化解，不是好案例
    sat = float((v > 0.97).mean())
    sc = (2.0 * float(np.clip(peak / 0.6, 0, 1.5))
          + 2.0 * float(np.clip(prom / 0.5, 0, 1.5))
          + 1.5 * float(np.clip(std / 0.2, 0, 1.5))
          + 1.2 * center
          + 0.8 * (len(phases) - 1)
          - 3.0 * float(np.clip((sat - 0.15) / 0.3, 0, 1.5)))
    return {"score": round(sc, 3), "risk_peak": round(peak, 4),
            "risk_std": round(std, 4), "risk_prominence": round(prom, 4),
            "peak_frame": int(series[i]["frame"]), "peak_pos": round(pos, 3),
            "saturation": round(sat, 3), "phases": sorted(phases),
            "n_samples": len(series)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--recordings", type=int, nargs="+", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--conformal", default=None)
    ap.add_argument("--window", type=int, default=250, help="案例时长（帧）")
    ap.add_argument("--geo-top", type=int, default=6, help="每个 recording 进入 B 段的数量")
    ap.add_argument("--scan-stride", type=int, default=6, help="B 段抽帧步长（提速用）")
    ap.add_argument("--keep", type=int, default=3, help="最终保留几个案例")
    ap.add_argument("--append", action="store_true",
                    help="与 --out 已有文件里的候选合并（扩充候选池，不重算旧的）")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cfg = C.load_config()
    dd = REG.resolve_data_dir(a.dataset, cfg)
    cal = CF.load(a.conformal) if a.conformal else None
    predict = PC.make_predictor(a.checkpoint)

    scored = []
    for rid in a.recordings:
        print("== %s recording %d：A 段几何预筛" % (a.dataset, rid), flush=True)
        cands = PC.prefilter(a.dataset, rid, dd, window_frames=a.window,
                             top_k=a.geo_top, verbose=True)
        for c in cands:
            s = PC.risk_series(a.dataset, rid, c.ego, c.start, c.frames, dd, cfg,
                               predict, cal, stride=a.scan_stride)
            m = score_b(s, c.start, c.frames)
            if m["score"] < 0:
                print("   [sol] ego=%-5d 样本不足，跳过" % c.ego, flush=True)
                continue
            d = c.as_dict()
            d.update(m)
            d["total_score"] = round(0.35 * c.geo_score + m["score"], 3)
            scored.append(d)
            print("   [sol] ego=%-5d %-34s peak=%.3f prom=%.3f std=%.3f pos=%.2f "
                  "phases=%s score=%.2f"
                  % (c.ego, c.behavior, m["risk_peak"], m["risk_prominence"],
                     m["risk_std"], m["peak_pos"], "/".join(m["phases"]),
                     d["total_score"]), flush=True)

    if a.append and os.path.isfile(a.out):
        with open(a.out, encoding="utf-8") as fh:
            old = json.load(fh).get("all") or []
        seen = {(d["recording"], d["ego"], d["start"]) for d in scored}
        scored += [d for d in old
                   if (d["recording"], d["ego"], d["start"]) not in seen]
        print("合并旧候选 %d 条，候选池 %d 条" % (len(old), len(scored)), flush=True)
    scored.sort(key=lambda d: -d["total_score"])
    # 选最终案例：行为尽量互不相同，ego 不重复
    picked, used_beh, used_ego = [], set(), set()
    for d in scored:
        if d["ego"] in used_ego:
            continue
        if d["behavior"] in used_beh and len(picked) < a.keep:
            continue
        picked.append(d)
        used_beh.add(d["behavior"])
        used_ego.add(d["ego"])
        if len(picked) >= a.keep:
            break
    if len(picked) < a.keep:          # 行为去重太严时放宽
        for d in scored:
            if len(picked) >= a.keep:
                break
            if d["ego"] not in used_ego:
                picked.append(d)
                used_ego.add(d["ego"])

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump({"dataset": a.dataset, "recordings": a.recordings,
                   "checkpoint": a.checkpoint, "conformal": a.conformal,
                   "picked": picked, "all": scored}, fh, ensure_ascii=False, indent=1)
    print("\n选中 %d 个案例 → %s" % (len(picked), a.out))
    for d in picked:
        print("  rec=%d ego=%d start=%d  %s  peak=%.3f  %s"
              % (d["recording"], d["ego"], d["start"], d["behavior"],
                 d["risk_peak"], "/".join(d["phases"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
