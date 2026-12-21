#!/usr/bin/env python
"""四数据集风险时序对比图（读 run_sequence_figure 的 *_series.json）。"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

COLORS = {"safe": "#22c55e", "warning": "#eab308", "danger": "#f97316",
          "occurrence": "#ef4444", "impact": "#7f1d1d"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = []
    for p in args.series:
        path = p if p.endswith(".json") else p.rstrip("/") + "_series.json"
        if not os.path.isfile(path):
            cands = glob.glob(os.path.join(os.path.dirname(path), "*_series.json"))
            path = cands[0] if cands else path
        with open(path, encoding="utf-8") as fh:
            data.append(json.load(fh))
    n = len(data)
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), sharey=True)
    axes = axes.ravel()
    for ax, d in zip(axes, data):
        ser = d["series"]
        frames = [r["frame"] for r in ser]
        seg_start, prev = ser[0]["frame"], ser[0]["phase"]
        for r in ser[1:] + [None]:
            ph = r["phase"] if r is not None else None
            if ph != prev:
                end = r["frame"] if r is not None else ser[-1]["frame"] + 1
                ax.axvspan(seg_start - 0.5, end - 0.5,
                           color=COLORS.get(prev, "#94a3b8"), alpha=0.12, lw=0)
                seg_start = r["frame"] if r is not None else end
                prev = ph
        ax.fill_between(frames, [r["p_hit0"] for r in ser], step="mid",
                        color="#334155", alpha=0.65, label="p_hit0")
        ax.plot(frames, [r["risk_ttc"] for r in ser], "--", lw=0.9,
                color="#0ea5e9", label="TTC risk")
        ax.plot(frames, [r["risk_thw"] for r in ser], "--", lw=0.9,
                color="#8b5cf6", label="THW risk")
        ax.plot(frames, [r["risk_rss"] for r in ser], "--", lw=0.9,
                color="#ec4899", label="RSS risk")
        ax.plot(frames, [r["epsilon_effective"] or r["epsilon"] for r in ser],
                ":", lw=1.1, color="#eab308", label="epsilon_eff")
        ax.set_title("%s (ego %s, %d frames)" % (d["dataset"], d["ego"], len(ser)),
                     fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_xlabel("frame", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, ncol=5, loc="upper right")
    for ax in axes[n:]:
        ax.axis("off")
    axes[0].set_ylabel("quantized risk", fontsize=8)
    axes[2].set_ylabel("quantized risk", fontsize=8)
    fig.suptitle("risk timelines across LevelX datasets (bars=p_hit0, shading=phase)",
                 fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=170, bbox_inches="tight")
    print("written", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
