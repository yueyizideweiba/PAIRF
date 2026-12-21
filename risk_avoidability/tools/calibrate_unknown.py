#!/usr/bin/env python
"""用已跑实验的"预测命中 vs 真实接触"给未知质量 r_u 做按动作类型的收缩系数。

输出格式就是求解器 `unknown_policy="calibrated"` 需要的 evidence：

    {"version": "...", "status": "ok"|"insufficient",
     "scale_by_kind": {"brake": 0.6, ...}, "n_by_kind": {...}, ...}

样本不足（单类 < min-n）时 status=insufficient、scale=1.0，求解器会退回
保守上界——不允许用 10 个样本"校准"出乐观系数。
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "studio", "backend"))

EVIDENCE_VERSION = "unknown-evidence/1.0.0"


def _wilson(k: int, n: int, z: float = 1.96):
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    d = 1.0 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - r) / d), min(1.0, (c + r) / d))


def _rows(paths):
    out = []
    for root in paths:
        for p in sorted(glob.glob(os.path.join(root, "**", "windows", "*.json"),
                                  recursive=True)):
            try:
                with open(p, encoding="utf-8") as fh:
                    out.append(json.load(fh))
            except Exception:  # noqa: BLE001
                continue
    return out


def build(rows, min_n: int = 30):
    agg = {}
    for r in rows:
        if r.get("status") != "ok" or r.get("risk_label") not in ("risk", "no_risk"):
            continue
        risk = r.get("risk") or {}
        act = risk.get("action") or {}
        kind = str(act.get("kind") or "none")
        p = act.get("p_hit")
        if p is None:
            continue
        a = agg.setdefault(kind, {"n": 0, "k": 0, "p_sum": 0.0})
        a["n"] += 1
        a["k"] += 1 if r.get("collision") else 0
        a["p_sum"] += float(p)
    scale, n_by, detail = {}, {}, {}
    for kind, a in sorted(agg.items()):
        n, k = int(a["n"]), int(a["k"])
        p_mean = a["p_sum"] / max(1, n)
        rate = k / max(1, n)
        lo, hi = _wilson(k, n)
        ok = bool(n >= int(min_n) and p_mean > 1e-9)
        s = float(min(1.0, max(0.05, rate / p_mean))) if ok else 1.0
        scale[kind] = round(s, 4)
        n_by[kind] = n
        detail[kind] = {"n": n, "collisions": k, "realized_rate": round(rate, 4),
                        "predicted_mean": round(p_mean, 4),
                        "wilson95": [round(lo, 4), round(hi, 4)],
                        "scale": round(s, 4), "calibrated": ok}
    # 每个动作类型独立判断：样本够的类型给收敛系数，不够的类型保持 scale=1.0
    # （保守上界）。只要至少一个类型被校准就 status=ok，并额外标 fully_calibrated。
    any_ok = any(v["calibrated"] for v in detail.values())
    fully = bool(detail) and all(v["calibrated"] for v in detail.values())
    return {"version": EVIDENCE_VERSION,
            "status": "ok" if any_ok else "insufficient",
            "fully_calibrated": fully,
            "scale_by_kind": scale, "n_by_kind": n_by, "detail": detail,
            "min_n": int(min_n),
            "source": "internal_experiment_runs",
            "note": ("r_u 按动作类型缩放；样本不足时 scale=1.0 并保持 status=insufficient，"
                     "求解器据此退回保守上界")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--min-n", type=int, default=30)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ev = build(_rows(args.runs), min_n=args.min_n)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(ev, fh, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in ev.items() if k != "detail"},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
