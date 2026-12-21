"""在分片缓存上评测多个 QTP 检查点（同测试集配对 bootstrap）。

用法：
    python runs/eval_parts.py --parts runs/cache/parts_h20 --history 20 \
        runs/models/qtp.pt runs/models/cand_d128_k8_res12.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                     # noqa: E402
import torch                           # noqa: E402

import train_qtp_stream as TS          # noqa: E402
from experiments.prediction.model_cqr import QuantileTrajectoryPredictor  # noqa: E402


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sig = ck["signature"]
    m = QuantileTrajectoryPredictor.from_signature(sig).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, sig


def boot_ci(x, n=4000, seed=0):
    rng = np.random.RandomState(seed)
    x = np.asarray(x, dtype=np.float64)
    idx = rng.randint(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--parts", default=os.path.join(ROOT, "runs", "cache", "parts_h20"))
    ap.add_argument("--history", type=int, default=20)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "models", "qtp_hi_eval.json"))
    a = ap.parse_args()

    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    te = TS.discover(a.parts, a.split, a.history)
    print("%s parts=%d device=%s" % (a.split, len(te), device), flush=True)

    res, rows_by = {}, {}
    for path in a.checkpoints:
        if not os.path.isfile(path):
            print("skip %s" % path, flush=True)
            continue
        m, sig = load_model(path, device)
        n_par = sum(p.numel() for p in m.parameters())
        agg, rows = TS.eval_parts(m, te, a.batch, device)
        rows_by[os.path.basename(path)] = rows
        res[os.path.basename(path)] = {
            "path": path, "params": n_par, "mb": n_par * 4 / 1048576.0,
            "file_mb": os.path.getsize(path) / 1048576.0, "signature": sig, "test": agg}
        lo, hi = boot_ci([r["minADE"] for r in rows])
        print("%-24s params=%7d d=%-3s k=%-2d res=%-4s  minADE=%.4f [%.4f,%.4f]  "
              "minFDE=%.4f  top1ADE=%.3f  miss=%.3f  n=%d"
              % (os.path.basename(path), n_par, sig.get("d"), sig.get("k_modes"),
                 sig.get("max_residual_m"), agg["minADE"], lo, hi, agg["minFDE"],
                 agg["top1_ADE"], agg["miss@2m"], agg["n"]), flush=True)
        ds_line = "    " + "  ".join(
            "%s %.3f/%.3f" % (k, v["minADE"], v["minFDE"]) for k, v in agg["per_dataset"].items())
        print(ds_line, flush=True)
        del m
        torch.cuda.empty_cache()

    base = next(iter(rows_by))
    b = np.array([r["minADE"] for r in rows_by[base]])
    rng = np.random.RandomState(0)
    print("\n配对比较（vs %s，负值=更好）" % base)
    for name, rows in rows_by.items():
        if name == base:
            continue
        cur = np.array([r["minADE"] for r in rows])
        d = cur - b
        idx = rng.randint(0, len(d), size=(4000, len(d)))
        dm = d[idx].mean(axis=1)
        lo, hi = np.percentile(dm, [2.5, 97.5])
        res[name]["vs_base"] = {"base": base, "dminADE": float(d.mean()),
                                "ci95": [float(lo), float(hi)],
                                "p_better": float((dm < 0).mean())}
        print("  %-24s ΔminADE=%+.4f m  95%%CI=[%+.4f, %+.4f]  P(更好)=%.3f"
              % (name, d.mean(), lo, hi, float((dm < 0).mean())))
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    print("\n→ %s" % a.out)


if __name__ == "__main__":
    main()
