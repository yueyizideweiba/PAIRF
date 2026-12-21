"""一次性评测多个 QTP 检查点：同测试集配对比较 + bootstrap 置信区间。

一个进程只加载一次缓存，避免反复 849 MB pickle 的加载抖动。
用法：
    python runs/eval_suite.py --cache runs/cache/qtp_v2.pkl \
        runs/models/qtp.pt runs/models/cand_d64_k6.pt runs/models/cand_d128_k8.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                       # noqa: E402
import torch                             # noqa: E402

import train_qtp_v2 as TQ                # noqa: E402
from experiments.prediction.model_cqr import QuantileTrajectoryPredictor  # noqa: E402


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sig = ck["signature"]
    m = QuantileTrajectoryPredictor.from_signature(sig).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, sig, ck


def boot_ci(x, n=4000, seed=0, q=(2.5, 97.5)):
    rng = np.random.RandomState(seed)
    x = np.asarray(x, dtype=np.float64)
    idx = rng.randint(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, q[0])), float(np.percentile(means, q[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--cache", default=os.path.join(ROOT, "runs", "cache", "qtp_v2.pkl"))
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "models", "qtp_eval_suite.json"))
    a = ap.parse_args()

    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    import pickle
    with open(a.cache, "rb") as fh:
        cache = pickle.load(fh)
    te, va = cache["test"], cache["val"]
    print("test=%d val=%d device=%s" % (len(te), len(va), device), flush=True)

    results, rows_by = {}, {}
    for path in a.checkpoints:
        if not os.path.isfile(path):
            print("skip missing %s" % path, flush=True)
            continue
        m, sig, ck = load_model(path, device)
        n_par = sum(p.numel() for p in m.parameters())
        r = TQ.evaluate(m, te, a.batch, device, collect_rows=True)
        rows = r.pop("rows")
        rows_by[os.path.basename(path)] = rows
        results[os.path.basename(path)] = {
            "path": path, "params": n_par, "fp32_kb": n_par * 4 / 1024.0,
            "file_kb": os.path.getsize(path) / 1024.0, "signature": sig,
            "test": r}
        print("%-26s params=%7d  minADE=%.4f [%.4f,%.4f]  minFDE=%.4f  top1ADE=%.4f  miss=%.3f"
              % (os.path.basename(path), n_par, r["minADE"],
                 *boot_ci([x["minADE"] for x in rows]), r["minFDE"], r["top1_ADE"],
                 r["miss@2m"]), flush=True)
        del m
        torch.cuda.empty_cache()

    # 配对 bootstrap：与第一个 checkpoint（通常是最老的）比 minADE 差值
    base_name = next(iter(rows_by))
    base = np.array([x["minADE"] for x in rows_by[base_name]])
    rng = np.random.RandomState(0)
    print("\n配对比较（vs %s，负值=更好）" % base_name)
    for name, rows in rows_by.items():
        if name == base_name:
            continue
        cur = np.array([x["minADE"] for x in rows])
        diff = cur - base
        idx = rng.randint(0, len(diff), size=(4000, len(diff)))
        dmean = diff[idx].mean(axis=1)
        lo, hi = np.percentile(dmean, [2.5, 97.5])
        p_better = float((dmean < 0).mean())
        results[name]["vs_base"] = {"base": base_name, "dmindADE": float(diff.mean()),
                                    "ci95": [float(lo), float(hi)],
                                    "p_better": p_better}
        print("  %-26s ΔminADE=%+.4f m  95%%CI=[%+.4f, %+.4f]  P(更好)=%.3f"
              % (name, diff.mean(), lo, hi, p_better))
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print("\n→ %s" % a.out)


if __name__ == "__main__":
    main()
