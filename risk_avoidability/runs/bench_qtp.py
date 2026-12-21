"""QTP 检查点体检：参数量、分模块占比、CPU 推理延迟。

用法：
    python runs/bench_qtp.py runs/models/qtp.pt runs/models/cand_d128_k8.pt
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np                     # noqa: E402
import torch                           # noqa: E402

from experiments.prediction.model_cqr import QuantileTrajectoryPredictor  # noqa: E402


def load(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sig = ck["signature"]
    m = QuantileTrajectoryPredictor.from_signature(sig)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return ck, m, sig


def module_breakdown(m):
    """按顶层子模块归组参数量（便于说明 570 KB 花在哪）。"""
    groups = {}
    for name, p in m.named_parameters():
        top = name.split(".")[0]
        groups[top] = groups.get(top, 0) + p.numel()
    return dict(sorted(groups.items(), key=lambda kv: -kv[1]))


def bench(m, repeats=30, threads=1, T=12, N=16, E=240, d_node=14):
    torch.set_num_threads(threads)
    m = m.to("cpu")
    g = torch.Generator().manual_seed(0)
    nf = torch.randn(1, T, N, d_node, generator=g)
    nm = torch.ones(1, T, N, dtype=torch.bool)
    ei = torch.randint(0, N, (1, T, 2, E), generator=g)
    ef = torch.randn(1, T, E, 8, generator=g)
    em = torch.ones(1, T, E, dtype=torch.bool)
    ego = torch.zeros(1, dtype=torch.long)
    vl = torch.randn(1, 2, generator=g)
    dom = torch.zeros(1, dtype=torch.long)
    sc = torch.tensor([22.0])
    with torch.no_grad():
        for _ in range(5):                     # warmup
            m(nf, nm, ei, ef, em, ego, ego_vel_local=vl, domain_id=dom, scale_m=sc)
        t0 = time.perf_counter()
        for _ in range(repeats):
            m(nf, nm, ei, ef, em, ego, ego_vel_local=vl, domain_id=dom, scale_m=sc)
        dt = (time.perf_counter() - t0) / repeats
    return dt


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    T = 12
    for a in sys.argv[1:]:
        if a.startswith("--seq-len="):
            T = int(a.split("=", 1)[1])
    paths = args
    rows = []
    for path in paths:
        if not os.path.isfile(path):
            print("skip missing %s" % path)
            continue
        ck, m, sig = load(path)
        n = sum(p.numel() for p in m.parameters())
        size_kb = os.path.getsize(path) / 1024.0
        lat1 = bench(m, threads=1, T=T) * 1e3
        lat4 = bench(m, threads=4, T=T) * 1e3
        row = {"path": path, "params": n, "fp32_kb": n * 4 / 1024.0,
               "file_kb": size_kb, "d": sig.get("d"), "k": sig.get("k_modes"),
               "history": sig.get("history", 12), "seq_len": T,
               "latency_ms_1thread": lat1, "latency_ms_4thread": lat4,
               "breakdown": module_breakdown(m)}
        rows.append(row)
        print("\n== %s" % path)
        print("  params=%d  fp32=%.2f MB  file=%.2f MB  d=%s k=%s history=%s"
              % (n, n * 4 / 1048576.0, size_kb / 1024.0, sig.get("d"),
                 sig.get("k_modes"), sig.get("history", 12)))
        print("  CPU 单窗口前向(T=%d): %.2f ms (1 线程) / %.2f ms (4 线程)" % (T, lat1, lat4))
        for gname, cnt in row["breakdown"].items():
            print("    %-12s %7d  %5.1f%%" % (gname, cnt, 100.0 * cnt / n))
        if "metrics" in ck:
            print("  metrics_in_file: %s" % ck["metrics"])
    import json
    out = os.path.join(ROOT, "runs", "models", "qtp_bench.json")
    out = next((arg.split("=", 1)[1] for arg in sys.argv[1:] if arg.startswith("--out=")), out)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=2)
    print("\n→ %s" % out)


if __name__ == "__main__":
    main()
