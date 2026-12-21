"""QTP 高规格训练：按 recording 分片流式读取，内存占用与数据量无关。

为什么不用单个 pickle：hist=20 / stride=5 / 800 样本/recording 时训练集约 1.3 万样本，
打包成一个 pkl 要 3–4 GB，加载峰值会把 15 GB 的机器顶到换页。这里改成每个
(dataset, recording) 一个分片，每个 epoch 只把一片读进内存（约 100 MB），
训完即释放；OS 页缓存仍然会复用，速度损失很小。

用法：
    python runs/train_qtp_stream.py --parts runs/cache/parts_h20 --history 20 \
        --d 256 --k-modes 12 --epochs 50 --batch 128 --max-residual-m 12 \
        --out runs/models/qtp_hi_d256_k12.pt
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                     # noqa: E402
import torch                           # noqa: E402

import train_qtp_v2 as TQ              # noqa: E402
from experiments.prediction.model_cqr import (   # noqa: E402
    DEFAULT_QUANTILES, MODEL_FORMAT_QTP, QuantileTrajectoryPredictor, mixture_pinball)

PART_RE = re.compile(r"^(?P<ds>[A-Za-z0-9]+)_r(?P<rid>\d+)_(?P<split>[a-z]+)_"
                     r"n(?P<n>\d+)_s(?P<stride>\d+)_h(?P<h>\d+)\.pkl$")


def discover(parts_dir, split, hist):
    out = []
    for p in glob.glob(os.path.join(parts_dir, "*.pkl")):
        m = PART_RE.match(os.path.basename(p))
        if not m or m.group("split") != split or int(m.group("h")) != int(hist):
            continue
        out.append((os.path.basename(p), p))
    return sorted(out)


def load_part(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def eval_parts(model, parts, bs, device):
    rows = []
    for name, path in parts:
        samples = load_part(path)
        r = TQ.evaluate(model, samples, bs, device, collect_rows=True)
        if r:
            rows.extend(r["rows"])
        del samples
    return TQ.agg_rows(rows), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=os.path.join(ROOT, "runs", "cache", "parts_h20"))
    ap.add_argument("--history", type=int, default=20)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--k-modes", type=int, default=12)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--dt", type=float, default=0.2)
    ap.add_argument("--horizon", type=float, default=3.0)
    ap.add_argument("--max-residual-m", type=float, default=12.0)
    ap.add_argument("--miss-threshold-m", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--init", default=None,
                    help="从已有检查点热启动权重（结构必须完全一致）；用于续训")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if a.device == "cuda" and not torch.cuda.is_available():
        a.device = "cpu"
    device = torch.device(a.device)

    tr_parts = discover(a.parts, "train", a.history)
    va_parts = discover(a.parts, "val", a.history)
    te_parts = discover(a.parts, "test", a.history)
    if not tr_parts:
        print("没有找到训练分片：%s (history=%d)" % (a.parts, a.history))
        return 1
    print("device=%s  parts: train=%d val=%d test=%d"
          % (device, len(tr_parts), len(va_parts), len(te_parts)), flush=True)

    # 一遍计数：给 OneCycleLR 定 total_steps，同时拿到 d_node
    counts = {}
    cpath = os.path.join(a.parts, "_counts_h%d.json" % a.history)
    if os.path.isfile(cpath):
        with open(cpath, encoding="utf-8") as fh:
            counts = json.load(fh)
    sample0 = None
    n_train = 0
    n_val = 0
    for name, path in tr_parts:
        if name not in counts:
            counts[name] = len(load_part(path))
        n_train += counts[name]
    for name, path in va_parts:
        if name not in counts:
            counts[name] = len(load_part(path))
        n_val += counts[name]
    if not os.path.isfile(cpath):
        with open(cpath, "w", encoding="utf-8") as fh:
            json.dump(counts, fh)
    if not os.path.isfile(cpath):
        with open(cpath, "w", encoding="utf-8") as fh:
            json.dump(counts, fh)
    sample0 = load_part(tr_parts[0][1])[0]
    d_node = sample0.graph.node_feat.shape[-1]
    T_hist = sample0.graph.node_feat.shape[0]
    del sample0
    n_steps = int(round(a.horizon / a.dt))
    print("train=%d (历史 %d 帧) val=%d n_steps=%d d_node=%d"
          % (n_train, T_hist, n_val, n_steps, d_node), flush=True)

    model = QuantileTrajectoryPredictor(
        d_node=d_node, d=a.d, k_modes=a.k_modes, future_len=n_steps, dt=a.dt,
        n_domains=4, max_residual_m=a.max_residual_m, n_heads=a.heads,
        dropout=a.dropout).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    if a.init:
        ck = torch.load(a.init, map_location="cpu", weights_only=False)
        sig = ck.get("signature", {})
        same = (int(sig.get("d", -1)) == a.d and int(sig.get("k_modes", -1)) == a.k_modes
                and int(sig.get("node_dim", -1)) == d_node
                and int(sig.get("future_len", -1)) == n_steps)
        if not same:
            print("!! --init 结构与当前配置不一致，放弃续训：%s vs %s"
                  % (sig, {"d": a.d, "k": a.k_modes, "node_dim": d_node,
                           "future_len": n_steps}))
            return 2
        model.load_state_dict(ck["state_dict"])
        print("热启动 %s（%s）" % (a.init, ck.get("metrics")), flush=True)
    print("config d=%d k=%d res=%.1fm dropout=%.2f epochs=%d batch=%d lr=%g"
          % (a.d, a.k_modes, a.max_residual_m, a.dropout, a.epochs, a.batch, a.lr))
    print("params=%d  fp32=%.2f MB" % (n_par, n_par * 4 / 1048576.0), flush=True)

    steps = max(1, n_train // a.batch + len(tr_parts))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=a.lr, total_steps=max(1, a.epochs * steps))

    best = (1e18, None, -1)
    t0 = time.time()
    hist = []
    for ep in range(1, a.epochs + 1):
        model.train()
        order = np.random.permutation(len(tr_parts))
        tot, nb = 0.0, 0
        for pi in order:
            name, path = tr_parts[pi]
            samples = load_part(path)
            idx = np.random.permutation(len(samples))
            for i in range(0, len(idx), a.batch):
                b = [samples[j] for j in idx[i:i + a.batch]]
                if len(b) < 2:
                    continue
                nf, nm, ei, ef, em, ego, vl, dom, gt, sc = TQ.collate(b, device)
                out = model(nf, nm, ei, ef, em, ego, ego_vel_local=vl, domain_id=dom,
                            scale_m=sc)
                with torch.no_grad():
                    qd = out["quantiles"]
                    medd = qd[..., qd.shape[-1] // 2]
                    fde = torch.linalg.norm(medd[:, :, -1] - gt[:, -1].unsqueeze(1), dim=-1)
                    miss = (fde.min(dim=1).values * sc > a.miss_threshold_m).float()
                l = mixture_pinball(out, gt, DEFAULT_QUANTILES, p_unknown_target=miss)
                opt.zero_grad()
                l["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                try:
                    sched.step()
                except Exception:
                    pass
                tot += float(l["loss"].detach()); nb += 1
            del samples
        if ep % a.eval_every == 0 or ep == a.epochs:
            r, _ = eval_parts(model, va_parts, a.batch, device)
            hist.append({"epoch": ep, "loss": tot / max(1, nb),
                         "val_minADE": r["minADE"], "val_minFDE": r["minFDE"]})
            print("ep %3d  loss=%.4f  val minADE=%.3f minFDE=%.3f top1ADE=%.3f  (%.0fs)"
                  % (ep, tot / max(1, nb), r["minADE"], r["minFDE"], r["top1_ADE"],
                     time.time() - t0), flush=True)
            if r["minADE"] < best[0]:
                best = (r["minADE"], {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
            model.train()
    if best[1] is not None:
        model.load_state_dict(best[1])
    print("best epoch=%d val minADE=%.3f" % (best[2], best[0]), flush=True)

    val_r, _ = eval_parts(model, va_parts, a.batch, device)
    test_r, test_rows = eval_parts(model, te_parts, a.batch, device)
    print("FINAL val  minADE=%.3f minFDE=%.3f" % (val_r["minADE"], val_r["minFDE"]))
    print("FINAL test minADE=%.4f minFDE=%.4f top1ADE=%.4f miss=%.3f (n=%d)"
          % (test_r["minADE"], test_r["minFDE"], test_r["top1_ADE"], test_r["miss@2m"],
             test_r["n"]))
    for ds, v in test_r["per_dataset"].items():
        print("   %-5s n=%-4d minADE=%.3f minFDE=%.3f top1ADE=%.3f miss=%.3f"
              % (ds, v["n"], v["minADE"], v["minFDE"], v["top1_ADE"], v["miss@2m"]))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    torch.save({"format": MODEL_FORMAT_QTP,
                "state_dict": model.state_dict(),
                "signature": {"node_dim": d_node, "d": a.d, "k_modes": a.k_modes,
                              "future_len": n_steps, "dt": a.dt,
                              "quantiles": list(DEFAULT_QUANTILES),
                              "domains": 4, "base": "cv",
                              "max_residual_m": a.max_residual_m,
                              "history": int(a.history)},
                "metrics": {"val_minADE": val_r["minADE"], "val_minFDE": val_r["minFDE"],
                            "n_train": n_train, "n_val": n_val,
                            "test_minADE": test_r["minADE"],
                            "test_minFDE": test_r["minFDE"]},
                "split": {"train": [0, 1, 2, 3, 4, 5], "val": [6, 7],
                          "test": [12, 13, 14, 15], "by": "recording"},
                "training": {"d": a.d, "k_modes": a.k_modes, "heads": a.heads,
                             "dropout": a.dropout, "epochs": a.epochs, "batch": a.batch,
                             "lr": a.lr, "seed": a.seed, "best_epoch": best[2],
                             "history_frames": a.history,
                             "max_residual_m": a.max_residual_m,
                             "data": {"parts": a.parts, "stride": 5, "n_per_rec": 800}},
                "eval": {"val": val_r, "test": test_r}}, a.out)
    print("→ %s  (%.2f MB)" % (a.out, os.path.getsize(a.out) / 1048576.0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
