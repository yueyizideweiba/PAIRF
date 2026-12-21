"""QTP 重训 / 容量对比脚本（GPU 优先，缓存驱动的多次训练）。

与 tools/train_qtp.py 的差别：
  * 从 runs/build_qtp_cache.py 的缓存读样本（建窗只做一次），可反复训练多组超参；
  * 支持 --device（默认 cuda，回退 cpu）；
  * 训练后额外在 **测试 recording（12-15，训练/验证都没见过）** 上评测，
    并给出 per-dataset 的 minADE / minFDE / top1 / miss，便于和旧模型同口径对比；
  * 评测旧 checkpoint 用 --eval-only，不需要重训。

评测口径与 tools/train_qtp.py 一致：min over K modes，中位数通道，误差按
scale_m 还原成米。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "highD_inD_exiD_rounD")
os.environ.setdefault("AVF_DATA_HIGHD",
                      os.path.join(D, "highD-dataset", "highD-dataset-v1.0", "data"))
os.environ.setdefault("AVF_DATA_IND", os.path.join(D, "inD-dataset", "data"))
os.environ.setdefault("AVF_DATA_ROUND", os.path.join(D, "rounD-dataset", "data"))
os.environ.setdefault("AVF_DATA_EXID", os.path.join(D, "exiD-dataset", "data"))
os.environ.setdefault("RISK_REPO_ROOT", ROOT)
sys.path.insert(0, ROOT)

import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402

from experiments.prediction import training_data as TD   # noqa: E402
from experiments.prediction.model_cqr import (            # noqa: E402
    DEFAULT_QUANTILES, MODEL_FORMAT_QTP, QuantileTrajectoryPredictor, mixture_pinball)


def collate(samples, device):
    b = TD.batch_tensors(samples)
    gts = [s.graph.normalizer.to_local(np.asarray(s.gt_xy, dtype=np.float64))
           for s in samples]
    gt = torch.tensor(np.stack(gts), dtype=torch.float32)
    sc = torch.tensor([float(s.graph.normalizer.scale_m) for s in samples],
                      dtype=torch.float32)
    return (b["node_feat"].to(device), b["node_mask"].to(device),
            b["edge_index"].to(device), b["edge_feat"].to(device),
            b["edge_mask"].to(device), b["ego_index"].to(device),
            b["ego_vel_local"].to(device), b["domain_id"].to(device),
            gt.to(device), sc.to(device))


def cv_baseline(samples):
    """恒速基线（模型 decode 的 base）：只报 minADE/minFDE，做参考。"""
    ade = fde = 0.0
    n = 0
    for s in samples:
        sc = float(s.graph.normalizer.scale_m)
        # node_feat[...,2:4] 是**世界系**速度 / scale_m（见 graph_builder），
        # 必须先转进 ego 局部系，否则基线会随 ego 朝向整体偏掉。
        vw = np.asarray(s.graph.node_feat[-1, int(s.graph.ego_index), 2:4], np.float64)
        c, sn = np.cos(-float(s.graph.normalizer.yaw)), np.sin(-float(s.graph.normalizer.yaw))
        v = np.array([vw[0] * c - vw[1] * sn, vw[0] * sn + vw[1] * c])
        ts = np.arange(1, s.gt_xy.shape[0] + 1) * 0.2
        gt_l = s.graph.normalizer.to_local(np.asarray(s.gt_xy, np.float64))
        pred = np.stack([v[0] * ts, v[1] * ts], axis=1)
        d = np.linalg.norm(pred - gt_l, axis=1) * sc
        ade += float(d.mean()); fde += float(d[-1]); n += 1
    return (ade / max(1, n), fde / max(1, n), n)


def agg_rows(rows):
    """逐样本明细 → 聚合指标（minADE/minFDE/top1/miss + per-dataset）。"""
    if not rows:
        return {}
    miss = float(np.mean([r["minFDE"] > 2.0 for r in rows]))
    agg = {"n": len(rows),
           "minADE": float(np.mean([r["minADE"] for r in rows])),
           "minFDE": float(np.mean([r["minFDE"] for r in rows])),
           "top1_ADE": float(np.mean([r["top1_ADE"] for r in rows])),
           "top1_FDE": float(np.mean([r["top1_FDE"] for r in rows])),
           "miss@2m": miss}
    per_ds = {}
    for ds in sorted({r["dataset"] for r in rows}):
        rr = [r for r in rows if r["dataset"] == ds]
        per_ds[ds] = {"n": len(rr),
                      "minADE": float(np.mean([r["minADE"] for r in rr])),
                      "minFDE": float(np.mean([r["minFDE"] for r in rr])),
                      "top1_ADE": float(np.mean([r["top1_ADE"] for r in rr])),
                      "top1_FDE": float(np.mean([r["top1_FDE"] for r in rr])),
                      "miss@2m": float(np.mean([r["minFDE"] > 2.0 for r in rr]))}
    agg["per_dataset"] = per_ds
    return agg


@torch.no_grad()
def evaluate(model, samples, bs, device, collect_rows=False):
    """minADE / minFDE / top1 / miss，可带 per-dataset 与逐样本明细。"""
    model.eval()
    rows = []
    for i in range(0, len(samples), bs):
        b = samples[i:i + bs]
        if not b:
            continue
        nf, nm, ei, ef, em, ego, vl, dom, gt, sc = collate(b, device)
        out = model(nf, nm, ei, ef, em, ego, ego_vel_local=vl, domain_id=dom, scale_m=sc)
        qt = out["quantiles"]                                  # [B,K,T,2,Q]
        Q = qt.shape[-1]
        med = qt[..., Q // 2]                                  # [B,K,T,2]
        d = torch.linalg.norm(med - gt.unsqueeze(1), dim=-1) * sc.view(-1, 1, 1)
        best = torch.argmin(d.mean(-1), dim=1)
        k = torch.arange(d.shape[1], device=d.device).view(1, -1)
        mind = d.gather(1, best.view(-1, 1, 1).expand(-1, 1, d.shape[2])).squeeze(1)  # [B,T]
        probs = torch.softmax(out["logits"][:, :d.shape[1]], dim=-1)
        top1 = torch.argmax(probs, dim=1)
        topd = d.gather(1, top1.view(-1, 1, 1).expand(-1, 1, d.shape[2])).squeeze(1)
        for j, s in enumerate(b):
            rows.append({"dataset": s.meta.get("dataset", "?"),
                         "recording": int(s.meta.get("split_recording", -1)),
                         "minADE": float(mind[j].mean()), "minFDE": float(mind[j, -1]),
                         "top1_ADE": float(topd[j].mean()), "top1_FDE": float(topd[j, -1]),
                         "mode": int(best[j]), "prob_best": float(probs[j, best[j]])})
    if not rows:
        return {}
    agg = agg_rows(rows)
    if collect_rows:
        agg["rows"] = rows
    return agg


def build_model(a, n_steps, d_node, device):
    return QuantileTrajectoryPredictor(
        d_node=d_node, d=a.d, k_modes=a.k_modes, future_len=n_steps, dt=a.dt,
        n_domains=4, max_residual_m=a.max_residual_m, n_heads=a.heads,
        dropout=a.dropout).to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(ROOT, "runs", "cache", "qtp_v2.pkl"))
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--k-modes", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--dt", type=float, default=0.2)
    ap.add_argument("--max-residual-m", type=float, default=6.0)
    ap.add_argument("--miss-threshold-m", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--eval-only", default=None,
                    help="只评测一个已有 checkpoint（不训练）")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()

    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if a.device == "cuda" and not torch.cuda.is_available():
        a.device = "cpu"
    device = torch.device(a.device)
    print("device=%s  torch=%s" % (device, torch.__version__), flush=True)

    import pickle
    with open(a.cache, "rb") as fh:
        cache = pickle.load(fh)
    tr, va, te = cache["train"], cache["val"], cache["test"]
    print("train=%d val=%d test=%d  protocol=%s"
          % (len(tr), len(va), len(te), json.dumps(cache["protocol"], ensure_ascii=False)),
          flush=True)
    n_steps = int(round(cache["protocol"]["horizon_s"] / a.dt))
    d_node = tr[0].graph.node_feat.shape[-1]

    if a.eval_only:
        ck = torch.load(a.eval_only, map_location="cpu", weights_only=False)
        sig = ck["signature"]
        model = QuantileTrajectoryPredictor.from_signature(sig).to(device)
        model.load_state_dict(ck["state_dict"])
        n_par = sum(p.numel() for p in model.parameters())
        print("loaded %s  params=%d (%.1f KB fp32)"
              % (a.eval_only, n_par, n_par * 4 / 1024.0), flush=True)
        res = {"checkpoint": os.path.basename(a.eval_only), "params": n_par,
               "signature": sig, "metrics_in_file": ck.get("metrics", {})}
        for name, ss in (("val", va), ("test", te)):
            r = evaluate(model, ss, a.batch, device)
            print("  %-4s %s" % (name, json.dumps({k: v for k, v in r.items() if k != "per_dataset"},
                                                  ensure_ascii=False)), flush=True)
            for ds, v in r["per_dataset"].items():
                print("      %-5s n=%-3d minADE=%.3f minFDE=%.3f top1ADE=%.3f miss=%.3f"
                      % (ds, v["n"], v["minADE"], v["minFDE"], v["top1_ADE"], v["miss@2m"]),
                      flush=True)
            res[name] = r
        cv = [cv_baseline(ss) for ss in (va, te)]
        print("  CV   val minADE=%.3f minFDE=%.3f | test minADE=%.3f minFDE=%.3f"
              % (cv[0][0], cv[0][1], cv[1][0], cv[1][1]), flush=True)
        res["cv"] = {"val": {"minADE": cv[0][0], "minFDE": cv[0][1], "n": cv[0][2]},
                     "test": {"minADE": cv[1][0], "minFDE": cv[1][1], "n": cv[1][2]}}
        if a.out:
            os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
            with open(a.out, "w", encoding="utf-8") as fh:
                json.dump(res, fh, ensure_ascii=False, indent=2)
            print("→ %s" % a.out)
        return 0

    model = build_model(a, n_steps, d_node, device)
    n_par = sum(p.numel() for p in model.parameters())
    print("config d=%d k=%d heads=%d dropout=%.2f epochs=%d batch=%d lr=%g"
          % (a.d, a.k_modes, a.heads, a.dropout, a.epochs, a.batch, a.lr), flush=True)
    print("params=%d  fp32=%.1f KB  node_dim=%d future_len=%d"
          % (n_par, n_par * 4 / 1024.0, d_node, n_steps), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps_per_epoch = max(1, len(tr) // a.batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=a.lr, total_steps=max(1, a.epochs * steps_per_epoch))

    best = (1e18, None, -1)
    t0 = time.time()
    hist = []
    for ep in range(1, a.epochs + 1):
        model.train()
        idx = np.random.permutation(len(tr))
        tot, nb = 0.0, 0
        for i in range(0, len(idx), a.batch):
            b = [tr[j] for j in idx[i:i + a.batch]]
            if len(b) < 2:
                continue
            nf, nm, ei, ef, em, ego, vl, dom, gt, sc = collate(b, device)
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
        if ep % a.eval_every == 0 or ep == a.epochs:
            r = evaluate(model, va, a.batch, device)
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

    val_r = evaluate(model, va, a.batch, device)
    test_r = evaluate(model, te, a.batch, device)
    print("FINAL val  minADE=%.3f minFDE=%.3f" % (val_r["minADE"], val_r["minFDE"]))
    print("FINAL test minADE=%.3f minFDE=%.3f top1ADE=%.3f top1FDE=%.3f miss=%.3f"
          % (test_r["minADE"], test_r["minFDE"], test_r["top1_ADE"], test_r["top1_FDE"],
             test_r["miss@2m"]))
    for ds, v in test_r["per_dataset"].items():
        print("   %-5s n=%-3d minADE=%.3f minFDE=%.3f top1ADE=%.3f miss=%.3f"
              % (ds, v["n"], v["minADE"], v["minFDE"], v["top1_ADE"], v["miss@2m"]))

    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
        torch.save({"format": MODEL_FORMAT_QTP,
                    "state_dict": model.state_dict(),
                    "signature": {"node_dim": d_node, "d": a.d, "k_modes": a.k_modes,
                                  "future_len": n_steps, "dt": a.dt,
                                  "quantiles": list(DEFAULT_QUANTILES),
                                  "domains": 4, "base": "cv",
                                  "max_residual_m": a.max_residual_m},
                    "metrics": {"val_minADE": val_r["minADE"], "val_minFDE": val_r["minFDE"],
                                "n_train": len(tr), "n_val": len(va),
                                "test_minADE": test_r["minADE"],
                                "test_minFDE": test_r["minFDE"]},
                    "split": {"train": cache["protocol"]["train_recordings"],
                              "val": cache["protocol"]["val_recordings"],
                              "test": cache["protocol"]["test_recordings"],
                              "by": "recording"},
                    "training": {"d": a.d, "k_modes": a.k_modes, "heads": a.heads,
                                 "dropout": a.dropout, "epochs": a.epochs,
                                 "batch": a.batch, "lr": a.lr, "seed": a.seed,
                                 "best_epoch": best[2], "n_per_rec": cache["protocol"]["n_per_rec"],
                                 "stride": cache["protocol"]["stride"],
                                 "history": hist},
                    "eval": {"val": val_r, "test": test_r}}, a.out)
        print("→ %s  (%.1f KB)" % (a.out, os.path.getsize(a.out) / 1024.0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
