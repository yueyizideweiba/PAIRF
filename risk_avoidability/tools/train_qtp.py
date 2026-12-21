#!/usr/bin/env python
"""训练 QTP（分位数轨迹预测器）。

按 recording 划分 train/val（不是按窗口随机划分，避免相邻帧泄漏）。
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG  # noqa: E402
from experiments.prediction import training_data as TD  # noqa: E402
from experiments.prediction.model_cqr import (  # noqa: E402
    DEFAULT_QUANTILES, MODEL_FORMAT_QTP, QuantileTrajectoryPredictor, mixture_pinball)

DOMAINS = {"inD": 0, "rounD": 1, "highD": 2, "exiD": 3}


def build(datasets, recordings, cfg, n_per_rec, stride, hist, horizon, dt):
    out = []
    for ds in datasets:
        dd = REG.resolve_data_dir(ds, cfg)
        for rid in recordings:
            rid = rid + (1 if ds == "highD" else 0)
            try:
                wins = TD.windows_for_recording(ds, rid, data_dir=dd, config=cfg,
                                                n_samples=n_per_rec, stride=stride,
                                                history_frames=hist, horizon_s=horizon)
            except Exception as exc:
                print("  跳过 %s r%d: %r" % (ds, rid, exc)[:80]); continue
            for w in wins:
                s = TD.sample_from_window(w, dt_pred=dt, max_hist=hist,
                                          horizon_s=horizon)
                if s is not None:
                    s.meta["domain"] = DOMAINS.get(ds, 0)
                    out.append(s)
            print("  %s r%-2d → 累计 %d" % (ds, rid, len(out)))
    return out


def collate(samples, device):
    """复用 training_data.batch_tensors（已处理变长节点/边的补零与 mask），
    再把 GT 转到各自的局部归一化系。"""
    b = TD.batch_tensors(samples)
    gts = [s.graph.normalizer.to_local(np.asarray(s.gt_xy, dtype=np.float64))
           for s in samples]
    gt = torch.tensor(np.stack(gts), dtype=torch.float32)
    sc = torch.tensor([float(s.graph.normalizer.scale_m) for s in samples],
                      dtype=torch.float32)
    return (b["node_feat"].to(device), b["node_mask"].to(device),
            b["edge_index"].to(device), b["edge_feat"].to(device),
            b["edge_mask"].to(device), b["ego_index"].to(device),
            b["ego_vel_local"].to(device), b["domain_id"].to(device), gt.to(device),
            sc.to(device))


def evaluate(model, samples, bs, device, quantiles):
    model.eval()
    ade, fde, n = 0.0, 0.0, 0
    with torch.no_grad():
        for i in range(0, len(samples), bs):
            b = samples[i:i + bs]
            if not b:
                continue
            nf, nm, ei, ef, em, ego, vl, dom, gt, sc = collate(b, device)
            out = model(nf, nm, ei, ef, em, ego, ego_vel_local=vl, domain_id=dom,
                        scale_m=sc)
            qt = out["quantiles"]
            med = qt[..., qt.shape[-1] // 2]                      # [B,K,T,2]
            d = torch.linalg.norm(med - gt.unsqueeze(1), dim=-1)  # [B,K,T]
            best = torch.argmin(d.mean(-1), dim=1)
            db = d.gather(1, best.view(-1, 1, 1).expand(-1, 1, d.shape[2])).squeeze(1)
            db = db * sc.unsqueeze(1)   # 反归一化到米
            ade += float(db.mean(-1).sum()); fde += float(db[:, -1].sum()); n += len(b)
    model.train()
    return ade / max(1, n), fde / max(1, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["inD", "rounD", "highD", "exiD"])
    ap.add_argument("--train-recordings", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--val-recordings", nargs="+", type=int, default=[6, 7])
    ap.add_argument("--n-per-rec", type=int, default=120)
    ap.add_argument("--stride", type=int, default=25)
    ap.add_argument("--history", type=int, default=12)
    ap.add_argument("--horizon", type=float, default=3.0)
    ap.add_argument("--dt", type=float, default=0.2)
    ap.add_argument("--k-modes", type=int, default=6)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--max-residual-m", type=float, default=6.0,
                    help="残差的米制上限；CV 是强基线，网络只做有界修正")
    ap.add_argument("--miss-threshold-m", type=float, default=2.0,
                    help="未知分支的监督阈值：min-FDE 超过它记为 miss")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None,
                    help="样本缓存 .pkl；存在则直接加载（建窗很慢，重复训练必备）")
    ap.add_argument("--build-only", action="store_true", help="只建缓存不训练")
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.set_num_threads(2)
    device = torch.device("cpu")
    cfg = C.load_config()
    import pickle
    if a.cache and os.path.isfile(a.cache):
        print("从缓存加载 %s" % a.cache)
        with open(a.cache, "rb") as fh:
            tr, va = pickle.load(fh)
    else:
        print("构建训练集…")
        tr = build(a.datasets, a.train_recordings, cfg, a.n_per_rec, a.stride,
                   a.history, a.horizon, a.dt)
        print("构建验证集…")
        va = build(a.datasets, a.val_recordings, cfg, max(40, a.n_per_rec // 3),
                   a.stride, a.history, a.horizon, a.dt)
        if a.cache:
            os.makedirs(os.path.dirname(os.path.abspath(a.cache)) or ".", exist_ok=True)
            with open(a.cache, "wb") as fh:
                pickle.dump((tr, va), fh)
            print("缓存写出 %s" % a.cache)
    print("train=%d val=%d" % (len(tr), len(va)))
    if a.build_only:
        return 0
    if not tr:
        print("无训练样本"); return 1

    n_steps = int(round(a.horizon / a.dt))
    d_node = tr[0].graph.node_feat.shape[-1]
    model = QuantileTrajectoryPredictor(d_node=d_node, d=a.d, k_modes=a.k_modes,
                                        future_len=n_steps, dt=a.dt,
                                        n_domains=len(DOMAINS),
                                        max_residual_m=a.max_residual_m).to(device)
    print("参数量 %.1fk, node_dim=%d, future_len=%d"
          % (sum(p.numel() for p in model.parameters()) / 1e3, d_node, n_steps))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=a.lr, total_steps=max(1, a.epochs * (len(tr) // a.batch + 1)))
    best = (1e9, None)
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        idx = np.random.permutation(len(tr))
        tot, nb = 0.0, 0
        for i in range(0, len(idx), a.batch):
            b = [tr[j] for j in idx[i:i + a.batch]]
            if len(b) < 2:
                continue
            nf, nm, ei, ef, em, ego, vl, dom, gt, sc = collate(b, device)
            out = model(nf, nm, ei, ef, em, ego, ego_vel_local=vl, domain_id=dom,
                        scale_m=sc)
            # 未知分支必须有监督目标：miss = 1[没有任何模态覆盖真值]。
            # 不给目标时 K+1 softmax 的未知项是自由参数，实测会稳在 p_u≈0.2；
            # 而求解器里 r_u=p_u 会加到每个动作的 P_hit 上 → a_e ≤ 0.8 →
            # 任何场景都必然判 occurrence，四级分级完全失效。
            with torch.no_grad():
                qd = out["quantiles"]
                medd = qd[..., qd.shape[-1] // 2]
                fde = torch.linalg.norm(medd[:, :, -1] - gt[:, -1].unsqueeze(1), dim=-1)
                miss = (fde.min(dim=1).values * sc > a.miss_threshold_m).float()
            l = mixture_pinball(out, gt, DEFAULT_QUANTILES, p_unknown_target=miss)
            opt.zero_grad(); l["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            try:
                sched.step()
            except Exception:
                pass
            tot += float(l["loss"].detach()); nb += 1
        if ep % 2 == 0 or ep == a.epochs:
            ade, fde = evaluate(model, va, a.batch, device, DEFAULT_QUANTILES)
            print("ep %2d  loss=%.4f  val minADE=%.3f m  minFDE=%.3f m  (%.0fs)"
                  % (ep, tot / max(1, nb), ade, fde, time.time() - t0))
            if ade < best[0]:
                best = (ade, {k: v.detach().clone() for k, v in model.state_dict().items()})
    if best[1] is not None:
        model.load_state_dict(best[1])
    ade, fde = evaluate(model, va, a.batch, device, DEFAULT_QUANTILES)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    torch.save({"format": MODEL_FORMAT_QTP,
                "state_dict": model.state_dict(),
                "signature": {"node_dim": d_node, "d": a.d, "k_modes": a.k_modes,
                              "future_len": n_steps, "dt": a.dt,
                              "quantiles": list(DEFAULT_QUANTILES),
                              "domains": len(DOMAINS), "base": "cv",
                              "max_residual_m": a.max_residual_m},
                "metrics": {"val_minADE": ade, "val_minFDE": fde,
                            "n_train": len(tr), "n_val": len(va)},
                "split": {"train": a.train_recordings, "val": a.val_recordings,
                          "by": "recording"}}, a.out)
    print("\n最佳 val minADE=%.3f m  minFDE=%.3f m → %s" % (ade, fde, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
