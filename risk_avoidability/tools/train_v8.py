#!/usr/bin/env python
"""Train v8 (Graph-GRU + CTRV + CV residual) with mixture NLL."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "studio", "backend"))

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG  # noqa: E402
from experiments.prediction import training_data as TD  # noqa: E402
from experiments.prediction.model_v8 import GraphGRUCTRV, MODEL_FORMAT_V8, MODEL_TYPE_V8  # noqa: E402
from experiments.prediction.graph_builder import recommended_scale  # noqa: E402

DT = 0.2
HZ = 5.0
TF = 25


def _split(dataset, cfg, n_rec):
    recs = REG.list_recordings(dataset, config=cfg)[:max(3, int(n_rec))]
    vals = [r for i, r in enumerate(recs) if i % 5 == 0]
    test = [r for i, r in enumerate(recs) if i % 7 == 0 and r not in vals]
    train = [r for r in recs if r not in vals and r not in test]
    return {"train": train[:max(3, int(len(train) * 0.8))],
            "val": vals, "test": test or vals[:1]}


def _samples(dataset, recs, cfg, n_samples, stride, history, context=False):
    out = []
    for rid in recs:
        try:
            wins = TD.windows_for_recording(dataset, int(rid), config=cfg,
                                            n_samples=n_samples, stride=stride,
                                            history_frames=history, horizon_s=HZ)
        except Exception as exc:  # noqa: BLE001
            print("skip", dataset, rid, repr(exc)[:80]); continue
        for w in wins:
            s = TD.sample_from_window(w, dt_pred=DT, max_hist=history, horizon_s=HZ,
                                      include_context=bool(context))
            if s is not None:
                s.meta["_win"] = w
                out.append(s)
    return out


def _loss(model, batch, samples):
    out = model(batch["node_feat"], batch["node_mask"], batch["edge_index"],
                batch["edge_feat"], batch["edge_mask"], batch["ego_index"],
                ego_vel_local=batch.get("ego_vel_local"),
                ego_acc_local=batch.get("ego_acc_local"),
                domain_id=batch.get("domain_id"))
    traj = out["traj"]
    gt = torch.zeros_like(traj[:, 0])
    for i, s in enumerate(samples):
        loc = s.graph.normalizer.to_local(np.asarray(s.gt_xy, dtype=np.float64))
        gt[i] = torch.from_numpy(loc.astype(np.float32))
    diff = traj - gt.unsqueeze(1)                       # [B,K,T,2]
    err = torch.linalg.norm(diff, dim=-1)               # [B,K,T]
    if out.get("log_sigma_steps") is not None:
        sig2 = torch.exp(out["log_sigma_steps"]).clamp(0.03, 5.0)  # [B,K,T,2]
        logp = (-0.5 * (diff / sig2) ** 2 - torch.log(sig2)
                - 0.5 * math.log(2 * math.pi)).sum(dim=(-1, -2))
    else:
        sig = torch.exp(out["log_sigma"]).clamp_min(0.05).unsqueeze(-1)
        logp = (-0.5 * (err / sig) ** 2 - torch.log(sig)
                - 0.5 * math.log(2 * math.pi)).sum(-1)            # [B,K]
    logits = out["logits"]
    pi = torch.softmax(logits, dim=-1)[:, :model.k]
    mix = torch.logsumexp(torch.log(pi.clamp_min(1e-8)) + logp, dim=-1)
    nll = -mix.mean()
    # NLL alone can be minimized by inflating sigma; add a small best-mode
    # displacement term and a control-magnitude term to keep the CTRV decoder
    # anchored to the data / CV residual.
    ade_k = err.mean(-1)
    ade = ade_k.min(-1).values.mean()
    best = ade_k.argmin(-1)
    fde = err[torch.arange(err.size(0)), best, -1]
    scales_t = torch.tensor([float(x.graph.normalizer.scale_m) for x in samples],
                            dtype=fde.dtype, device=fde.device)
    miss = fde * scales_t > 2.0
    label = torch.where(miss, torch.full_like(best, model.k), best)
    ce = F.cross_entropy(out["logits"], label)
    ctrl = (out["residual"] ** 2).mean()
    loss = nll + 2.0 * ade + 0.05 * ctrl + 1.0 * ce
    return loss, {"nll": float(nll), "ade": float(ade), "ce": float(ce),
                  "ctrl": float(ctrl),
                  "p_u": float(torch.softmax(logits, -1)[:, -1].mean())}


def _eval(model, samples, horizon, dt, device=None):
    device = device or next(model.parameters()).device
    model.eval()
    rows = []
    with torch.no_grad():
        for i in range(0, len(samples), 32):
            chunk = samples[i:i + 32]
            b = TD.batch_tensors(chunk)
            b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
            out = model(b["node_feat"], b["node_mask"], b["edge_index"],
                        b["edge_feat"], b["edge_mask"], b["ego_index"],
                        ego_vel_local=b.get("ego_vel_local"),
                        ego_acc_local=b.get("ego_acc_local"),
                        domain_id=b.get("domain_id"))
            for j, s in enumerate(chunk):
                traj = out["traj"][j].detach().cpu().numpy()
                world = s.graph.normalizer.from_local(traj.reshape(-1, 2)).reshape(traj.shape)
                gt = np.asarray(s.gt_xy, dtype=np.float64)
                err = np.linalg.norm(world - gt[None], axis=-1)  # [K,T]
                ade = err.mean(-1); fde = err[:, -1]
                rows.append((float(ade.min()), float(fde.min())))
    if not rows:
        return {}
    a = np.asarray(rows)
    return {"available": True, "n": len(rows), "min_ade_m": round(float(a[:, 0].mean()), 4),
            "min_fde_m": round(float(a[:, 1].mean()), 4),
            "miss_rate": round(float((a[:, 1] > 2.0).mean()), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="inD")
    ap.add_argument("--recordings", type=int, default=33)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--stride", type=int, default=300)
    ap.add_argument("--history", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--cov", action="store_true")
    ap.add_argument("--context-graph", action="store_true",
                    help="把 lane/occluder/region 节点与 in_lane/occludes 边放进 GNN 张量（node_dim=20）")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--domains", type=int, default=0)
    ap.add_argument("--init-checkpoint", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = C.load_config()
    split = _split(args.dataset, cfg, args.recordings)
    print("split", split)
    ctx_graph = bool(args.context_graph)
    tr = _samples(args.dataset, split["train"], cfg, args.samples, args.stride,
                  args.history, context=ctx_graph)
    va = _samples(args.dataset, split["val"], cfg, args.samples, args.stride,
                  args.history, context=ctx_graph)
    te = _samples(args.dataset, split["test"], cfg, args.samples, args.stride,
                  args.history, context=ctx_graph)
    print("samples", len(tr), len(va), len(te))
    if not tr:
        return 1
    d_node = int(tr[0].graph.node_feat.shape[-1])
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available())
                          else "cpu")
    print("node_dim", d_node, "context_graph", ctx_graph, "device", device, flush=True)
    model = GraphGRUCTRV(d_node=d_node, k_modes=args.k, d=args.d, future_len=TF, dt=DT,
                         use_cov=bool(args.cov), n_domains=int(args.domains))
    model.to(device)
    if args.init_checkpoint:
        _ck = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        _sd = _ck.get("state_dict") or {}
        missing, unexpected = model.load_state_dict(_sd, strict=False)
        print("init", args.init_checkpoint, "missing", len(missing),
              "unexpected", len(unexpected), flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best = None
    for ep in range(1, args.epochs + 1):
        model.train()
        order = np.random.RandomState(ep).permutation(len(tr))
        tot = {"nll": 0.0, "ade": 0.0, "ce": 0.0, "ctrl": 0.0, "p_u": 0.0}
        nb = 0
        for bi in range(0, len(order), 8):
            ss = [tr[i] for i in order[bi:bi + 8]]
            b = TD.batch_tensors(ss)
            b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
            loss, parts = _loss(model, b, ss)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            for k in tot:
                tot[k] += parts[k]
            nb += 1
        msg = "epoch %2d  nll %.3f  ade %.3f  p_u %.2f" % (
            ep, tot["nll"] / nb, tot["ade"] / nb, tot["p_u"] / nb)
        if va:
            vm = _eval(model, va, HZ, DT, device)
            msg += "｜val ADE %.3f FDE %.3f" % (vm.get("min_ade_m", -1), vm.get("min_fde_m", -1))
            if best is None or vm.get("min_ade_m", 1e9) < best:
                best = vm.get("min_ade_m")
                os.makedirs(args.out, exist_ok=True)
                torch.save({"format": MODEL_FORMAT_V8, "signature": {
                    "type": MODEL_TYPE_V8, "d": args.d, "k_modes": args.k,
                    "future_len": TF, "dt": DT, "node_dim": int(d_node), "base": "ca",
                    "context": ctx_graph,
                    "cov": bool(args.cov), "domains": int(args.domains)},
                    "state_dict": model.state_dict(),
                    "meta": {"epoch": ep, "dataset": args.dataset,
                             "split": split, "preprocess": {"dt_pred": DT, "horizon_s": HZ},
                             "val": vm}}, os.path.join(args.out, "model.pt"))
        print(msg + "  ce %.3f" % (tot["ce"] / nb), flush=True)
    test = _eval(model, te, HZ, DT, device) if te else {}
    print("test", test)
    os.makedirs(args.out, exist_ok=True)
    torch.save({"format": MODEL_FORMAT_V8, "signature": {
        "type": MODEL_TYPE_V8, "d": args.d, "k_modes": args.k,
        "future_len": TF, "dt": DT, "node_dim": int(d_node), "base": "ca",
                    "context": ctx_graph,
                    "cov": bool(args.cov), "domains": int(args.domains)},
        "state_dict": model.state_dict(),
        "meta": {"epoch": args.epochs, "dataset": args.dataset, "split": split,
                 "preprocess": {"dt_pred": DT, "horizon_s": HZ}, "test": test}},
        os.path.join(args.out, "model.pt"))
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump({"split": split, "test": test}, fh, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
