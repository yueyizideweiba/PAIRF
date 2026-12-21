#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""多模态轨迹预测：训练 + 验证 + 校准 + 测试（Stage 2）。

**这是 smoke 训练脚本**：默认只取少量 recording / 窗口 / epoch，用来验证"可学习、
概率守恒、校准可跑、checkpoint 可复现"。它的指标不能当论文结果 —— `metrics.json`
里带 `"kind": "smoke"` 与 `n`，`available=False` 时不给精度结论。

用法：
    $PY tools/train_multimodal.py --dataset inD --recordings 6 --samples 12 --epochs 8
    $PY tools/train_multimodal.py --dataset highD --out output/experiments/multimodal/run1
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "studio", "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import avf_config as C  # noqa: E402
from experiments import dataset_registry as reg  # noqa: E402
from experiments.prediction import calibration as CAL  # noqa: E402
from experiments.prediction import metrics as MT  # noqa: E402
from experiments.prediction import training_data as TD  # noqa: E402
from experiments.prediction.baselines import predict_baseline  # noqa: E402
from experiments.prediction.model import ModelSpec, build_model, model_signature  # noqa: E402
from experiments.prediction.predictor import save_checkpoint  # noqa: E402
from experiments.prediction.runner import batches_for_samples  # noqa: E402

DT_PRED = 0.2
HORIZON_S = 3.0
FUT_LEN = int(round(HORIZON_S / DT_PRED))
# 运行时由 --dt/--horizon 覆盖（模块级，供 _eval 使用）


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)


def _samples(dataset: str, recs, cfg, args, split: str):
    out = []
    for rid in recs:
        try:
            wins = TD.windows_for_recording(dataset, int(rid), config=cfg,
                                            n_samples=args.samples, stride=args.stride,
                                            history_frames=args.history,
                                            horizon_s=HORIZON_S)
        except Exception as exc:  # noqa: BLE001
            print("  [skip] rec %s: %r" % (rid, exc))
            continue
        for w in wins:
            s = TD.sample_from_window(w, dt_pred=DT_PRED, max_hist=args.history,
                                      horizon_s=HORIZON_S,
                                      include_context=bool(args.context_graph))
            if s is None:
                continue
            s.meta["split"] = split
            s.meta["_win"] = w          # 仅用于基线对照，不进入模型输入
            out.append(s)
    return out


def _loss(model, batch, normalizers, scales):
    out = model(batch["node_feat"], batch["node_mask"], batch["edge_index"],
                batch["edge_feat"], batch["edge_mask"], batch["ego_index"])
    traj = out["traj"]                     # [B,K,Tf,2] 局部
    gt_local = torch.zeros_like(traj[:, 0])  # [B,Tf,2]
    for i, (nrm, sc) in enumerate(zip(normalizers, scales)):
        gt = batch["gt"][i].numpy().astype(np.float64)
        # `to_local` already divides by scale_m; do NOT divide again.
        loc = nrm.to_local(gt)
        gt_local[i] = torch.from_numpy(loc.astype(np.float32))
    err = torch.linalg.norm(traj - gt_local.unsqueeze(1), dim=-1)     # [B,K,Tf]
    ade_k = err.mean(dim=-1)                                         # [B,K]
    best = ade_k.argmin(dim=1)
    reg = ade_k.gather(1, best.view(-1, 1)).squeeze(1)
    fde = err.gather(1, best.view(-1, 1, 1).expand(-1, 1, err.size(-1)))[:, 0, -1]
    # 未知标签：最优模态末点误差（换算回米）超过 2 m 视为"K 条都没覆盖"
    miss = (fde * torch.tensor(scales, dtype=torch.float32)) > 2.0
    label = torch.where(miss, torch.full_like(best, model.k), best)
    ce = F.cross_entropy(out["logits"], label)
    log_sigma = out["log_sigma"].gather(1, best.view(-1, 1)).squeeze(1)
    sigma = torch.exp(torch.clamp(log_sigma, -6.0, 3.0))
    nll = (0.5 * (fde ** 2) / (sigma ** 2) + log_sigma).mean()
    loss = reg.mean() + 1.0 * ce + 0.1 * nll
    return loss, {"reg": float(reg.mean()), "ce": float(ce), "nll": float(nll),
                  "miss_frac": float(miss.float().mean())}


def _eval(model, samples, split: str, cal=None, ckpt_id=None):
    if not samples:
        return {"available": False, "reason": "该 split 没有样本", "n": 0, "split": split}
    rows = batches_for_samples(model, samples, HORIZON_S, DT_PRED, calibration=cal,
                               checkpoint_id=ckpt_id)
    res = MT.evaluate(rows, n_min=20, split=split)
    res["per_sample_ok"] = all(abs(sum(m["prob"] for m in r["modes"]) + r["p_unknown"] - 1.0) < 1e-6
                               for r in rows)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="inD", choices=list(reg.DATASETS))
    ap.add_argument("--recordings", type=int, default=6)
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--stride", type=int, default=40)
    ap.add_argument("--history", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--horizon", type=float, default=3.0)
    ap.add_argument("--dt", type=float, default=0.2)
    ap.add_argument("--init-checkpoint", default=None,
                    help="从已有 model.pt 继续训练（只载权重，不载 optimizer）")
    ap.add_argument("--context-graph", action="store_true",
                    help="使用 lane/occluder/region 节点（node_dim=20；v6 为 14）")
    args = ap.parse_args()
    global DT_PRED, HORIZON_S, FUT_LEN
    DT_PRED = float(args.dt)
    HORIZON_S = float(args.horizon)
    FUT_LEN = int(round(HORIZON_S / DT_PRED))
    _set_seed(int(args.seed))
    cfg = C.load_config()
    run_id = "smoke-%s-s%d-%d" % (args.dataset, int(args.seed), int(time.time()))
    out_dir = args.out or os.path.join(ROOT, "output", "experiments", "multimodal", run_id)
    os.makedirs(out_dir, exist_ok=True)
    ids = reg.list_recordings(args.dataset, config=cfg)[:max(3, int(args.recordings))]
    if len(ids) < 3:
        print("可用 recording 少于 3，无法划分 train/val/test")
        return 1
    split = TD.split_recordings(ids, seed=int(args.seed))
    pre = {"dt_pred": DT_PRED, "horizon_s": HORIZON_S, "future_len": FUT_LEN,
           "history_frames": int(args.history), "max_nodes": 16,
           "scale_policy": "speed_horizon_v1（1.2×max(3 m/s, ego_speed)×horizon，夹在 10–250 m）",
           "graph_version": "interaction-graph/1.0.0"}
    shash = TD.split_hash(split, int(args.seed), pre)
    print("recording 划分：train=%s val=%s test=%s（split_hash=%s）"
          % (split["train"], split["val"], split["test"], shash))
    tr = _samples(args.dataset, split["train"], cfg, args, "train")
    va = _samples(args.dataset, split["val"], cfg, args, "val")
    te = _samples(args.dataset, split["test"], cfg, args, "test")
    print("样本：train=%d val=%d test=%d" % (len(tr), len(va), len(te)))
    if not tr:
        print("训练样本为 0，终止（不改数据、不伪造指标）")
        return 1
    spec = ModelSpec(d_node=(20 if args.context_graph else 14),
                     d=int(args.d), k_modes=int(args.k), future_len=FUT_LEN)
    model = build_model(spec)
    if args.init_checkpoint:
        ck = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        sd = dict(ck["state_dict"])
        # v6(14) -> v7(20)：node_in 第一层扩展，前 14 列继承，context 列置零。
        key = "node_in.0.weight"
        if key in sd and sd[key].shape[1] != spec.d_node:
            old = sd[key]
            new = torch.zeros((old.shape[0], spec.d_node), dtype=old.dtype)
            new[:, :old.shape[1]] = old
            sd[key] = new
            print("扩展 node_in：%d -> %d（前 %d 列继承 v6）"
                  % (old.shape[1], spec.d_node, old.shape[1]))
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print("初始化权重：%s（epoch=%s, missing=%d, unexpected=%d）"
              % (args.init_checkpoint, (ck.get("meta") or {}).get("epoch"),
                 len(missing), len(unexpected)))
    opt = torch.optim.Adam(model.parameters(), lr=float(args.lr))
    best = None
    hist = []
    for ep in range(1, int(args.epochs) + 1):
        model.train()
        order = np.random.RandomState(ep).permutation(len(tr))
        tot = {"reg": 0.0, "ce": 0.0, "nll": 0.0, "miss_frac": 0.0}
        nb = 0
        for bi in range(0, len(order), 8):
            chunk = [tr[i] for i in order[bi:bi + 8]]
            batch = TD.batch_tensors(chunk)
            loss, parts = _loss(model, batch,
                                [s.graph.normalizer for s in chunk],
                                [s.graph.normalizer.scale_m for s in chunk])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            for k in tot:
                tot[k] += parts[k]
            nb += 1
        vres = _eval(model, va, "val")
        print("epoch %2d  reg %.3f  ce %.3f  nll %.3f  miss %.2f｜val ADE %s FDE %s"
              % (ep, tot["reg"] / max(1, nb), tot["ce"] / max(1, nb), tot["nll"] / max(1, nb),
                 tot["miss_frac"] / max(1, nb),
                 vres.get("min_ade_m"), vres.get("min_fde_m")), flush=True)
        hist.append({"epoch": ep, **{k: tot[k] / max(1, nb) for k in tot},
                     "val": {k: vres.get(k) for k in ("available", "n", "min_ade_m",
                                                      "min_fde_m", "miss_rate")}})
        key = vres.get("min_ade_m") if vres.get("available") else None
        if key is not None and (best is None or key < best[0]):
            best = (key, ep)
            save_checkpoint(os.path.join(out_dir, "model.pt"), model, {
                "dataset": args.dataset, "recordings": ids, "split": split,
                "split_hash": shash, "preprocess": pre, "epoch": ep,
                "seed": int(args.seed), "torch": torch.__version__,
                "kind": "smoke", "note": "smoke 训练产物，不是论文结果"})
    if best is None:
        print("验证集始终不可用（样本不足），保存最后一轮 checkpoint 但不做结论")
        save_checkpoint(os.path.join(out_dir, "model.pt"), model,
                        {"dataset": args.dataset, "recordings": ids, "split": split,
                         "split_hash": shash, "preprocess": pre, "epoch": int(args.epochs),
                         "seed": int(args.seed), "torch": torch.__version__,
                         "kind": "smoke", "note": "未产生可用验证指标"})
    # 校准：只用 val 的 logits + miss 标签
    cal = {"status": "insufficient_samples", "calibration_id": None,
           "note": "val 样本不足，p_u 未校准"}
    vrows = batches_for_samples(model, va, HORIZON_S, DT_PRED) if va else []
    if len(vrows) >= 10:
        logits = [r["_logits"] for r in vrows]
        miss = []
        for r in vrows:
            mm = MT.min_ade_fde(r["modes"], r["gt_xy"])
            miss.append(bool(mm["min_fde"] > 2.0))
        cal = CAL.fit_unknown(logits, miss, target_miss=0.15, calibration_split="val")
        CAL.save(os.path.join(out_dir, "unknown_calibration.json"), cal)
    # 校准质量（在 val 上；测试集不参与校准也不用于选阈值）
    pu_quality = {"available": False, "reason": "val 样本不足以评估"}
    if len(vrows) >= 10 and cal.get("status") == "ok":
        logits_v = [r["_logits"] for r in vrows]
        miss_v = [bool(MT.min_ade_fde(r["modes"], r["gt_xy"])["min_fde"] > 2.0) for r in vrows]
        pu_quality = CAL.quality(cal, logits_v, miss_v)
    test = _eval(model, te, "test", cal=cal if cal.get("status") == "ok" else None)
    manifest = {}
    for split_name, samples_ in (("train", tr), ("val", va), ("test", te)):
        per = {}
        for smp in samples_:
            rid = str(smp.meta.get("recording_id"))
            per[rid] = per.get(rid, 0) + 1
        manifest[split_name] = dict(sorted(per.items(), key=lambda kv: int(kv[0])))
    # 基线对照（同 test 样本，仅用于管线对照，不与模型结果混排）
    baselines = {}
    for name in ("cv_baseline", "ca_baseline"):
        rows = []
        for s in te:
            win = s.meta.get("_win")
            if win is None:
                continue
            try:
                b = predict_baseline(win.online_context(), model_type=name,
                                     horizon_s=HORIZON_S, dt=DT_PRED)
                d = b.to_dict()
                d["gt_xy"] = np.asarray(s.gt_xy, dtype=np.float64).tolist()
                rows.append(d)
            except Exception as exc:  # noqa: BLE001
                rows.append({"error": repr(exc)})
        rows = [r for r in rows if "modes" in r]
        baselines[name] = MT.evaluate(rows, n_min=20, split="test") if rows else {
            "available": False, "reason": "没有可控样本", "n": 0}
        baselines[name]["kind"] = "baseline"
    metrics = {"kind": "smoke", "dataset": args.dataset, "seed": int(args.seed),
               "split": split, "split_hash": shash, "preprocess": pre,
               "n_samples": {"train": len(tr), "val": len(va), "test": len(te)},
               "history": hist, "val": _eval(model, va, "val"),
               "test": test, "baselines": baselines, "calibration": cal,
               "pu_quality": pu_quality,
               "manifest": manifest,
               "deps": {"python": sys.version.split()[0], "torch": torch.__version__,
                        "numpy": np.__version__},
               "signature": model_signature(model),
               "note": "smoke 训练：仅验证链路可跑与概率守恒；n 小，不作精度结论"}
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)
    print("\n测试：%s" % {k: test.get(k) for k in ("available", "n", "min_ade_m",
                                                "min_fde_m", "miss_rate", "mixture_nll",
                                                "coverage", "p_unknown_mean")})
    for name, b in baselines.items():
        print("基线 %-11s ADE=%s FDE=%s miss=%s n=%s"
              % (name, b.get("min_ade_m"), b.get("min_fde_m"), b.get("miss_rate"), b.get("n")))
    print("校准：status=%s id=%s p_u_star=%s" % (cal.get("status"), cal.get("calibration_id"),
                                              cal.get("p_u_star")))
    print("产物目录：%s（model.pt / metrics.json / unknown_calibration.json）" % out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
