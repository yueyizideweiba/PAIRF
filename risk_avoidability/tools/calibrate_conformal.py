#!/usr/bin/env python
"""拟合并检验共形预测区域（逐步、可分组）。

把校准集/测试集按 recording 划分（不是按窗口随机划分），避免同一段轨迹
同时出现在两边造成的信息泄漏——相邻帧的窗口高度相关，随机划分会让覆盖率
看起来虚高。

用法：
  python tools/calibrate_conformal.py --datasets inD rounD highD exiD \
      --cal-recordings 0 1 --test-recordings 2 --frames 60 \
      --out runs/conformal/conformal.json
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG  # noqa: E402
from experiments import levelx_adapter as LA  # noqa: E402
from experiments.prediction import conformal as CF  # noqa: E402
from experiments.prediction.baselines import predict_baseline  # noqa: E402

HORIZON, DT = 3.0, 0.2
MAX_AGENTS = 6


def _make_predictor(args):
    if not args.checkpoint:
        return None
    import torch
    fmt = torch.load(args.checkpoint, map_location="cpu",
                     weights_only=False).get("format")
    from experiments.prediction.model_cqr import MODEL_FORMAT_QTP
    if fmt == MODEL_FORMAT_QTP:
        from experiments.prediction.predictor_qtp import PredictorQTP
        return PredictorQTP(checkpoint_path=args.checkpoint, horizon_s=HORIZON, dt=DT,
                            max_hist=args.history)
    from experiments.prediction import calibration as CAL
    from experiments.prediction.predictor_v8 import PredictorV8
    cal = CAL.load(args.calibration) if args.calibration else None
    return PredictorV8(checkpoint_path=args.checkpoint, horizon_s=HORIZON, dt=DT,
                       max_hist=args.history, calibration=cal)


def _predict(ctx, predictor):
    if predictor is None:
        return predict_baseline(ctx, model_type=("ca_baseline" if False else "cv_baseline"),
                                horizon_s=HORIZON, dt=DT)
    return predictor.predict(ctx)


def collect(dataset, recordings, frames, start, stride, history, predictor, cfg,
            with_features=False):
    """返回 [N][T] 的非一致性分数；with_features 时同时返回难度特征。

    每个 (窗口, 参与者) 是一个样本。
    """
    data_dir = REG.resolve_data_dir(dataset, cfg)
    out, feats = [], []
    n_steps = int(round(HORIZON / DT))
    for rid in recordings:
        try:
            rec = LA.read_recording(dataset, data_dir, int(rid))
        except Exception as exc:  # noqa: BLE001
            print("  跳过 %s r%s: %r" % (dataset, rid, exc)[:90])
            continue
        fps = float(rec.get("fps") or 25.0)
        fut = int(round(HORIZON * fps))
        # 选在整个区间都可见的 ego
        for f in range(start, start + frames * stride, stride):
            cands = [int(t) for t, tr in rec["tracks"].items()
                     if all(x in tr for x in (f, f + fut))]
            if not cands:
                continue
            ego = cands[0]
            try:
                win = LA.build_window(dataset, int(rid), f, ego,
                                      history_frames=history, future_frames=fut,
                                      data_dir=data_dir, config=cfg,
                                      require_future=True)
            except Exception:  # noqa: BLE001
                continue
            ctx = win.online_context()
            ego_st = (ctx.tracks.get(ego) or {}).get(f)
            if ego_st is None:
                continue
            # 取 ego 附近的参与者作为预测对象
            near = []
            for tid in ctx.track_ids:
                st = (ctx.tracks.get(int(tid)) or {}).get(f)
                if st is None:
                    continue
                d = math.hypot(st.position[0] - ego_st.position[0],
                               st.position[1] - ego_st.position[1])
                if d <= 60.0:
                    near.append((d, int(tid)))
            for _, tid in sorted(near)[:MAX_AGENTS]:
                gt = win.future_ground_truth.get(int(tid)) or {}
                # 真值重采样到预测步长
                step = max(1, int(round(DT * fps)))
                truth = []
                for i in range(1, n_steps + 1):
                    st = gt.get(f + i * step)
                    if st is None:
                        break
                    truth.append([float(st.position[0]), float(st.position[1])])
                if len(truth) < n_steps:
                    continue
                try:
                    b = _predict(dataclasses.replace(ctx, ego_id=int(tid)), predictor)
                except Exception:  # noqa: BLE001
                    continue
                mu = np.asarray([m.xy[:n_steps] for m in b.modes], dtype=np.float64)
                if mu.ndim != 3 or mu.shape[1] < n_steps:
                    continue
                sg = []
                for m in b.modes:
                    prof = ((m.meta or {}).get("cov_profile") or {}).get("cov")
                    if prof and len(prof) >= n_steps:
                        sg.append([max(1e-3, math.sqrt(max(0.0, prof[t][0])))
                                   for t in range(n_steps)])
                    else:
                        sg.append([max(1e-3, float(m.sigma_m))] * n_steps)
                sg = np.asarray(sg, dtype=np.float64)
                s = CF.nonconformity(mu, sg, np.asarray(truth))
                if np.all(np.isfinite(s)):
                    out.append([float(x) for x in s])
                    if with_features:
                        feats.append(CF.difficulty_features(ctx, int(tid)))
    return (out, feats) if with_features else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["inD", "rounD", "highD", "exiD"])
    ap.add_argument("--cal-recordings", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--test-recordings", nargs="+", type=int, default=[2])
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--start", type=int, default=40)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--history", type=int, default=12)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--calibration", default=None)
    ap.add_argument("--out", default="runs/conformal/conformal.json")
    ap.add_argument("--adaptive", action="store_true",
                    help="同时拟合难度模型，输出归一化（自适应）共形并与标准版对比")
    a = ap.parse_args()

    cfg = C.load_config()
    predictor = _make_predictor(a)
    cal_scores, cal_groups, te_scores, te_groups = [], [], [], []
    cal_feats, te_feats = [], []
    for ds in a.datasets:
        # highD 的 recording 从 1 开始编号
        shift = 1 if ds == "highD" else 0
        cr = [r + shift for r in a.cal_recordings]
        tr = [r + shift for r in a.test_recordings]
        print("[校准] %s recordings=%s" % (ds, cr))
        s, fc = collect(ds, cr, a.frames, a.start, a.stride, a.history, predictor, cfg,
                        with_features=True)
        cal_scores += s
        cal_groups += [ds] * len(s)
        cal_feats += fc
        print("   样本 %d" % len(s))
        print("[测试] %s recordings=%s" % (ds, tr))
        s2, ft = collect(ds, tr, a.frames, a.start, a.stride, a.history, predictor, cfg,
                         with_features=True)
        te_scores += s2
        te_groups += [ds] * len(s2)
        te_feats += ft
        print("   样本 %d" % len(s2))

    if not cal_scores:
        print("校准集为空，退出"); return 1
    cal = CF.fit(cal_scores, alpha=a.alpha, groups=cal_groups, min_samples=30)
    cal["provenance"] = {
        "predictor": (type(predictor).__name__ + ":" + str(a.checkpoint)) if a.checkpoint else "cv_baseline",
        "horizon_s": HORIZON, "dt": DT,
        "cal_recordings": a.cal_recordings, "test_recordings": a.test_recordings,
        "split": "by_recording（不是按窗口随机划分，避免相邻帧泄漏）"}
    # --adaptive 时，a.out（求解器实际加载的那份）留给自适应校准；Mondrian-only
    # 版本只作对比基线，另存一份，不让它被误当成生产文件。
    baseline_path = a.out.replace(".json", "_mondrian_only.json") if a.adaptive else a.out
    CF.save(baseline_path, cal)
    wrote_primary = not a.adaptive
    print("\n写出 %s  status=%s" % (baseline_path, cal["status"]))
    print("\n逐数据集 q̂（第1步 / 中点 / 末步）与校准样本数：")
    T = cal["horizon_steps"]
    for g, blk in sorted(cal["groups"].items()):
        q = blk["q"]
        def f(x): return "n/a" if x is None else "%.2f" % x
        print("  %-6s n=%-5d %s  q=[%s → %s → %s]"
              % (g, blk["n"], blk["status"], f(q[0]), f(q[T // 2]), f(q[-1])))
    if te_scores:
        cov = CF.coverage(te_scores, cal, groups=te_groups)
        print("\n留出 recording 上的经验覆盖率（目标 ≥ %.2f）：" % cov["target"])
        print("  边缘覆盖率 = %s （n=%d）" % (cov["marginal"], cov["n"]))
        for g in sorted(set(te_groups)):
            idx = [i for i, x in enumerate(te_groups) if x == g]
            c = CF.coverage([te_scores[i] for i in idx], cal, groups=[g] * len(idx))
            print("  %-6s %s (n=%d)" % (g, c["marginal"], c["n"]))
        ps = cov["per_step"]
        print("  逐步覆盖率: " + " ".join("%.2f" % x for x in ps if x is not None))

    # ---- 自适应（归一化）共形：同一组分数除以难度 u(x) 再校准
    if a.adaptive and cal_feats:
        import numpy as _np
        base = _np.array([_np.nanmedian(r) for r in cal_scores])
        dm = CF.fit_difficulty(cal_feats, base)
        print("\n难度模型: %s (n=%s)" % (dm.get("status"), dm.get("n")))
        if dm.get("status") == "ok":
            uc = _np.array([CF.difficulty(dm, f) for f in cal_feats])
            ut = _np.array([CF.difficulty(dm, f) for f in te_feats])
            cal_n = [[v / u for v in row] for row, u in zip(cal_scores, uc)]
            te_n = [[v / u for v in row] for row, u in zip(te_scores, ut)]
            cal2 = CF.fit(cal_n, alpha=a.alpha, groups=cal_groups, min_samples=30)
            cal2["difficulty_model"] = dm
            cal2["normalized"] = True
            cal2["provenance"] = dict(cal.get("provenance") or {},
                                      normalized="scores divided by u(x)")
            # 这份带 difficulty_model 的校准文件是**生产文件**：求解器
            # （experiments/runner.py._apply_conformal → conformal.apply_to_batch）
            # 会在能拿到 ctx/pid 时自动按 u(x) 做自适应缩放，拿不到时安全退化为
            # 纯 Mondrian 半径（不静默，info.difficulty_applied=False）。
            CF.save(a.out, cal2)
            wrote_primary = True
            print("写出生产用自适应校准 %s" % a.out)
            cov2 = CF.coverage(te_n, cal2, groups=te_groups)
            print("自适应共形: 边缘覆盖率 = %s (目标 %.2f)"
                  % (cov2["marginal"], cov2["target"]))
            # 区间宽度对比：标准 = q̂；自适应 = q̂'·u(x)
            w1 = _np.array([[CF.radius(cal, t, g) for t in range(cal["horizon_steps"])]
                            for g in te_groups], dtype=float)
            w2 = _np.array([[CF.radius(cal2, t, g) * u
                             for t in range(cal2["horizon_steps"])]
                            for g, u in zip(te_groups, ut)], dtype=float)
            print("平均区间半径: 标准 %.2f → 自适应 %.2f (%+.1f%%)"
                  % (_np.nanmean(w1), _np.nanmean(w2),
                     100.0 * (_np.nanmean(w2) / _np.nanmean(w1) - 1.0)))
            # 条件覆盖：按难度三分位分层
            qs = _np.quantile(ut, [1 / 3, 2 / 3])
            strata = ["easy" if u <= qs[0] else ("hard" if u > qs[1] else "medium")
                      for u in ut]
            c1 = CF.conditional_coverage(te_scores, cal, strata, te_groups)
            c2 = CF.conditional_coverage(te_n, cal2, strata, te_groups)
            print("\n条件覆盖率（按难度分层，越均匀越好）：")
            print("  %-8s %-18s %-18s" % ("难度", "标准共形", "自适应共形"))
            for k in ("easy", "medium", "hard"):
                print("  %-8s %-18s %-18s"
                      % (k, c1.get(k, {}).get("coverage"), c2.get(k, {}).get("coverage")))
            print("  %-8s %-18s %-18s" % ("极差", c1.get("_spread"), c2.get("_spread")))
            print("  %-8s %-18s %-18s" % ("最差组", c1.get("_worst"), c2.get("_worst")))
    if not wrote_primary:
        # 请求了 --adaptive 但难度模型没拟合成功（样本不足等）：不能让生产路径
        # 加载的 a.out 缺失，退回纯 Mondrian 校准，并明确告知这不是自适应版本。
        CF.save(a.out, cal)
        print("\n难度模型未就绪，生产文件 %s 退回纯 Mondrian 校准（非自适应）" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
