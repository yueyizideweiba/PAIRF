#!/usr/bin/env python
"""论文用序列实验：逐帧风险 + 关键帧风险场 + 基线对照，落盘为 JSON。

与 runs/main 的窗口实验互补：这里固定一个 ego 跑连续若干帧，产出画图所需的
全部中间量（风险场网格、可规避集、相态、基线指标、轨迹），不做控制闭环。
"""
from __future__ import annotations

import argparse, dataclasses, json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG, levelx_adapter as LA  # noqa: E402
from experiments.prediction.baselines import predict_baseline  # noqa: E402
from experiments.prediction import conformal as CF  # noqa: E402
from experiments.outputs import risk_field as RF  # noqa: E402
from experiments.solver import action_conditioned_solver as ACS  # noqa: E402

PARAMS = {"mu": 0.8, "t_react": 0.7, "jerk_mps3": 20.0, "cap_brake_mps2": 7.75,
          "cap_lat_mps2": 7.75, "lateral_clearance_margin_m": 0.2}
HORIZON, DT, EPS, RADIUS, MAXP = 3.0, 0.2, 0.05, 60.0, 5


def speed(st): return math.hypot(float(st.velocity[0]), float(st.velocity[1]))


def baselines(ego, others):
    """前方同向目标的 TTC / THW / RSS 余量（只作对照，不是标定概率）。"""
    from experiments.solver.primitives import obb_gap
    ve = speed(ego)
    yaw = float(ego.yaw)
    fwd = np.array([math.sin(yaw), math.cos(yaw)])
    best = (None, None, None)
    for o in others:
        d = np.array([o.position[0] - ego.position[0], o.position[1] - ego.position[1]])
        if d @ fwd <= 0:
            continue
        gap = max(0.0, obb_gap(ego.position, yaw, ego.dimensions,
                               o.position, float(o.yaw), o.dimensions))
        vo = np.array([o.velocity[0], o.velocity[1]]) @ fwd
        closing = ve - vo
        ttc = gap / closing if closing > 0.1 else None
        thw = gap / ve if ve > 0.1 else None
        rss = gap - (ve * 0.7 + ve * ve / (2 * 7.75) - max(0.0, vo) ** 2 / (2 * 7.75))
        cur = (ttc, thw, rss)
        if best[0] is None or (ttc is not None and ttc < best[0]):
            best = cur
    return best


def risk_of(ttc, thw, rss):
    """把基线映射到 0..1 的显示尺度（线性截断，仅用于同图对照）。"""
    r1 = 0.0 if ttc is None else float(np.clip(1.0 - ttc / 5.0, 0, 1))
    r2 = 0.0 if thw is None else float(np.clip(1.0 - thw / 3.0, 0, 1))
    r3 = 0.0 if rss is None else float(np.clip(-rss / 20.0, 0, 1))
    return r1, r2, r3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--recording", type=int, default=0)
    ap.add_argument("--start", type=int, default=40)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--history", type=int, default=12)
    ap.add_argument("--ego", default="auto")
    ap.add_argument("--conformal", default=None)
    ap.add_argument("--checkpoint", default=None, help="QTP checkpoint；不给则用 CV 基线")
    ap.add_argument("--field-half", type=float, default=28.0)
    ap.add_argument("--field-res", type=float, default=2.0)
    ap.add_argument("--n-keyframes", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cfg = C.load_config()
    dd = REG.resolve_data_dir(a.dataset, cfg)
    rec = LA.read_recording(a.dataset, dd, a.recording)
    fps = float(rec.get("fps") or 25.0)
    fut = int(round(HORIZON * fps))
    cal = CF.load(a.conformal) if a.conformal else None
    predictor = None
    if a.checkpoint:
        from experiments.prediction.predictor_qtp import PredictorQTP
        predictor = PredictorQTP(a.checkpoint, horizon_s=HORIZON, dt=DT,
                                 max_hist=a.history)

    def _pred(c):
        if predictor is not None:
            return predictor.predict(c)
        return predict_baseline(c, model_type="cv_baseline", horizon_s=HORIZON, dt=DT)

    if str(a.ego).isdigit():
        ego = int(a.ego)
    else:
        best, bn = None, -1
        for tid, tr in rec["tracks"].items():
            if a.start not in tr:
                continue
            n = sum(1 for f in range(a.start, a.start + a.frames) if f in tr)
            if n > bn:
                best, bn = int(tid), n
        ego = best
    print("dataset=%s rec=%d ego=%s fps=%g" % (a.dataset, a.recording, ego, fps))

    series, tracks_xy = [], {}
    for f in range(a.start, a.start + a.frames):
        try:
            win = LA.build_window(a.dataset, a.recording, f, ego,
                                  history_frames=a.history, future_frames=fut,
                                  data_dir=dd, config=cfg, require_future=False)
        except Exception:
            continue
        ctx = win.online_context()
        est = (ctx.tracks.get(ego) or {}).get(f)
        if est is None:
            continue
        near = []
        for t in ctx.track_ids:
            st = (ctx.tracks.get(int(t)) or {}).get(f)
            if st is None or int(t) == ego:
                continue
            d = math.hypot(st.position[0] - est.position[0], st.position[1] - est.position[1])
            if d <= RADIUS:
                near.append((d, int(t)))
        pids = [t for _, t in sorted(near)[:MAXP]]
        if not pids:
            continue
        batches = {}
        for p in pids:
            b = _pred(dataclasses.replace(ctx, ego_id=int(p)))
            if cal is not None:
                b, _ = CF.apply_to_batch(b, cal, group=a.dataset)
            batches[int(p)] = b
        try:
            res = ACS.solve(ctx, batches, PARAMS, horizon_s=HORIZON, dt=DT, epsilon=EPS,
                            samples_per_mode=4, min_samples=1, unknown_aggregation="max")
        except Exception as exc:
            print("  solve fail f=%d %r" % (f, exc)); continue
        others = [(ctx.tracks.get(p) or {}).get(f) for p in pids]
        others = [o for o in others if o is not None]
        ttc, thw, rss = baselines(est, others)
        r1, r2, r3 = risk_of(ttc, thw, rss)
        for t in [ego] + pids:
            st = (ctx.tracks.get(int(t)) or {}).get(f)
            if st is not None:
                tracks_xy.setdefault(int(t), []).append(
                    [f, float(st.position[0]), float(st.position[1])])
        series.append({
            "frame": f, "p_hit0": round(float(res.p_hit0), 6),
            "a_c": round(float(res.a_c), 6), "a_e": round(float(res.a_e), 6),
            "phase": res.phase,
            "epsilon_eff": float((res.diagnostics or {}).get("epsilon_effective") or EPS),
            "p_unknown": round(float(res.action_risks[0].unknown_mass), 6),
            "participants": pids,
            "ego_speed": round(speed(est), 3),
            "ttc": ttc, "thw": thw, "rss": rss,
            "risk_ttc": r1, "risk_thw": r2, "risk_rss": r3})
    if not series:
        print("无有效帧"); return 1

    # 关键帧：风险最高的 n 帧（彼此至少隔 5 帧）
    order = sorted(series, key=lambda s: -s["p_hit0"])
    keys, used = [], []
    for s in order:
        if all(abs(s["frame"] - u) >= 5 for u in used):
            keys.append(s["frame"]); used.append(s["frame"])
        if len(keys) >= a.n_keyframes:
            break
    keys.sort()

    fields = []
    for kf in keys:
        win = LA.build_window(a.dataset, a.recording, kf, ego, history_frames=a.history,
                              future_frames=fut, data_dir=dd, config=cfg, require_future=False)
        ctx = win.online_context()
        row = next(s for s in series if s["frame"] == kf)
        batches = {}
        for p in row["participants"]:
            b = _pred(dataclasses.replace(ctx, ego_id=int(p)))
            if cal is not None:
                b, _ = CF.apply_to_batch(b, cal, group=a.dataset)
            batches[int(p)] = b
        fp = RF.compute(ctx, batches, half_m=a.field_half, res_m=a.field_res)
        fdet = RF.compute(ctx, batches, half_m=a.field_half, res_m=a.field_res,
                          probabilistic=False)
        av = RF.avoidable_set(fp, row["epsilon_eff"])
        agents = []
        for t in [ego] + list(row["participants"]):
            st = (ctx.tracks.get(int(t)) or {}).get(kf)
            if st is None:
                continue
            agents.append({"id": int(t), "x": float(st.position[0]),
                           "z": float(st.position[1]), "yaw": float(st.yaw),
                           "w": float(st.dimensions[0]), "l": float(st.dimensions[2]),
                           "speed": round(speed(st), 2), "is_ego": int(t) == ego,
                           "cls": str(st.cls)})
        preds = {}
        for p, b in batches.items():
            preds[str(p)] = []
            for m in b.modes:
                prof = ((m.meta or {}).get("cov_profile") or {}).get("cov")
                sig_steps = ([round(float(math.sqrt(max(0.0, c[0]))), 3) for c in prof]
                             if prof else None)
                preds[str(p)].append(
                    {"prob": round(float(m.prob), 4),
                     "sigma": round(float(m.sigma_m), 3),
                     "sigma_steps": sig_steps,
                     "xy": [[round(float(x), 2), round(float(z), 2)] for x, z in m.xy]})
        fields.append({"frame": kf, "extent": list(fp["extent"]),
                       "grid": [[round(float(v), 5) for v in r] for r in fp["grid"]],
                       "grid_det": [[round(float(v), 5) for v in r] for r in fdet["grid"]],
                       "avoidable_area_ratio": av["area_ratio"],
                       "agents": agents, "predictions": preds,
                       "p_hit0": row["p_hit0"], "phase": row["phase"],
                       "epsilon_eff": row["epsilon_eff"]})
        print("  关键帧 %d: p_hit0=%.3f phase=%s 可规避集占比=%.2f"
              % (kf, row["p_hit0"], row["phase"], av["area_ratio"]))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump({"dataset": a.dataset, "recording": a.recording, "ego": ego,
                   "fps": fps, "horizon_s": HORIZON, "dt": DT, "epsilon": EPS,
                   "conformal": a.conformal, "series": series, "fields": fields,
                   "tracks": {str(k): v for k, v in tracks_xy.items()},
                   "keyframes": keys}, fh, ensure_ascii=False)
    print("写出 %s（%d 帧, %d 个关键帧场）" % (a.out, len(series), len(fields)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
