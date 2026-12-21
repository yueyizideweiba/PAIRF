#!/usr/bin/env python
"""单数据集序列实验 + RiskNet 风格三联图（风险场 / 风险时序 / 轨迹）。

产物（每个数据集一份）：
  <out>/<dataset>_series.json
  <out>/<dataset>.png        # 上：3 个关键帧的稠密风险场；中：逐帧风险 + 基线；下：轨迹
以及 --compare 时的四数据集风险时序对比图 <out>/compare.png。

风险口径：
  * 决策风险 = 动作条件求解的 p_hit0（含未知质量，与主链一致）；
  * 空间场 = 预测占据风险场 R(x)=1-Π(1-p_j(x))（`outputs/occupancy_field`），
    做概率（模态混合+σ）与确定性（最大概率模态+0.5m）两种，供 Fig.11 对照；
  * 基线 = TTC / THW / RSS 余量，按显示尺度映射到 0..1，只做对照，不是标定概率。

用法：
  python risk_avoidability/tools/run_sequence_figure.py --dataset inD --recording 0 \
      --start 40 --frames 60 --checkpoint output/experiments/multimodal/inD-v8-ctx/model.pt \
      --calibration output/experiments/multimodal/inD-v8-ctx/unknown_calibration.json \
      --out risk_avoidability/runs/figs/inD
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
if os.path.join(ROOT, "studio", "backend") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "studio", "backend"))

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG  # noqa: E402
from experiments import levelx_adapter as LA  # noqa: E402
from experiments.prediction.baselines import predict_baseline  # noqa: E402
from experiments.outputs import spatial as SP  # noqa: E402
from experiments.solver import action_conditioned_solver as ACS  # noqa: E402

PARAMS = {"mu": 0.8, "t_react": 0.7, "jerk_mps3": 20.0,
          "cap_brake_mps2": 7.75, "cap_lat_mps2": 7.75,
          "lateral_clearance_margin_m": 0.2}
HORIZON = 3.0
DT = 0.2
EPS = 0.05
RADIUS = 60.0
MAX_PART = 5


def _speed(st):
    return math.hypot(float(st.velocity[0]), float(st.velocity[1]))


def _obb_gap(a, b):
    from experiments.solver.primitives import obb_gap
    return float(obb_gap(a.position, float(a.yaw), a.dimensions,
                         b.position, float(b.yaw), b.dimensions))


def _ttc_thw_rss(ego, others):
    """TTC/THW/RSS（RSS 用简化同向跟车式，仅作对照）。"""
    ttc, thw, rss = float("inf"), float("inf"), float("inf")
    v_e = _speed(ego)
    fx, fz = math.sin(ego.yaw), math.cos(ego.yaw)
    for st in others:
        gap = _obb_gap(ego, st)
        dx = float(st.position[0]) - float(ego.position[0])
        dz = float(st.position[1]) - float(ego.position[1])
        ahead = dx * fx + dz * fz                 # 纵向前方距离
        v_o = float(st.velocity[0]) * fx + float(st.velocity[1]) * fz
        if ahead <= 0 or v_o < -1.0:
            continue                              # 只对"前方同向"目标算 TTC/THW/RSS
        rel = v_e - v_o
        if rel > 0.1:
            ttc = min(ttc, max(0.0, gap) / rel)   # 车头净距 / 相对接近速度
        if v_e > 0.5:
            thw = min(thw, max(0.0, gap) / v_e)
        t_r, a_max, b_max = 0.7, 2.0, 4.0
        d_safe = (v_e * t_r + 0.5 * a_max * t_r * t_r
                  + max(0.0, v_e * v_e - max(0.0, v_o) ** 2) / (2.0 * b_max))
        rss = min(rss, gap - d_safe)
    return ttc, thw, rss


def _risk_from_baselines(ttc, thw, rss):
    r_ttc = 1.0 if not math.isfinite(ttc) and ttc != float("inf") else (
        0.0 if ttc == float("inf") else max(0.0, min(1.0, 1.0 - ttc / 5.0)))
    r_thw = 0.0 if thw == float("inf") else max(0.0, min(1.0, 1.0 - thw / 2.0))
    r_rss = 0.0 if rss == float("inf") else max(0.0, min(1.0, -rss / 10.0))
    return r_ttc, r_thw, r_rss


def _participants(ctx):
    ego = (ctx.tracks.get(int(ctx.ego_id)) or {}).get(int(ctx.frame))
    if ego is None:
        return []
    cands = []
    for tid, tr in ctx.tracks.items():
        if int(tid) == int(ctx.ego_id):
            continue
        st = tr.get(int(ctx.frame))
        if st is None:
            continue
        d = math.hypot(st.position[0] - ego.position[0],
                       st.position[1] - ego.position[1])
        if d <= RADIUS:
            cands.append((d, int(tid)))
    return [t for _, t in sorted(cands)[:MAX_PART]]


def _make_predictor(args):
    if not args.checkpoint:
        return None
    from experiments.prediction import calibration as CAL
    from experiments.prediction.predictor_v8 import PredictorV8
    cal = CAL.load(args.calibration) if args.calibration else None
    return PredictorV8(checkpoint_path=args.checkpoint, horizon_s=HORIZON, dt=DT,
                       max_hist=args.history, calibration=cal)


def _predict(ctx, pid, predictor):
    if predictor is None:
        return predict_baseline(ctx, model_type="cv_baseline", horizon_s=HORIZON, dt=DT)
    return predictor.predict(ctx)


def run(args):
    cfg = C.load_config()
    data_dir = REG.resolve_data_dir(args.dataset, cfg)
    rec = LA.read_recording(args.dataset, data_dir, int(args.recording))
    fps = float(rec.get("fps") or 25.0)
    fut = int(round(HORIZON * fps))
    ego = int(args.ego) if str(args.ego).isdigit() else None
    if ego is None:
        # 与 runner._pick_ego 完全一致：在 [start, start+fut] 内的可见帧数最多者
        best, best_n = None, -1
        for tid, tr in rec["tracks"].items():
            if int(args.start) not in tr:
                continue
            n = sum(1 for f in range(int(args.start), int(args.start) + fut + 1)
                    if f in tr)
            if n > best_n:
                best, best_n = int(tid), n
        ego = best
    predictor = _make_predictor(args)
    series, states = [], []
    for f in range(int(args.start), int(args.start) + int(args.frames), int(args.stride)):
        try:
            win = LA.build_window(args.dataset, int(args.recording), f, ego,
                                  history_frames=int(args.history),
                                  future_frames=fut,
                                  data_dir=data_dir, config=cfg,
                                  require_future=False)
        except Exception as exc:  # noqa: BLE001
            print("skip frame", f, repr(exc)[:80])
            continue
        ctx = win.online_context()
        pids = _participants(ctx)
        if not pids:
            continue
        batches = {int(p): _predict(dataclasses.replace(ctx, ego_id=int(p)), int(p),
                                    predictor)
                   for p in pids}
        ego_batch = _predict(ctx, ego, predictor)
        try:
            res = ACS.solve(ctx, batches, PARAMS, horizon_s=HORIZON, dt=DT,
                            epsilon=EPS, samples_per_mode=int(args.samples),
                            min_samples=1, unknown_aggregation="max")
        except Exception as exc:  # noqa: BLE001
            print("solve fail", f, repr(exc)[:80])
            continue
        ego_st = (ctx.tracks.get(ego) or {}).get(f)
        others = [(ctx.tracks.get(p) or {}).get(f) for p in pids]
        others = [s for s in others if s is not None]
        ttc, thw, rss = _ttc_thw_rss(ego_st, others)
        r_ttc, r_thw, r_rss = _risk_from_baselines(ttc, thw, rss)
        series.append({"frame": int(f), "phase": res.phase,
                       "p_hit0": round(float(res.p_hit0), 6),
                       "a_c": round(float(res.a_c), 6),
                       "a_e": round(float(res.a_e), 6),
                       "epsilon": round(float(res.epsilon), 6),
                       "epsilon_effective": (res.diagnostics or {}).get("epsilon_effective"),
                       "unknown_mass": round(float(res.best_ue.unknown_mass)
                                             if res.best_ue is not None else 0.0, 6),
                       "ttc": (None if not math.isfinite(ttc) else round(ttc, 3)),
                       "thw": (None if not math.isfinite(thw) else round(thw, 3)),
                       "rss_margin": (None if not math.isfinite(rss) else round(rss, 3)),
                       "risk_ttc": round(r_ttc, 4), "risk_thw": round(r_thw, 4),
                       "risk_rss": round(r_rss, 4),
                       "n_participants": len(pids)})
        states.append({"frame": int(f),
                       "ego": {"id": ego, "pos": list(ego_st.position),
                               "yaw": float(ego_st.yaw), "speed": round(_speed(ego_st), 3),
                               "dims": list(ego_st.dimensions)},
                       "others": [{"id": int(p),
                                   "pos": list(st.position), "yaw": float(st.yaw),
                                   "speed": round(_speed(st), 3),
                                   "dims": list(st.dimensions), "cls": str(st.cls)}
                                  for p, st in zip(pids, [ctx.tracks[p][f] for p in pids])]})
    if not series:
        print("没有有效帧")
        return 1
    key = sorted(series, key=lambda r: -r["p_hit0"])[:3]
    key_frames = [int(r["frame"]) for r in key]
    fields = {}
    for kf in key_frames:
        # 04 的「概率可规避集 / 危险包络」：逐格求解 A_c/A_e，不用占据场近似
        win = LA.build_window(args.dataset, int(args.recording), kf, ego,
                              history_frames=int(args.history),
                              future_frames=fut,
                              data_dir=data_dir, config=cfg, require_future=False)
        ctx = win.online_context()
        pids = _participants(ctx)
        batches = {int(p): _predict(dataclasses.replace(ctx, ego_id=int(p)), int(p),
                                    predictor) for p in pids}
        sp = SP.evaluate_spatial(ctx, batches, PARAMS,
                                 half_m=args.field_half_m, res_m=args.field_res_m,
                                 epsilon=EPS, horizon_s=HORIZON, dt=DT,
                                 samples_per_mode=2, max_cells=args.field_max_cells)
        fields[str(kf)] = sp
    raw_tracks = {}
    for tid, tr in rec["tracks"].items():
        pts = []
        for f in range(int(args.start), int(args.start) + int(args.frames), int(args.stride)):
            st = tr.get(f)
            if st is not None:
                pts.append([int(f), round(float(st["x"]), 3), round(float(st["z"]), 3)])
        if len(pts) >= 2:
            raw_tracks[int(tid)] = pts
    out = {"dataset": args.dataset, "recording": int(args.recording), "ego": ego,
           "series": series, "states": states, "key_frames": key_frames,
           "fields": fields, "raw_tracks": raw_tracks,
           "params": {"horizon_s": HORIZON, "dt": DT, "epsilon": EPS}}
    os.makedirs(args.out, exist_ok=True)
    def _json_default(o):
        if hasattr(o, "tolist"):
            return o.tolist()
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        return str(o)

    with open(os.path.join(args.out, "%s_series.json" % args.dataset),
              "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, default=_json_default)
    _plot(out, os.path.join(args.out, "%s.png" % args.dataset), args)
    return out


def _draw_field(ax, sp, state, title):
    """04 的场：热力=风险势能 P_e(x)，白色虚线=危险包络边界 Ω_q，框=参与者。"""
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import Affine2D
    g = sp["grid"]
    x0, z0, res, nx, nz = g["x0"], g["z0"], g["res"], g["nx"], g["nz"]
    R = np.asarray(sp.get("risk_field"), dtype=float)
    vmax = max(0.2, float(np.nanmax(R)) if R.size else 0.2)
    im = ax.imshow(R, origin="lower", cmap="turbo",
                   extent=[x0, x0 + nx * res, z0, z0 + nz * res],
                   vmin=0.0, vmax=vmax, aspect="equal")
    mask = np.asarray((sp.get("danger_envelope") or {}).get("mask"), dtype=bool)
    if mask.shape == R.shape and mask.any() and (~mask).any():
        ax.contour(np.linspace(x0 + 0.5 * res, x0 + (nx - 0.5) * res, nx),
                   np.linspace(z0 + 0.5 * res, z0 + (nz - 0.5) * res, nz),
                   mask.astype(float), levels=[0.5], colors=["#f8fafc"],
                   linewidths=1.0, linestyles="--")
    for o in state["others"]:
        w, h, l = o["dims"]
        rect = Rectangle((-l / 2, -w / 2), l, w, fill=False, ec="#e2e8f0", lw=0.9)
        rect.set_transform(Affine2D().rotate_deg(math.degrees(o["yaw"]))
                           .translate(o["pos"][0], o["pos"][1]) + ax.transData)
        ax.add_patch(rect)
        ax.text(o["pos"][0], o["pos"][1], "ID%d %.1fm/s" % (o["id"], o["speed"]),
                color="#e2e8f0", fontsize=6, ha="center", va="bottom")
    e = state["ego"]
    w, h, l = e["dims"]
    rect = Rectangle((-l / 2, -w / 2), l, w, fill=False, ec="#f87171", lw=1.6)
    rect.set_transform(Affine2D().rotate_deg(math.degrees(e["yaw"]))
                       .translate(e["pos"][0], e["pos"][1]) + ax.transData)
    ax.add_patch(rect)
    ax.text(e["pos"][0], e["pos"][1], "EGO", color="#fecaca", fontsize=7,
            ha="center", va="bottom")
    ax.set_xlim(x0, x0 + nx * res)
    ax.set_ylim(z0, z0 + nz * res)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("X (m)", fontsize=7)
    ax.set_ylabel("Y (m)", fontsize=7)
    ax.tick_params(labelsize=6)
    return im


def _plot(out, path, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = out["series"]
    frames = [r["frame"] for r in series]
    fig = plt.figure(figsize=(13.5, 9.5))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.15, 0.85, 0.85], hspace=0.42, wspace=0.25)
    # 上排：三个关键帧的概率场
    for i, kf in enumerate(out["key_frames"][:3]):
        ax = fig.add_subplot(gs[0, i])
        sp = out["fields"][str(kf)]
        st = next(s for s in out["states"] if s["frame"] == kf)
        rec = next(r for r in series if r["frame"] == kf)
        im = _draw_field(ax, sp, st,
                         "%s f%d  p_hit0=%.2f  %s" % (out["dataset"], kf,
                                                      rec["p_hit0"], rec["phase"]))
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=6)
    # 中排：风险时序 + 基线
    ax = fig.add_subplot(gs[1, :])
    colors = {"safe": "#22c55e", "warning": "#eab308", "danger": "#f97316",
              "occurrence": "#ef4444", "impact": "#7f1d1d"}
    # 相态背景带（同一帧相位连续段）
    seg_start = series[0]["frame"]
    prev_phase = series[0]["phase"]
    for r in series[1:] + [None]:
        ph_now = r["phase"] if r is not None else None
        if ph_now != prev_phase:
            end = r["frame"] if r is not None else series[-1]["frame"] + 1
            ax.axvspan(seg_start - 0.5, end - 0.5,
                       color=colors.get(prev_phase, "#94a3b8"), alpha=0.10, lw=0)
            seg_start = r["frame"] if r is not None else end
            prev_phase = ph_now
    ax.fill_between(frames, [r["p_hit0"] for r in series],
                    color="#334155", alpha=0.30)
    ax.plot(frames, [r["p_hit0"] for r in series], "-o", ms=2, lw=1.4,
            color="#0f172a", label="p_hit0 (action-conditioned)")
    ax.plot(frames, [r["risk_ttc"] for r in series], "--", lw=1, color="#38bdf8",
            label="TTC risk")
    ax.plot(frames, [r["risk_thw"] for r in series], "--", lw=1, color="#a78bfa",
            label="THW risk")
    ax.plot(frames, [r["risk_rss"] for r in series], "--", lw=1, color="#f472b6",
            label="RSS margin risk")
    ax.plot(frames, [r["epsilon_effective"] or r["epsilon"] for r in series], ":",
            lw=1.2, color="#facc15", label="epsilon_eff")
    ax.set_ylim(0, 1)
    ax.set_xlabel("frame", fontsize=8)
    ax.set_ylabel("quantized risk", fontsize=8)
    ax.set_title("risk vs time (bars=action-conditioned p_hit0, phase-colored)",
                 fontsize=9)
    ax.legend(fontsize=7, ncol=4, loc="upper right")
    ax.tick_params(labelsize=7)
    # 下排：轨迹（直接画原始 tracks，不做参与者/半径过滤，所以是连续的）
    ax = fig.add_subplot(gs[2, :])
    cmap = plt.get_cmap("tab10")
    e0 = out["states"][0]["ego"]
    v0 = None
    for s2 in out["states"]:
        if s2["frame"] > out["states"][0]["frame"]:
            v0 = (s2["ego"]["pos"][0] - e0["pos"][0],
                  s2["ego"]["pos"][1] - e0["pos"][1])
            break
    yaw0 = (math.atan2(v0[0], v0[1]) if v0 and math.hypot(*v0) > 1e-9
            else float(e0["yaw"]))
    cy, sy = math.cos(yaw0), math.sin(yaw0)

    def loc(p):
        dx, dz = p[0] - e0["pos"][0], p[1] - e0["pos"][1]
        return (dx * cy - dz * sy, dx * sy + dz * cy)

    tracks = out.get("raw_tracks") or {}
    ordered = [int(out["ego"])] + [t for t in sorted(tracks) if int(t) != int(out["ego"])]
    for k, tid in enumerate(ordered[:10]):
        pts = tracks.get(str(tid)) or tracks.get(int(tid)) or []
        if len(pts) < 2:
            continue
        xy = [loc((p[1], p[2])) for p in pts]
        ax.plot([q[0] for q in xy], [q[1] for q in xy],
                "-", lw=2.2 if int(tid) == int(out["ego"]) else 1.1,
                color="#dc2626" if int(tid) == int(out["ego"]) else cmap(k % 10),
                label=("EGO" if int(tid) == int(out["ego"]) else "ID%d" % int(tid)))
    ax.set_aspect("equal")
    ax.set_xlabel("lateral X (m, ego frame)", fontsize=8)
    ax.set_ylabel("longitudinal Y (m, ego frame)", fontsize=8)
    ax.set_title("vehicle trajectories over the sequence", fontsize=9)
    ax.legend(fontsize=6, ncol=6, loc="best")
    ax.tick_params(labelsize=7)
    fig.suptitle("%s  risk field / timeline / trajectories" % out["dataset"],
                 fontsize=11)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--recording", type=int, default=0)
    ap.add_argument("--start", type=int, default=40)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--history", type=int, default=20)
    ap.add_argument("--ego", default="auto")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--calibration", default=None)
    ap.add_argument("--field-half-m", type=float, default=20.0)
    ap.add_argument("--field-res-m", type=float, default=5.0)
    ap.add_argument("--field-max-cells", type=int, default=64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    args.ego = "auto" if not str(args.ego).isdigit() else args.ego
    return 0 if run(args) else 1


if __name__ == "__main__":
    raise SystemExit(main())
