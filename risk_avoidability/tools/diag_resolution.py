#!/usr/bin/env python
"""诊断：P_hit 的蒙特卡洛分辨率 vs 机会约束阈值 ε。

假说：h_k(u) 是模态内样本碰撞比例，samples_per_mode=S、K 个模态时，
P_hit 的最小非零增量约为 min_k p_k / S。当 ε 被 KG 收紧到低于这个增量时，
"P_hit ≤ ε" 在统计上不可判定，相态必然落到 danger/occurrence。
"""
from __future__ import annotations
import argparse, dataclasses, json, math, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import avf_config as C
from experiments import dataset_registry as REG
from experiments import levelx_adapter as LA
from experiments.prediction.baselines import predict_baseline
from experiments.solver import action_conditioned_solver as ACS

PARAMS = {"mu": 0.8, "t_react": 0.7, "jerk_mps3": 20.0,
          "cap_brake_mps2": 7.75, "cap_lat_mps2": 7.75,
          "lateral_clearance_margin_m": 0.2}
HORIZON, DT, RADIUS, MAX_PART = 3.0, 0.2, 60.0, 5


def participants(ctx):
    ego = (ctx.tracks.get(int(ctx.ego_id)) or {}).get(int(ctx.frame))
    if ego is None:
        return []
    c = []
    for tid, tr in ctx.tracks.items():
        if int(tid) == int(ctx.ego_id):
            continue
        st = tr.get(int(ctx.frame))
        if st is None:
            continue
        d = math.hypot(st.position[0] - ego.position[0], st.position[1] - ego.position[1])
        if d <= RADIUS:
            c.append((d, int(tid)))
    return [t for _, t in sorted(c)[:MAX_PART]]


def pick_ego(rec, start, fut):
    best, best_n = None, -1
    for tid, tr in rec["tracks"].items():
        if start not in tr:
            continue
        n = sum(1 for f in range(start, start + fut + 1) if f in tr)
        if n > best_n:
            best, best_n = int(tid), n
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="rounD")
    ap.add_argument("--recording", type=int, default=0)
    ap.add_argument("--frame", type=int, default=40)
    ap.add_argument("--history", type=int, default=12)
    ap.add_argument("--samples", default="2,4,8,16,32,64")
    ap.add_argument("--epsilons", default="0.05,0.031,0.0129,0.01")
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()

    cfg = C.load_config()
    data_dir = REG.resolve_data_dir(a.dataset, cfg)
    rec = LA.read_recording(a.dataset, data_dir, a.recording)
    fps = float(rec.get("fps") or 25.0)
    fut = int(round(HORIZON * fps))
    ego = pick_ego(rec, a.frame, fut)
    win = LA.build_window(a.dataset, a.recording, a.frame, ego,
                          history_frames=a.history, future_frames=fut,
                          data_dir=data_dir, config=cfg, require_future=False)
    ctx = win.online_context()
    pids = participants(ctx)
    batches = {int(p): predict_baseline(dataclasses.replace(ctx, ego_id=int(p)),
                                        model_type="cv_baseline",
                                        horizon_s=HORIZON, dt=DT) for p in pids}
    k_modes = max(len(b.modes) for b in batches.values())
    p_min = min(min(m.prob for m in b.modes) for b in batches.values())
    print(f"dataset={a.dataset} rec={a.recording} frame={a.frame} ego={ego} "
          f"participants={pids} K={k_modes} min p_k={p_min:.4f}")
    print()
    eps_list = [float(x) for x in a.epsilons.split(",")]
    # ---- 解析估计量（无样本、无随机性）
    ra = ACS.solve(ctx, batches, PARAMS, horizon_s=HORIZON, dt=DT, epsilon=0.05,
                   samples_per_mode=4, min_samples=1, seed=0,
                   unknown_aggregation="max", estimator="analytic")
    pa = [ACS.solve(ctx, batches, PARAMS, horizon_s=HORIZON, dt=DT, epsilon=e,
                    samples_per_mode=4, min_samples=1, seed=0,
                    unknown_aggregation="max", estimator="analytic").phase
          for e in eps_list]
    sa = [ACS.solve(ctx, batches, PARAMS, horizon_s=HORIZON, dt=DT, epsilon=0.05,
                    samples_per_mode=4, min_samples=1, seed=sd,
                    unknown_aggregation="max", estimator="analytic").p_hit0
          for sd in range(a.seeds)]
    std_a = (sum((x - sum(sa) / len(sa)) ** 2 for x in sa) / len(sa)) ** 0.5
    print("解析估计量（analytic）：")
    print(f"{'  —':>4} {'连续':>10} {ra.p_hit0:>9.4f} {ra.a_c:>8.4f} {ra.a_e:>8.4f}  "
          + "  ".join(f"{x:>11s}" for x in pa) + f"   {std_a:>8.4f}")
    print()
    print("蒙特卡洛估计量（mc）：")
    print(f"{'S':>4} {'MC分辨率':>10} {'p_hit0':>9} {'A_c':>8} {'A_e':>8}  "
          + "  ".join(f"phase@e={e:g}" for e in eps_list) + "   p_hit0 跨种子 std")
    print("-" * 130)
    for S in [int(x) for x in a.samples.split(",")]:
        res0 = ACS.solve(ctx, batches, PARAMS, horizon_s=HORIZON, dt=DT,
                         epsilon=0.05, samples_per_mode=S, min_samples=1,
                         seed=0, unknown_aggregation="max", estimator="mc")
        phases = []
        for e in eps_list:
            r = ACS.solve(ctx, batches, PARAMS, horizon_s=HORIZON, dt=DT,
                          epsilon=e, samples_per_mode=S, min_samples=1,
                          seed=0, unknown_aggregation="max", estimator="mc")
            phases.append(r.phase)
        ph = []
        for sd in range(a.seeds):
            r = ACS.solve(ctx, batches, PARAMS, horizon_s=HORIZON, dt=DT,
                          epsilon=0.05, samples_per_mode=S, min_samples=1,
                          seed=sd, unknown_aggregation="max", estimator="mc")
            ph.append(r.p_hit0)
        std = (sum((x - sum(ph) / len(ph)) ** 2 for x in ph) / len(ph)) ** 0.5
        print(f"{S:>4} {p_min / S:>10.4f} {res0.p_hit0:>9.4f} {res0.a_c:>8.4f} "
              f"{res0.a_e:>8.4f}  " + "  ".join(f"{p:>11s}" for p in phases)
              + f"   {std:>8.4f}")
    print()
    print("读法：MC分辨率 = min_k p_k / S，是 P_hit 能分辨的最小非零增量。")
    print("      ε 一旦低于该值，P_hit≤ε 便不可判定，相态结构性落 danger/occurrence。")


if __name__ == "__main__":
    sys.exit(main() or 0)
