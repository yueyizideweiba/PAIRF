#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""导出「QTP 预测 → 不确定性 → 安全场」三联图所需的数据。

为什么单独写
------------
`run_paper_cases.py` 存的 `predictions` 只有 (prob, sigma, xy)：**一个标量 σ**。
而 QTP 的分位数头实际给出**逐步协方差** `meta["cov_profile"]["cov"]`（世界系
xx/xz/zz），这才是"带厚度的安全圈"——近端窄、远端宽、且沿运动方向拉长。
论文里从没可视化过这一层，这里把它完整导出。

同时导出共形校准**前后**两份，用来说明覆盖保证是怎么把圈撑大的；以及由这些圈
积分出的自车接触概率场，把"他车不确定性 → 自车安全场"这条链路接上。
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
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG, levelx_adapter as LA  # noqa: E402
from experiments.prediction import conformal as CF  # noqa: E402
from tools import paper_cases as PC  # noqa: E402
from tools.plate_fields import compute_rect  # noqa: E402
from tools.field_u0_vs_avoidable import _pick_actions  # noqa: E402


def _modes(batch):
    """(prob, sigma, xy, cov_profile) —— cov 是逐步 [xx, xz, zz]。"""
    out = []
    for m in batch.modes:
        prof = None
        if getattr(m, "meta", None):
            prof = ((m.meta or {}).get("cov_profile") or {}).get("cov")
        out.append({
            "prob": round(float(m.prob), 5),
            "sigma": round(float(m.sigma_m), 4),
            "xy": [[round(float(x), 3), round(float(z), 3)] for x, z in m.xy],
            "cov": None if prof is None else
                   [[round(float(v), 6) for v in c] for c in prof],
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="rounD")
    ap.add_argument("--case", type=int, default=1,
                    help="<ds>_gt.json 里的下标（默认 rounD 的 531 场景）")
    ap.add_argument("--checkpoint", default=os.path.join(ROOT, "runs/models/qtp.pt"))
    ap.add_argument("--conformal",
                    default=os.path.join(ROOT, "runs/models/conformal_qtp.json"))
    ap.add_argument("--field-half", type=float, default=42.0,
                    help="仅作下界；实际范围按自车+预测走廊自适应")
    ap.add_argument("--field-res", type=float, default=1.3)
    ap.add_argument("--field-pad", type=float, default=10.0,
                    help="走廊外扩，保证概率场在画面内自然衰减到 0 而非被硬切")
    ap.add_argument("--field-cells", type=int, default=6000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    ds = a.dataset
    src = json.load(open(os.path.join(ROOT, "runs/paper/%s_gt.json" % ds),
                         encoding="utf-8"))
    case = src["cases"][a.case]
    cfg = C.load_config()
    dd = REG.resolve_data_dir(ds, cfg)
    rec = LA.read_recording(ds, dd, int(case["recording"]))
    fps = float(rec.get("fps") or 25.0)
    fut = int(round(PC.HORIZON * fps))
    ego, kf = int(case["ego"]), int(case["peak_frame"])

    predict = PC.make_predictor(a.checkpoint, history=12)
    cal = CF.load(a.conformal)
    win = LA.build_window(ds, int(case["recording"]), kf, ego, history_frames=12,
                          future_frames=fut, data_dir=dd, config=cfg,
                          require_future=False)
    ctx = win.online_context()
    row = next(s for s in case["series"] if int(s["frame"]) == kf)

    raw, cald, meta = {}, {}, {}
    for p in row["participants"]:
        b0 = predict(dataclasses.replace(ctx, ego_id=int(p)))
        raw[str(p)] = _modes(b0)
        b1 = predict(dataclasses.replace(ctx, ego_id=int(p)))
        b1, info = CF.apply_to_batch(b1, cal, group=ds)
        cald[str(p)] = _modes(b1)
        st = (ctx.tracks.get(int(p)) or {}).get(kf)
        meta[str(p)] = {"p_unknown": round(float(b0.p_unknown), 5),
                        "conformal_applied": bool(info.get("applied")),
                        "dims": [float(v) for v in st.dimensions],
                        "yaw": float(st.yaw),
                        "pos": [float(st.position[0]), float(st.position[1])],
                        "speed": float(math.hypot(*st.velocity[:2]))}

    # 真实未来轨迹（画出来才知道预测准不准）
    truth = {}
    for p in row["participants"]:
        tr = rec["tracks"].get(int(p)) or {}
        pts = [[round(tr[f]["x"], 2), round(tr[f]["z"], 2)]
               for f in range(kf, kf + fut + 1) if f in tr]
        truth[str(p)] = pts

    # 由这些圈积分出的自车接触概率场（与 03 求解器同一个 mode_contact_probability）
    batches = {}
    for p in row["participants"]:
        b = predict(dataclasses.replace(ctx, ego_id=int(p)))
        b, _ = CF.apply_to_batch(b, cal, group=ds)
        batches[int(p)] = b
    # 场的范围：原先固定以自车为心的 ±42 m 方框。highD/exiD 的 3 s 预测走廊长达
    # 90 m，方框会把概率场在末端**硬切**一刀（图上看起来像被裁掉）。改成包住
    # 「自车 + 所有模态预测走廊 + 真实未来」的最小矩形再外扩 field_pad，
    # 这样场一定衰减到 0 之后才出界。x/z 两向独立给 half，避免为了覆盖纵向
    # 90 m 而在横向白算 90 m。
    # 范围只按**出图会展示的那个参与者**的走廊来定（与 plot 侧 pick_participant
    # 同口径：真实位移最大的那个）。场对**所有**参与者积分不变，但网格没必要铺到
    # 画面外：highD 录像 06 的 452 在对向车道反向行驶，3 s 走廊伸到 x=−120，
    # 按全体参与者定范围会得到 237 m 宽的网格，算力全花在取景框外。
    def _disp(p):
        g = truth.get(str(p)) or []
        return math.hypot(g[-1][0] - g[0][0], g[-1][1] - g[0][1]) if len(g) > 1 else -1.0
    show = max(row["participants"], key=_disp)

    est0 = (ctx.tracks.get(ego) or {}).get(kf)
    px = [float(est0.position[0])]
    pz = [float(est0.position[1])]
    for p in (ego, int(show)):
        st = (ctx.tracks.get(int(p)) or {}).get(kf)
        if st is not None:
            px.append(float(st.position[0])); pz.append(float(st.position[1]))
    for m in cald[str(show)]:
        for x, z in m["xy"]:
            px.append(float(x)); pz.append(float(z))
    for x, z in truth.get(str(show)) or []:
        px.append(float(x)); pz.append(float(z))
    fcx, fcz = (min(px) + max(px)) / 2.0, (min(pz) + max(pz)) / 2.0
    fhx = max(a.field_half / 2.0, (max(px) - min(px)) / 2.0 + a.field_pad)
    fhz = max(a.field_half / 2.0, (max(pz) - min(pz)) / 2.0 + a.field_pad)
    res = float(a.field_res)
    n_cells = (2 * fhx / res + 1) * (2 * fhz / res + 1)
    if n_cells > a.field_cells:          # 保持 x/z 同分辨率，等比例放粗
        res *= math.sqrt(n_cells / float(a.field_cells))

    # **口径（务必读）**：这里算的是动作条件的**可保证场**
    #   A(x) = min_{u ∈ U_e ∪ {u0}} P_hit(x, u)
    # 与三行案例图第②行、以及 03 求解器判定可规避性的量完全同口径。
    # 旧版用的是 `risk_field.compute` 的 R_static(x)——把自车**冻结**在格点上 3 s，
    # 那是 DRIFT/RiskNet 一类静止自车风险场的口径，正是本工作要超越的基线：
    # 实测 highD 459 场上 R_static>0.5 的格点占 8.9%，而 A>0.5 只有 2.5%，
    # 图上看就是"红得多得多"。顺带把 R0（按 u0 保持行驶）也存下来作对照。
    acts = _pick_actions(case["actions"][0]["items"])
    fp = compute_rect(ctx, batches, acts,
                      fcx - fhx, fcx + fhx, fcz - fhz, fcz + fhz, res,
                      dt=PC.DT, horizon_s=PC.HORIZON, workers=a.workers)

    est = (ctx.tracks.get(ego) or {}).get(kf)
    doc = {
        "dataset": ds, "case": a.case, "recording": int(case["recording"]),
        "ego": ego, "frame": kf, "fps": fps, "dt": PC.DT,
        "horizon_s": PC.HORIZON,
        "ego_state": {"pos": [float(est.position[0]), float(est.position[1])],
                      "yaw": float(est.yaw),
                      "dims": [float(v) for v in est.dimensions],
                      "speed": float(math.hypot(*est.velocity[:2]))},
        "participants": [str(p) for p in row["participants"]],
        "pred_raw": raw, "pred_conformal": cald, "pred_meta": meta,
        "truth": truth,
        "epsilon_eff": row["epsilon_eff"], "p_hit0": row["p_hit0"],
        "phase": row["phase"],
        # grid = A(x) 可保证场（出图用）；r0 = 按 u0 保持行驶的对照场
        "field": {"extent": [round(float(v), 3) for v in fp["extent"]],
                  "grid": fp["A"], "r0": fp["R0"],
                  "res_m": float(fp["res_m"]),
                  "kind": "avoidable_A",
                  "action_ids": fp["action_ids"],
                  "ego_ij": fp["ego_ij"]},
        "agents": case["agents"],
    }
    dst = a.out or os.path.join(ROOT, "runs/paper/qtp_plate_%s_%d.json" % (ds, a.case))
    json.dump(doc, open(dst, "w"), ensure_ascii=False)

    # 自检：ego 格点上的 R0 必须复现 u0 的 known_hit（场只对已知参与者的预测模态
    # 积分；未知风险 r_u 是标量、无空间分布，不进场）。对不上即坐标系错位。
    R0g, Ag = np.asarray(fp["R0"]), np.asarray(fp["A"])
    jz, ix = fp["ego_ij"]
    u0 = next((x for x in acts if x["action_id"] == "u0"), None)
    ref = float(u0["known_hit"]) if u0 else float(row["p_hit0"])
    bad = abs(float(R0g[jz, ix]) - ref) >= 0.05
    print("  自检：ego 格点 R0=%.3f vs u0 known_hit=%.3f%s"
          % (float(R0g[jz, ix]), ref, "  !! 坐标系错位" if bad else ""))
    print("  场 %dx%d @%.2f m · 动作 %s" % (Ag.shape[0], Ag.shape[1],
                                            fp["res_m"], fp["action_ids"]))
    print("  R0>0.5 占 %.1f%% → A>0.5 占 %.1f%%（可规避余量）"
          % (100 * (R0g > 0.5).mean(), 100 * (Ag > 0.5).mean()))

    n_cov = sum(1 for v in raw.values() for m in v if m["cov"])
    r0 = raw[str(row["participants"][0])][0]
    c0 = cald[str(row["participants"][0])][0]
    print("写出 %s" % dst)
    print("  参与者 %s，含逐步协方差的模态 %d 个" % (doc["participants"], n_cov))
    print("  共形前后 σ（首个参与者 mode0）：%.3f → %.3f m（×%.2f）"
          % (r0["sigma"], c0["sigma"], c0["sigma"] / max(r0["sigma"], 1e-6)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
