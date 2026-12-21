#!/usr/bin/env python
"""论文配图用的"案例"公共模块。

解决的问题：此前出图固定取 `recording 0 / 自动选最长 ego / start=40`，在 highD、
exiD 这种高速自由流上必然选到"一条直线、无交互、碰撞概率恒 0"的片段，图既不好看
也不能说明方法。这里把"选案例"做成显式的两段式检索：

  A 段（几何预筛，纯 numpy，不跑求解器）：枚举所有可当 ego 的车 × 滑动时间窗，
      按「机动幅度 + 最近间距 + TTC 波动 + 邻车数量」打分，保留 top-K。
  B 段（求解器复评，贵）：对 top-K 真跑逐帧风险，按「峰值高 + 波动大 + 峰形明显」
      再排一次，最终每个数据集给出若干个互不重叠、行为各异的案例。

这样每一列图都对应"某个 ego 做了某个行为、因此产生了某种风险"，与 RiskNet
Fig.7–9 的叙事一致。
"""
from __future__ import annotations

import dataclasses
import math
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import avf_config as C  # noqa: E402
from experiments import dataset_registry as REG, levelx_adapter as LA  # noqa: E402
from experiments.prediction import conformal as CF  # noqa: E402
from experiments.prediction.baselines import predict_baseline  # noqa: E402
from experiments.outputs import risk_field as RF  # noqa: E402
from experiments.solver import action_conditioned_solver as ACS  # noqa: E402

# ---------------------------------------------------------------- 常量

PARAMS = {"mu": 0.8, "t_react": 0.7, "jerk_mps3": 20.0, "cap_brake_mps2": 7.75,
          "cap_lat_mps2": 7.75, "lateral_clearance_margin_m": 0.2}
HORIZON, DT, EPS = 3.0, 0.2, 0.05
NEAR_RADIUS = 60.0          # 参与风险计算的邻车半径
MAX_PARTICIPANTS = 5        # 单帧最多纳入的邻车数（与求解器成本线性相关）

VEHICLE_CLASSES = ("car", "truck", "van", "bus", "trailer", "motorcycle", "truck_bus")


def is_vehicle(cls: str) -> bool:
    c = str(cls or "").strip().lower()
    if not c:
        return True
    if c in ("pedestrian", "bicycle", "bike", "cyclist"):
        return False
    return True


# ---------------------------------------------------------------- A 段：几何预筛

@dataclasses.dataclass
class Candidate:
    dataset: str
    recording: int
    ego: int
    start: int
    frames: int
    behavior: str
    n_neigh: int
    n_lane_change_neigh: int
    maneuver_m: float
    heading_change_deg: float
    gap_min_m: float
    ttc_min_s: float
    ttc_inv_std: float
    geo_score: float
    # B 段回填
    risk_peak: float = 0.0
    risk_std: float = 0.0
    risk_prominence: float = 0.0
    peak_frame: int = -1
    phases: Tuple[str, ...] = ()
    score: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["phases"] = list(self.phases)
        return d


def _frame_index(rec: Dict[str, Any]) -> Dict[int, np.ndarray]:
    """frame -> ndarray[N, 7] = (tid, x, z, vx, vz, length, width)，供 O(1) 取邻车。"""
    buf: Dict[int, List[Tuple[float, ...]]] = {}
    for tid, tr in rec["tracks"].items():
        for f, raw in tr.items():
            buf.setdefault(int(f), []).append(
                (float(tid), raw["x"], raw["z"], raw["vx"], raw["vz"],
                 raw["length"], raw["width"]))
    return {f: np.asarray(v, dtype=float) for f, v in buf.items()}


def _episodes(track: Dict[int, Any], min_len: int) -> List[Tuple[int, int]]:
    """把一条轨迹切成连续帧段 [(start, end_exclusive), ...]。"""
    fs = sorted(int(f) for f in track)
    if not fs:
        return []
    out, s, prev = [], fs[0], fs[0]
    for f in fs[1:]:
        if f != prev + 1:
            if prev - s + 1 >= min_len:
                out.append((s, prev + 1))
            s = f
        prev = f
    if prev - s + 1 >= min_len:
        out.append((s, prev + 1))
    return out


def _lat_range(xy: np.ndarray, vel: np.ndarray) -> float:
    """相对**初始航向**的横向行程（m）。

    不要用"相对首尾连线的最大偏离"来找变道：一次走完的变道首尾连线本身就是斜的，
    偏离量反而接近 0。用初始航向的法向投影的极差，直行≈0.3，整次变道≈3.5。
    """
    if len(xy) < 3:
        return 0.0
    sp = np.hypot(vel[:, 0], vel[:, 1])
    k = int(np.argmax(sp > 1.0)) if (sp > 1.0).any() else 0
    v0 = vel[k]
    n = float(np.hypot(*v0))
    if n < 1e-6:
        return 0.0
    nrm = np.array([-v0[1], v0[0]]) / n
    lat = (xy - xy[0]) @ nrm
    return float(lat.max() - lat.min())


def _heading_change(vel: np.ndarray) -> float:
    """总航向变化（度），用速度方向累加，忽略低速噪声。"""
    sp = np.hypot(vel[:, 0], vel[:, 1])
    ok = sp > 1.0
    if ok.sum() < 3:
        return 0.0
    ang = np.unwrap(np.arctan2(vel[ok, 1], vel[ok, 0]))
    return float(abs(math.degrees(ang[-1] - ang[0])))


def _behavior(dataset: str, xy: np.ndarray, vel: np.ndarray,
              maneuver: float, dhead: float) -> str:
    """给案例一个人读得懂的行为标签（图标题用）。"""
    if dataset in ("highD", "exiD"):
        if maneuver >= 2.0:
            # 用横向位移符号区分左右（highD 的 z 轴向下为正）
            lat = float(xy[-1, 1] - xy[0, 1])
            side = "right" if (lat > 0) == (dataset == "highD") else "left"
            return "Lane change to the %s" % side
        if dhead >= 15.0:
            return "Merging / diverging"
        sp = float(np.hypot(vel[:, 0], vel[:, 1]).mean())
        if sp > 0 and float(np.hypot(vel[-1, 0], vel[-1, 1])) < 0.8 * sp:
            return "Deceleration in car-following"
        return "Car-following (go straight)"
    if dataset == "inD":
        if dhead >= 110.0:
            return "U-turn at intersection"
        if dhead >= 35.0:
            cr = float(vel[0][0] * vel[-1][1] - vel[0][1] * vel[-1][0])
            return "Turning left" if cr > 0 else "Turning right"
        return "Crossing the intersection"
    # rounD —— 细分到"进 / 绕 / 出 / 接近"，否则三列全是同一个标签，
    # 图上看不出"每列讲一个不同的故事"。
    sp = np.hypot(vel[:, 0], vel[:, 1])
    accel = float(sp[-1] - sp[0])
    if dhead >= 170.0:
        return "Circulating through the roundabout"
    if dhead >= 95.0:
        return ("Exiting the circular lane" if accel > 0.8
                else "Circulating in the roundabout")
    if dhead >= 35.0:
        return ("Entering the circular lane" if accel < -0.5
                else "Merging into the circular lane")
    return "Approaching the roundabout"


def _pair_metrics(ego_row: np.ndarray, nb: np.ndarray) -> Tuple[float, float]:
    """给一帧算 (最小净间距, 最小 TTC)，都在 **ego 车体坐标系**下做。

    早先版本用"中心距 − 两车半长"，并排同速的邻车会被算成间距 0、TTC 0，于是整个
    高速数据集的候选都被这种假冲突刷屏。正确做法是分离纵向/横向：
      纵向余量 lg = |Δlong| − (l_e+l_o)/2，横向余量 wg = |Δlat| − (w_e+w_o)/2；
    两者都 ≤0 才是真重叠，否则净间距 = hypot(max(lg,0), max(wg,0))。
    TTC 只在**横向有重叠或接近重叠**（wg < 1 m）时才有意义，否则是并排通过。
    """
    if nb.size == 0:
        return 1e9, 1e9
    v = ego_row[3:5]
    sp = float(np.hypot(*v))
    fwd = (v / sp) if sp > 0.5 else np.array([1.0, 0.0])
    lft = np.array([-fwd[1], fwd[0]])
    d = nb[:, 1:3] - ego_row[1:3]
    dl = d @ fwd                       # 纵向（前为正）
    dw = d @ lft                       # 横向
    lg = np.abs(dl) - 0.5 * (nb[:, 5] + ego_row[5])
    wg = np.abs(dw) - 0.5 * (nb[:, 6] + ego_row[6])
    gap = np.hypot(np.maximum(lg, 0.0), np.maximum(wg, 0.0))
    dv = nb[:, 3:5] - ego_row[3:5]
    closing = -(dv @ fwd)              # 纵向接近率
    lateral_conflict = wg < 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        ttc = np.where(lateral_conflict & (closing > 0.2) & (dl > 0),
                       np.maximum(lg, 0.0) / np.maximum(closing, 1e-6), 1e9)
    return float(gap.min()), float(np.nanmin(ttc))


def prefilter(dataset: str, recording: int, data_dir: str,
              window_frames: int = 250, window_stride: int = 60,
              min_neigh: int = 2, max_neigh: int = 12,
              top_k: int = 12, max_egos: Optional[int] = None,
              verbose: bool = False) -> List[Candidate]:
    """A 段：纯几何打分，返回该 recording 的 top-K 候选窗口。"""
    rec = LA.read_recording(dataset, data_dir, recording)
    fidx = _frame_index(rec)
    need = window_frames + int(round(HORIZON * float(rec.get("fps") or 25.0))) + 5
    cands: List[Candidate] = []
    tids = list(rec["tracks"])
    if max_egos:
        tids = tids[:max_egos]
    for tid in tids:
        tr = rec["tracks"][int(tid)]
        cls = next(iter(tr.values())).get("cls", "car")
        if not is_vehicle(cls):
            continue
        for s, e in _episodes(tr, need):
            for w0 in range(s, e - need + 1, window_stride):
                fs = list(range(w0, w0 + window_frames))
                sub = fs[::5]
                xy = np.array([[tr[f]["x"], tr[f]["z"]] for f in sub])
                vel = np.array([[tr[f]["vx"], tr[f]["vz"]] for f in sub])
                sp = float(np.hypot(vel[:, 0], vel[:, 1]).mean())
                if sp < 1.0:          # 基本静止的车不作为 ego
                    continue
                man = _lat_range(xy, vel)
                dh = _heading_change(vel)
                gaps, ttcs, seen = [], [], set()
                for f, row_xy in zip(sub, xy):
                    arr = fidx.get(f)
                    if arr is None:
                        continue
                    ego_row = arr[arr[:, 0] == float(tid)]
                    if ego_row.size == 0:
                        continue
                    ego_row = ego_row[0]
                    d = np.hypot(arr[:, 1] - row_xy[0], arr[:, 2] - row_xy[1])
                    sel = (d <= NEAR_RADIUS) & (arr[:, 0] != float(tid))
                    nb = arr[sel]
                    seen.update(int(t) for t in nb[:, 0])
                    g, t = _pair_metrics(ego_row, nb)
                    gaps.append(g)
                    ttcs.append(t)
                if not gaps:
                    continue
                n_neigh = len(seen)
                if not (min_neigh <= n_neigh <= max_neigh):
                    continue
                # 邻车自身的变道/转向数量 —— RiskNet Fig.7 的真正戏剧性来源是
                # "周围多车变道"，ego 直行也能有风险。不统计这一项会把这类
                # 最有说明力的案例全部漏掉。
                n_lc = 0
                for t in seen:
                    ntr = rec["tracks"].get(int(t)) or {}
                    nfs = [f for f in sub if f in ntr]
                    if len(nfs) < 4:
                        continue
                    nxy = np.array([[ntr[f]["x"], ntr[f]["z"]] for f in nfs])
                    nvl = np.array([[ntr[f]["vx"], ntr[f]["vz"]] for f in nfs])
                    if _lat_range(nxy, nvl) >= 2.2 or _heading_change(nvl) >= 30.0:
                        n_lc += 1
                gap_min = float(np.min(gaps))
                ttc_arr = np.asarray(ttcs)
                ttc_min = float(ttc_arr.min())
                inv = 1.0 / np.clip(ttc_arr, 0.5, 1e9)
                ttc_inv_std = float(inv.std())
                # 打分：ego 机动 + 邻车切入 + 近距交互 + TTC 波动 + 邻车数适中
                sc = (2.0 * float(np.clip(man / 3.0, 0, 2.0))
                      + 1.2 * float(np.clip(dh / 45.0, 0, 2.0))
                      + 1.6 * float(np.clip(n_lc / 2.0, 0, 2.0))
                      + 1.5 * float(np.clip(10.0 / (gap_min + 4.0), 0, 2.0))
                      + 1.5 * float(np.clip(ttc_inv_std * 8.0, 0, 2.0))
                      + 1.0 * float(np.clip(6.0 / max(ttc_min, 1.0), 0, 2.0))
                      + 0.6 * (1.0 if 3 <= n_neigh <= 8 else 0.0))
                cands.append(Candidate(
                    dataset=dataset, recording=recording, ego=int(tid), start=w0,
                    frames=window_frames,
                    behavior=_behavior(dataset, xy, vel, man, dh),
                    n_neigh=n_neigh, n_lane_change_neigh=n_lc,
                    maneuver_m=round(man, 2),
                    heading_change_deg=round(dh, 1), gap_min_m=round(gap_min, 2),
                    ttc_min_s=round(min(ttc_min, 999.0), 2),
                    ttc_inv_std=round(ttc_inv_std, 4), geo_score=round(sc, 3)))
                break   # 每条轨迹只取第一个合格窗口，保证 ego 多样性
    cands.sort(key=lambda c: -c.geo_score)
    if verbose:
        for c in cands[:top_k]:
            print("   [geo] ego=%-5d start=%-6d %-34s lat=%.1f dh=%-4.0f gap=%-5.1f "
                  "ttc=%-5.1f n=%d lc=%d score=%.2f"
                  % (c.ego, c.start, c.behavior, c.maneuver_m, c.heading_change_deg,
                     c.gap_min_m, min(c.ttc_min_s, 99.0), c.n_neigh,
                     c.n_lane_change_neigh, c.geo_score))
    return cands[:top_k]


# ---------------------------------------------------------------- 预测器

def make_predictor(checkpoint: Optional[str], history: int = 12):
    if checkpoint:
        from experiments.prediction.predictor_qtp import PredictorQTP
        p = PredictorQTP(checkpoint, horizon_s=HORIZON, dt=DT, max_hist=history)
        return lambda ctx: p.predict(ctx)
    return lambda ctx: predict_baseline(ctx, model_type="cv_baseline",
                                        horizon_s=HORIZON, dt=DT)


def _speed(st) -> float:
    return math.hypot(float(st.velocity[0]), float(st.velocity[1]))


# ---------------------------------------------------------------- 求解器调用

def solve_at(ctx, batches: Dict[int, Any]):
    """**唯一**的求解器调用点。

    风险时序与关键帧的动作集导出必须共用同一套超参，否则图上画出来的候选动作
    路径与曲线上的 p_hit 不是同一个口径（求解器换个 horizon/dt，rollout 出来的
    路径长度与采样都会变）。把参数集中到这里，调用方无法再各写一份。
    """
    return ACS.solve(ctx, batches, PARAMS, horizon_s=HORIZON, dt=DT, epsilon=EPS,
                     samples_per_mode=4, min_samples=1, unknown_aggregation="max")


def action_projection(ctx, res, ego_state) -> List[Dict[str, Any]]:
    """把求解器的候选动作投影回工作空间：每个动作一条 ego 预演路径 + 可证性。

    这是"可规避集"从控制空间到平面图的桥：求解器判定的是「固定动作 u 下跨全部
    轨迹假设的 P_hit(u) ≤ ε 是否成立」，这里把每个 u 的 rollout 轨迹取出来，画在
    场景图上就是两个嵌套可规避集的**工作空间投影**。

    rollout 的调用必须和 `ACS.solve` 内部 `_eval_action` 完全一致（同样的 pose0、
    ego_vel、PARAMS、horizon、dt、dims），否则画出来的路径不是求解器评估的那条。
    """
    from experiments.solver.primitives import rollout
    from experiments.solver.action_conditioned_solver import _pose_of

    # 与 _eval_action 对齐：速度取 (vx, 0, vz)，位姿优先用 state.pose
    ego_vel = (ego_state.velocity[0], 0.0, ego_state.velocity[1])
    pose0 = (ego_state.pose if hasattr(ego_state, "pose") else _pose_of(ego_state))
    dims = ego_state.dimensions

    out: List[Dict[str, Any]] = []
    for r in res.action_risks:
        a = r.action
        rr = rollout(pose0, ego_vel, a, HORIZON, DT, PARAMS, dims=dims)
        xy = [[round(float(p[0, 3]), 3), round(float(p[2, 3]), 3)]
              for p in rr["poses"]]
        out.append({
            "action_id": a.action_id, "kind": a.kind, "set": a.set_name,
            "a_long": round(float(a.a_long), 4),
            "y_lat": round(float(a.y_lat), 4),
            "duration": round(float(a.duration), 3),
            "p_hit": round(float(r.p_hit), 6),
            "known_hit": round(float(r.known_hit), 6),
            "unknown_risk": round(float(r.unknown_risk), 6),
            "cost": round(float(r.cost), 6),
            "feasible_uc": bool(r.feasible_uc),
            "feasible_ue": bool(r.feasible_ue),
            "xy": xy})
    return out


def _baselines(ego, others):
    """前方同向目标的 TTC / THW / RSS 余量（只作对照，不是标定概率）。"""
    from experiments.solver.primitives import obb_gap
    ve = _speed(ego)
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
        if best[0] is None or (ttc is not None and ttc < best[0]):
            best = (ttc, thw, rss)
    return best


def risk_series(dataset: str, recording: int, ego: int, start: int, frames: int,
                data_dir: str, cfg: Dict[str, Any], predict, cal=None,
                history: int = 12, stride: int = 2,
                verbose: bool = False) -> List[Dict[str, Any]]:
    """逐帧跑求解器，返回风险时序。stride>1 时按步长抽帧（纯为提速）。"""
    rec_fps = float(LA.read_recording(dataset, data_dir, recording).get("fps") or 25.0)
    fut = int(round(HORIZON * rec_fps))
    out: List[Dict[str, Any]] = []
    for f in range(start, start + frames, stride):
        try:
            win = LA.build_window(dataset, recording, f, ego, history_frames=history,
                                  future_frames=fut, data_dir=data_dir, config=cfg,
                                  require_future=False)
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
            d = math.hypot(st.position[0] - est.position[0],
                           st.position[1] - est.position[1])
            if d <= NEAR_RADIUS:
                near.append((d, int(t)))
        pids = [t for _, t in sorted(near)[:MAX_PARTICIPANTS]]
        if not pids:
            continue
        batches = {}
        for p in pids:
            b = predict(dataclasses.replace(ctx, ego_id=int(p)))
            if cal is not None:
                b, _ = CF.apply_to_batch(b, cal, group=dataset)
            batches[int(p)] = b
        try:
            res = solve_at(ctx, batches)
        except Exception as exc:
            if verbose:
                print("   solve fail f=%d %r" % (f, exc))
            continue
        others = [o for o in ((ctx.tracks.get(p) or {}).get(f) for p in pids)
                  if o is not None]
        ttc, thw, rss = _baselines(est, others)
        out.append({
            "frame": f, "t_s": round((f - start) / rec_fps, 3),
            "p_hit0": round(float(res.p_hit0), 6),
            "a_c": round(float(res.a_c), 6), "a_e": round(float(res.a_e), 6),
            "phase": res.phase,
            "epsilon_eff": float((res.diagnostics or {}).get("epsilon_effective") or EPS),
            "p_unknown": round(float(res.action_risks[0].unknown_mass), 6),
            "participants": pids, "ego_speed": round(_speed(est), 3),
            "ttc": ttc, "thw": thw, "rss": rss})
    return out


def shape_metrics(series: Sequence[Dict[str, Any]], key: str = "p_hit0"
                  ) -> Tuple[float, float, float, int]:
    """风险曲线的"好看程度"：峰值、标准差、峰显著度（峰 − 中位数）、峰所在帧。"""
    if not series:
        return 0.0, 0.0, 0.0, -1
    v = np.asarray([float(s[key]) for s in series])
    i = int(np.argmax(v))
    return (float(v.max()), float(v.std()),
            float(v.max() - np.median(v)), int(series[i]["frame"]))
