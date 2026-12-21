# -*- coding: utf-8 -*-
"""模态集（Mode Set）：把"对方接下来会怎么动"从单一匀速推演，变成带概率的运动模态集合。

为什么需要它
------------
旧实现的预测是**单条**推演：`_advance` 只在 0.5 s 内沿用实测加速度，之后纯匀速、航向不变。
于是转弯切入、减速礼让、变道躲避在推演里根本不存在——漏报几乎全部集中在
"对方会主动改变运动"的稀有场景（G1）。这里不换公式，只把"一条轨迹"换成
"一组轨迹 + 各自先验"，判据本身仍然是几何与能力比较（§8 反模式 2：判据内核不许换学习模型）。

约定
----
* 每个模态是一个**对方运动生成器** `m = (acc_long, dyaw, dy_lat, t_start, t_end)`，
  在 `t ∈ [0, horizon]` 上推进对方状态；`M = {(keep, 1.0)}` 即退化为旧行为（回归开关）。
* `dy_lat > 0` = 朝**对方自身局部 +x** 横移。本仓库 `maneuver_envelope` 把该轴叫"左向"、
  `phase_zones._ground_right` 把同一根轴叫"右向"——两者是**同一个向量**，这里按
  `maneuver_envelope` 的 `(s, y)` 约定写作"左"，不要被另一处的命名误导。
* `keep` 模态不写死加速度，而是沿用实测加速度（饱和到 ±accel_sat）并保留 0.5 s 的
  沿用窗口——这正是旧 `_advance` 的语义，所以 `use_observed_acc=True` 的 keep 能让
  `M = degenerate` 与改造前**逐值一致**。

先验的来源
----------
默认表里的概率是**占位先验**，只影响"世界可能怎么走"，不影响"这场景危不危险"的判定规则；
正式结果必须换成 I13-A 的标定表（`mode_prior_source="calibrated"`）。
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

MODE_KEEP = "keep"
MODE_BRAKE_COMFORT = "brake_comf"
MODE_BRAKE_HARD = "brake_hard"
MODE_ACCEL = "accel"
MODE_CUT_IN = "cut_in"
MODE_TURN = "turn"


@dataclass(frozen=True)
class Mode:
    """一个对方运动模态。

    `prob` 是先验概率（同一模态集内归一），其余字段是运动生成参数。
    `use_observed_acc=True` 表示"纵向沿用实测加速度"（keep 的语义），
    此时 `acc_long` 被忽略——这是唯一一个不靠常量加速度的模态。
    """

    name: str
    prob: float
    acc_long: float = 0.0       # 纵向加速度 (m/s^2)，可正可负
    dyaw: float = 0.0           # 偏航率 (rad/s)
    dy_lat: float = 0.0         # 目标横向位移 (m)，正=左；0 表示不横移
    lat_tau: float = 1.2        # 横移的 sigmoid 时间常数 (s)
    t_start: float = 0.0
    t_end: float = 1e9
    is_phantom: bool = False    # 遮挡幽灵模态（I3）
    # 追加字段（带默认值，不影响按规格位置参数构造）：
    # keep 需要"沿用实测加速度"，而规格给的 6 个字段里没有位置表达它。
    # 用名字判断会把物理语义绑在字符串上，改名就静默失效，所以显式给一个布尔位。
    use_observed_acc: bool = False
    # I3 幽灵模态：幽灵不是"对方的一条运动假设"，而是一个**独立的假设参与者**，
    # 所以必须自带初始位姿/速度/尺寸/类别。非幽灵模态这几个字段保持 None，
    # 由 `avoid_solver` 用对方（b）的真实状态推进。
    pose: Any = None
    vel: Any = None
    dims: Any = None
    cls: Optional[str] = None

    def is_static_hypothesis(self) -> bool:
        """该模态是否等价于"旧匀速推演"（无侧移、无转向、沿用实测加速度）。"""
        return bool(self.use_observed_acc) and abs(self.dyaw) < 1e-12 and abs(self.dy_lat) < 1e-12


def degenerate_modes() -> List[Mode]:
    """回归开关：单 keep 模态 == 改造前的单一匀速推演。"""
    return [Mode(MODE_KEEP, 1.0, use_observed_acc=True)]


def is_degenerate(modes: Optional[Sequence[Mode]]) -> bool:
    """模态集是否退化为"单 keep 模态"（此路径必须与旧实现逐值一致）。"""
    if modes is None:
        return True
    ms = list(modes)
    return len(ms) == 1 and ms[0].use_observed_acc and ms[0].is_static_hypothesis()


# --------------------------------------------------------------------------- 先验
def default_modes(params: Optional[Dict[str, Any]] = None,
                  ctx: Optional[Dict[str, Any]] = None) -> List[Mode]:
    """按规格表给出一组默认模态先验，并按上下文做先验修正。

    ctx 提供：`closure_speed` / `lane_width_m` / `same_direction` / `at_intersection` /
    `side_of_ego`（"left"|"right"|None）/ `speed`（对方车速）/ `lane_speed_limit_mps`。
    缺项按"无信息"处理，不猜：没有 side_of_ego 就不做左右区分，没有 lane_speed_limit
    就不做低速修正。

    语境信息缺失时**只用中性先验**，而不是补一个假值——先验错了只会让 κ 偏一点，
    判定规则不变，这正是"先验与判据解耦"的好处。
    """
    p = dict(params or {})
    c = dict(ctx or {})
    lane_w = float(c.get("lane_width_m") or p.get("lane_width_m", 3.5))
    a_comf = float(p.get("a_comfort_mps2", 3.0))
    cap_brake = float(p.get("cap_brake_mps2", 8.0))
    yaw_ref = float(p.get("yaw_rate_ref_radps", 0.15))

    side = str(c.get("side_of_ego") or "").lower()
    # 对方在自车右侧 => 要进入自车车道就得向左（+dy_lat）；在左侧则向右。
    lat_sign = 1.0 if side == "right" else (-1.0 if side == "left" else 1.0)
    # 转向模态的偏航方向：无法从 ctx 判断时取 +1（逆时针），不做随机化保证确定性。
    yaw_sign = -1.0 if side == "left" else 1.0

    probs = {
        MODE_KEEP: 0.50,
        MODE_BRAKE_COMFORT: 0.16,
        MODE_BRAKE_HARD: 0.05,
        MODE_ACCEL: 0.09,
        MODE_CUT_IN: 0.13,
        MODE_TURN: 0.07,
    }
    # 先验修正（规格 §I1）——只在拿到对应语境时才生效，缺语境即保持中性。
    same_dir = c.get("same_direction")
    lat_gap = c.get("lateral_gap_m")
    if same_dir and lat_gap is not None and float(lat_gap) < lane_w:
        probs[MODE_CUT_IN] *= 2.0
    if bool(c.get("at_intersection")):
        probs[MODE_TURN] *= 2.0
    spd = c.get("speed")
    limit = c.get("lane_speed_limit_mps")
    if spd is not None and limit is not None and float(spd) < 0.3 * float(limit):
        probs[MODE_ACCEL] *= 0.5

    modes = [
        Mode(MODE_KEEP, probs[MODE_KEEP], use_observed_acc=True),
        Mode(MODE_BRAKE_COMFORT, probs[MODE_BRAKE_COMFORT], acc_long=-a_comf),
        Mode(MODE_BRAKE_HARD, probs[MODE_BRAKE_HARD], acc_long=-cap_brake),
        Mode(MODE_ACCEL, probs[MODE_ACCEL], acc_long=2.0),
        Mode(MODE_CUT_IN, probs[MODE_CUT_IN], acc_long=-1.0,
             dy_lat=lat_sign * lane_w, lat_tau=1.2),
        Mode(MODE_TURN, probs[MODE_TURN], dyaw=yaw_sign * yaw_ref),
    ]
    return normalize(modes)


def _apply_prior_controls(modes: Sequence[Mode], params: Dict[str, Any]) -> List[Mode]:
    """先验的显式覆盖：整体缩放 / 单模态覆盖 / 丢弃 prob<=0。"""
    scale = float(params.get("mode_prior_scale", 1.0))
    override = params.get("mode_probs_override") or {}
    out = []
    for m in modes:
        q = float(m.prob) * scale
        if m.name in override:
            try:
                q = float(override[m.name])
            except (TypeError, ValueError):
                pass
        if q <= 0.0:
            continue
        out.append(replace(m, prob=q))
    return out


def normalize(modes: Sequence[Mode]) -> List[Mode]:
    """概率归一：丢弃 prob<=0，并把残差补到最后一个模态上（保证 Σp 恰好为 1.0）。

    为什么要"恰好"：机会约束的阈值比较是 `p_c >= 1-eps`，浮点累加误差会让
    退化集的 p_c 变成 0.9999999 从而恒判 occurrence——这是死在这里最好的一种 bug。
    """
    ms = [m for m in modes if float(m.prob) > 0.0]
    if not ms:
        return degenerate_modes()
    tot = sum(float(x.prob) for x in ms)
    out: List[Mode] = []
    acc = 0.0
    for i, m in enumerate(ms):
        if i == len(ms) - 1:
            q = 1.0 - acc
        else:
            q = float(m.prob) / tot
            acc += q
        q = max(0.0, min(1.0, q))
        out.append(replace(m, prob=q))
    return out


def sample(modes: Sequence[Mode], rng: Any, n: int) -> List[Mode]:
    """按先验抽样 n 个模态实例（供蒙特卡洛对照，判据本身不走抽样）。

    rng 支持 numpy Generator（`choice(p=...)`）或标准库 `random.Random`。
    显式要求外部传入 rng：确定性由调用方负责（§5.4）。
    """
    ms = normalize(modes)
    p = [float(m.prob) for m in ms]
    idx: List[int] = []
    if hasattr(rng, "choice") and hasattr(rng, "random"):
        # random.Random
        for _ in range(int(n)):
            u, acc, pick = float(rng.random()), 0.0, len(ms) - 1
            for i, q in enumerate(p):
                acc += q
                if u <= acc:
                    pick = i
                    break
            idx.append(pick)
    else:
        idx = [int(i) for i in rng.choice(len(ms), size=int(n), p=p)]
    return [ms[i] for i in idx]


# --------------------------------------------------------------------------- 标定表（I13 的接口位，本期只做回退）
def load_prior_table(path: Optional[str]) -> Optional[Dict[str, Any]]:
    """读 I13-A 产出的 `mode_prior_table.json`；读不到返回 None（由调用方回退）。"""
    if not path:
        return None
    try:
        with open(str(path), "r") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def lookup_prior(table: Dict[str, Any], key: str) -> Optional[Dict[str, float]]:
    """按分箱 key 查先验，逐级 back-off 到父级分箱，最后回退到 `__default__`。

    分箱 key 形如 `following|d<15|thw<1.5|no_int`；父级 = 去掉最后一段。
    """
    k = str(key)
    while k:
        row = table.get(k)
        if isinstance(row, dict) and row:
            return {str(n): float(v) for n, v in row.items()}
        k = k.rsplit("|", 1)[0] if "|" in k else ""
    row = table.get("__default__")
    return {str(n): float(v) for n, v in row.items()} if isinstance(row, dict) and row else None


def modes_for_prior(prior: Dict[str, float], params: Dict[str, Any]) -> List[Mode]:
    """把一组先验概率套到**同一套模态定义**上（只换 p_m，不动运动参数）。

    这是 §13.3(A) 的关键约束：标定只影响"世界可能怎么走"，判据计算路径一个字不变。
    """
    base = default_modes(params, {})
    out = []
    for m in base:
        q = float(prior.get(m.name, 0.0))
        if q > 0.0:
            out.append(replace(m, prob=q))
    return normalize(out) if out else base


def truncate(modes: Sequence[Mode], budget: int) -> Tuple[List[Mode], float]:
    """按先验保留前 `budget` 个模态并**重新归一**，返回 (modes, 被丢弃的概率质量)。

    为什么要重新归一：p_hit0/p_c/κ 是概率的加权和，截断后若不归一，三者会整体偏小，
    "safe" 会被系统性高估。归一化保证"在保留下来的假设里"概率仍和为 1。
    被丢弃的质量要回报给调用方（写进 decision），否则看数的人不知道这个数是截断过的。
    """
    ms = list(modes)
    b = int(budget)
    if b <= 0 or b >= len(ms):
        return normalize(ms), 0.0
    keep = sorted(ms, key=lambda m: -float(m.prob))[:b]
    dropped = max(0.0, 1.0 - sum(float(m.prob) for m in keep))
    return normalize(keep), float(dropped)


def build_modes(params: Optional[Dict[str, Any]] = None,
                ctx: Optional[Dict[str, Any]] = None) -> Tuple[List[Mode], Dict[str, Any]]:
    """按 `mode_set` / `mode_prior_source` 组装模态集，返回 (modes, 诊断信息)。

    任何一步失败都**降级到默认表**并记录降级原因（§5.6 异常安全），
    绝不把异常抛给调用方打断整条时间线。
    """
    p = dict(params or {})
    diag: Dict[str, Any] = {"mode_set": str(p.get("mode_set", "default")), "degraded": None}
    # **机动集消融**：`mode_drop=["cut_in","turn"]` 把指定机动从集合里去掉，
    # 其余保持不变、概率重新归一。用于 A6 消融（验证多模态假设本身的价值）。
    if str(p.get("mode_set", "default")).lower() == "degenerate":
        diag["source"] = "degenerate"
        return degenerate_modes(), diag
    budget = int(p.get("mode_budget", 6) or 6)
    src = str(p.get("mode_prior_source", "table")).lower()
    if src in ("calibrated", "learned"):
        table = load_prior_table(p.get("mode_prior_path"))
        if table is None:
            diag["degraded"] = "prior_table_missing"
            diag["source"] = "table"
            return _apply_prior_controls(default_modes(p, ctx), p), diag
        row = lookup_prior(table, str((ctx or {}).get("bin_key") or ""))
        if row is None:
            diag["degraded"] = "prior_bin_missing"
            diag["source"] = "table"
            return _apply_prior_controls(default_modes(p, ctx), p), diag
        diag["source"] = src
        out, dropped = truncate(_apply_prior_controls(modes_for_prior(row, p), p), budget)
        diag["dropped_mass"] = dropped
        return out, diag
    diag["source"] = "table"
    out, dropped = truncate(_apply_prior_controls(default_modes(p, ctx), p), budget)
    out = _drop_modes(out, p, diag)
    diag["dropped_mass"] = dropped
    return out, diag


def _drop_modes(modes: List[Mode], p: Dict[str, Any],
                diag: Dict[str, Any]) -> List[Mode]:
    """按 `mode_drop` 去掉指定机动并重新归一化概率（消融用）。"""
    drop = p.get("mode_drop")
    if not drop:
        return modes
    drop = {str(x).strip().lower() for x in (drop if isinstance(drop, (list, tuple, set)) else [drop])}
    kept = [m for m in modes if str(getattr(m, "name", "")).lower() not in drop]
    if not kept:                     # 全被删掉 → 保持原集合，避免空模态
        diag["dropped_all"] = True
        return modes
    diag["dropped_modes"] = sorted(drop)
    import dataclasses
    total = sum(float(m.prob) for m in kept)
    if total > 1e-9:
        kept = [dataclasses.replace(m, prob=float(m.prob) / total) for m in kept]
    else:
        kept = [dataclasses.replace(m, prob=1.0 / len(kept)) for m in kept]
    return kept
