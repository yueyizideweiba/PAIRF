# -*- coding: utf-8 -*-
"""严重度的能量化与方向性（I6）。

为什么旧的 `_severity` 不够
--------------------------
旧实现只把 Δv（相对速度）按 `severity_delta_v_med=7 / high=14` 分档，再对 VRU ×1.6、
对向 ×1.2。同一个 7 m/s 下，"轿车↔轿车"和"轿车↔12 t 卡车"完全同档，
而重型组合才是高发致命形态（§I6 动机）。

规格给的公式是 `E = 0.5·m_eff·Δv²`（`m_eff = m_a·m_b/(m_a+m_b)`）。**这个公式与规格自己
要的效果相反**：`m_eff` 在对方越重时越**小**（12000 kg 卡车对 1500 kg 轿车，
`m_eff = 1333 kg < 750·2`……准确说是 1333 < 3000 的一半关系），于是"撞卡车"反而
比"撞轿车"能量更低。物理上没错（那是**相对运动**的动能），但 occupant 伤害取决于
**自车速度变化量** Δv_ego：正碰时 Δv_ego = m_other/(m_a+m_b)·v_close，
对方越重、自车被撞得越狠。

所以这里给两个量，并在分档时用后者：

    collision_energy(Δv, m_a, m_b) = 0.5·m_eff·Δv²          # 相对系能量（存档/对照用）
    damage_energy(Δv, m_a, m_b)    = 0.5·M_REF·Δv_sev²       # 分档用
        Δv_sev = Δv · 2·m_other/(m_ego+m_other)              # 自车速度变化量的两倍

`M_REF = 750 kg` 是旧阈值隐含的等效质量：乘用车对乘用车时 `Δv_sev ≡ Δv`，
`damage_energy = 0.5·750·Δv²`，于是 `E_med = 0.5·750·7² ≈ 18.4 kJ`、
`E_high = 0.5·750·14² ≈ 73.5 kJ`，**乘用车对乘用车与旧结果逐档一致**。
换重车时 `2·m_other/(m_ego+m_other)` 单调升到 2（撞墙极限），
`high` 的起点从 Δv=14 下降到 Δv≈7.9（12 t 卡车），这才是"重车自动升档"。
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

# 依据车长/体积的双重分档（缺 dims 时用体积兜底）
MASS_KG: Dict[str, float] = {
    "pedestrian": 80.0,
    "two_wheeler": 220.0,
    "car": 1500.0,
    "van": 2200.0,
    "truck": 12000.0,
    "bus": 15000.0,
}

# 旧阈值隐含的等效质量：乘用车对乘用车时用它把 Δv 换成能量，档位才与旧实现一致
REFERENCE_MASS_KG = 750.0

# 方向性权重下界（迎面 1.0、背离 0.6）
ALPHA_MIN_DEFAULT = 0.6


def _whl(dims: Optional[Sequence[float]]) -> Tuple[float, float, float]:
    """归一成 [W, H, L]（与 `phase_zones._canon_dims` 的 auto 规则一致，但不反向依赖它）。

    刻意重复这段小逻辑，而不是 import phase_zones：判据内核已经 import 本模块，
    反过来再 import 会成环，而这个函数只有 6 行，重复的成本低于环的风险。
    """
    try:
        d = (float(dims[0]), float(dims[1]), float(dims[2]))
    except (TypeError, IndexError, ValueError):
        return (2.0, 1.7, 4.5)
    if any(x <= 0.0 for x in d):
        return (2.0, 1.7, 4.5)
    if d[0] >= d[2] * 1.15:
        return (d[1], d[2], d[0])
    return d


def mass_of(dims: Optional[Sequence[float]], cls: Optional[str] = None) -> float:
    """按类别给质量；类别不认识时按尺寸推断（车长为主，两轮车看宽度）。"""
    key = str(cls or "").strip().lower()
    if key in MASS_KG:
        return float(MASS_KG[key])
    w, h, length = _whl(dims)
    vol = w * h * length
    if vol < 2.0:
        return float(MASS_KG["pedestrian"])
    if w < 1.0 and length < 2.6:
        return float(MASS_KG["two_wheeler"])
    if length >= 8.0:
        return float(MASS_KG["bus"] if h >= 3.2 else MASS_KG["truck"])
    if length >= 6.0:
        return float(MASS_KG["van"])
    return float(MASS_KG["car"])


def reduced_mass(m_a: float, m_b: float) -> float:
    """约化质量 m_a·m_b/(m_a+m_b)（相对运动动能对应的等效质量）。"""
    a = max(1e-6, float(m_a))
    b = max(1e-6, float(m_b))
    return a * b / (a + b)


def collision_energy(delta_v: float, m_a: float, m_b: float) -> float:
    """相对坐标系里的碰撞能量 `0.5·m_eff·Δv²`（焦耳）。

    注意这**不是**分档用的能量（见模块说明）：对方越重，它反而越小。
    留作对外报告与和文献对照的量。
    """
    dv = abs(float(delta_v))
    return 0.5 * reduced_mass(m_a, m_b) * dv * dv


def severity_velocity(delta_v: float, m_a: float, m_b: float) -> float:
    """分档用的等效速度 `Δv·2·m_b/(m_a+m_b)`（m_a 为自车/受评主体）。

    乘用车对乘用车 → 恰好等于 Δv（所以旧阈值可以直接沿用）；
    对方无限重 → 趋近 2Δv（撞墙极限）。
    """
    a = max(1e-6, float(m_a))
    b = max(1e-6, float(m_b))
    return abs(float(delta_v)) * (2.0 * b / (a + b))


def damage_energy(delta_v: float, m_a: float, m_b: float) -> float:
    """分档用的伤害能量 `0.5·M_REF·Δv_sev²`（焦耳）。"""
    v = severity_velocity(delta_v, m_a, m_b)
    return 0.5 * REFERENCE_MASS_KG * v * v


def energy_thresholds(params: Dict[str, Any]) -> Tuple[float, float]:
    """把旧的 Δv 阈值换算成能量阈值（保证乘用车对乘用车逐档一致）。"""
    dv_med = float((params or {}).get("severity_delta_v_med", 7.0))
    dv_high = float((params or {}).get("severity_delta_v_high", 14.0))
    return (0.5 * REFERENCE_MASS_KG * dv_med ** 2,
            0.5 * REFERENCE_MASS_KG * dv_high ** 2)


def severity_of(delta_v: float, m_a: float, m_b: float, geometry: str,
                vru: bool, params: Optional[Dict[str, Any]] = None) -> str:
    """按伤害能量分 low / medium / high。

    谁是"受害者"决定了用哪个质量算 Δv：
      - 对方是 VRU（行人/两轮车）→ 受害方是**对方**，用 `Δv_other` 算能量
        （`m_a`/`m_b` 互换），这才是"车撞人"的物理量；旧实现用一个 1.6 的
        Δv 系数去补偿缺失的质量效应，现在质量效应显式进来了，1.6 退化为
        **弱势方的耐受系数**（行人能承受的 Δv 远低于 7 m/s 的乘用车阈值），保留。
      - 否则 → 受害方是自车，用 `Δv_ego`。

    几何修正沿用旧口径（对向 ×1.2），乘在**等效速度**上——乘用车对乘用车时
    与旧 `_severity` 逐档相同（见模块说明）。
    """
    if vru:
        v = severity_velocity(delta_v, m_b, m_a)
        v *= 1.6
    else:
        v = severity_velocity(delta_v, m_a, m_b)
    if str(geometry) == "head-on":
        v *= 1.2
    e = 0.5 * REFERENCE_MASS_KG * v * v
    e_med, e_high = energy_thresholds(params or {})
    if e >= e_high:
        return "high"
    if e >= e_med:
        return "medium"
    return "low"


def direction_weight(va, vb, unit_line, params: Optional[Dict[str, Any]] = None) -> float:
    """方向性权重 α ∈ [α_min, 1]：迎面接近 1.0，背离 α_min。

    `unit_line` 是从 A 指向 B 的单位向量；用 A 相对 B 的速度在这个方向上的投影判"接近"。
    θ = 相对速度与连线的夹角，α = α_min + (1-α_min)·0.5(1+cosθ)。
    相对速度退化（几乎静止）时返回中点，不假装"迎面"也不假装"背离"。
    """
    alpha_min = float((params or {}).get("alpha_min", ALPHA_MIN_DEFAULT))
    alpha_min = max(0.0, min(1.0, alpha_min))
    try:
        rv = (float(va[0]) - float(vb[0]), float(va[2]) - float(vb[2]))
        ul = (float(unit_line[0]), float(unit_line[2]))
    except (TypeError, IndexError, ValueError):
        return 0.5 * (1.0 + alpha_min)
    nr = math.hypot(rv[0], rv[1])
    nl = math.hypot(ul[0], ul[1])
    if nr < 1e-6 or nl < 1e-6:
        return 0.5 * (1.0 + alpha_min)
    cos_t = max(-1.0, min(1.0, (rv[0] * ul[0] + rv[1] * ul[1]) / (nr * nl)))
    return float(alpha_min + (1.0 - alpha_min) * 0.5 * (1.0 + cos_t))
