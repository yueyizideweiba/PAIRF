"""多阶段交通事故交互结构：预警区 / 危险区 / 发生区（多因素判据模型）。

论文核心："corner case 的生成由参数控制"，事故的演化过程也应由**多个可解释的因素**共同判定，
而不是单一标量。本模块把每帧的交互状态分解为若干**物理因素**，再由"能力包络 + 能量严重度"
综合成一个**二维风险**（紧急度 × 严重度），映射到可执行的区域与反应建议：

  安全 safe / 预警区 warning / 危险区 danger / 发生区 occurrence / 撞击 impact / 遮挡 occluded

--------------------------------------------------------------
一、判据因素（每个因素都逐帧计算、逐帧可解释、逐帧可追溯）
--------------------------------------------------------------
1. 纵向制动所需减速度 a_brake  —— 反应时间 t_r 后开始制动，减速度按加加速度 j 建立到目标值
   （建立时间 a/j），能在预测时域内不与对方 OBB 接触所需的最小 a。这是"刹不刹得住"的纵向
   能力判据。数值用**二分法精确求根**；一维闭合（对向/追尾）另有解析上界
   a_stop ≈ (d·j - sqrt(d²j² - v_rel³·j)) / v_rel，其中 d = gap - v_rel·t_r；
   j→∞ 退化为标准运动学解 v_rel²/(2d)。
2. 横向转向所需加速度 a_lat     —— 要在 (TTC - t_r) 秒内横向避让 OBB 净空 W_clr（两车半宽之和
   + 余量，而非固定一个车道宽），所需的最小横向加速度 a_lat = 2·W_clr / (TTC - t_r)²。
   这是"转不转得开"的横向能力判据。
3. 撞击严重度（能量）Δv + 接触几何 —— 预测接触时的相对速度 |v_a - v_b|，与接触几何
   （对向 head-on / 侧面 side / 追尾 rear / 静止 stationary）一起决定后果严重度。
4. 物体类型（VRU 弱势道路使用者）—— 行人类体积的参与者给更大的安全余量与更保守的严重度。
5. 路面附着 μ —— 与重力一起给出**摩擦圆**半径 μ·g：纵向与横向共用同一条摩擦圆
   （(a_x/μg)² + (a_y/μg)² ≤ 1），而不是各自一套固定上限，纵向用得多、横向剩得就少。
   车辆自身另有制动上限（按车长分档：乘用车 8.0、中型车 6.0、大型车 4.5 m/s²），
   纵向能力取"车辆上限"与 μ·g 的较小者。湿滑/冰雪直接压低 μ → 危险区与发生区变宽。
   路面条件可由 road_condition（dry/wet/snow/ice）直接给出 μ。
6. TTC 与反应裕度 —— TTC 是时间紧迫度；反应裕度 = TTC - t_r 是"反应之后还剩多少时间"。
7. 机动余量 μ —— μ_brake = 1 - a_brake/cap_brake、μ_lat = 1 - a_lat/cap_lat（1=零负担，0=用满能力，
   <0=能力不足）。最优机动余量 μ* = max(μ_brake, μ_lat) 是"还剩多少能力"的连续、可比较指标。

--------------------------------------------------------------
二、能力上限 → 区域（紧急度维度）
--------------------------------------------------------------
对三种机动各评一个"能力档位"：
    制动：a_brake=0→无冲突；≤a_comfort→舒适；≤cap_brake→紧急；>cap_brake→不足
    转向：a_lat ≤ a_lat_comfort→舒适；≤cap_lat→紧急；>cap_lat→不足
    制动+转向组合：扫描纵向用量 a_x，制动延长了可用时间，横向需求 a_y(a_x) 随之下降；
                   只要 (a_x/μg)² + (a_y/μg)² ≤ 1，这一对就是可行的
主车取**最好的一种机动**：
    最优=舒适 → 预警区；最优=紧急 → 危险区；三种都不可行 → 发生区（不可避免碰撞态 ICS）
（若预测本就无接触 → safe；若已接触 → impact。）

加上组合机动之后，"发生区"只会变小、不会变大：只算单方向时判为不可避免的一些状态，
实际可以靠"一边制动一边转向"化解，现在能被识别出来。

这与 ISO 15623、RSS（"合理响应"含制动与转向）、不可避免碰撞态 ICS（Fraichard & Asama 2004）
一致，且比"单一最晚反应帧"更完整：它同时回答"该不该动、能动哪种、还来不来得及"。

--------------------------------------------------------------
三、严重度维度 → 风险等级（二维风险）
--------------------------------------------------------------
risk_level = 紧急度(区域) × 严重度(Δv·几何·类型)：
    occurrence + 高严重度 → critical；occurrence → severe；danger → high；
    warning → elevated；safe → low。
区域回答"多紧急"，严重度回答"多严重"，两者共同决定响应优先级与"最小化损失"的具体动作。

--------------------------------------------------------------
四、参数（全部可调，全部决定"corner case 是否/何时发生"）
--------------------------------------------------------------
t_reaction_s / a_comfort_mps2 / a_emergency_mps2 / mu / g_mps2 / road_condition / lane_width_m /
a_lat_comfort_mps2 / brake_buildup_jerk_mps3 / steer_brake_share / use_brake_buildup /
use_vehicle_cap / use_friction_ellipse / use_combo_maneuver / horizon_s / dt_pred_s / a_scan_step_mps2 / d_near_miss_m /
vru_margin_m / post_impact_frames / severity_delta_v_high / severity_delta_v_med
"""

from __future__ import annotations

import functools
import math
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from obb_geometry import check_collision, collision_context

try:  # 机动合成包络（MCE）：与 phase_zones 同目录即可导入
    import maneuver_envelope as _me
except Exception:  # noqa: BLE001
    try:
        from . import maneuver_envelope as _me  # type: ignore
    except Exception:  # noqa: BLE001
        _me = None

try:  # 模态集（I1）与模态度求解器（I2）：同目录即可导入
    import mode_set as _mset
    import avoid_solver as _avoid
    import mode_posterior as _mpost
except Exception:  # noqa: BLE001
    try:
        from . import mode_set as _mset  # type: ignore
        from . import avoid_solver as _avoid  # type: ignore
        from . import mode_posterior as _mpost  # type: ignore
    except Exception:  # noqa: BLE001
        _mset = None
        _avoid = None
        _mpost = None

try:  # 严重度能量化（I6）
    import severity as _sev
except Exception:  # noqa: BLE001
    try:
        from . import severity as _sev  # type: ignore
    except Exception:  # noqa: BLE001
        _sev = None

try:  # 遮挡幽灵模态（I3）
    import occlusion_prior as _occ
except Exception:  # noqa: BLE001
    try:
        from . import occlusion_prior as _occ  # type: ignore
    except Exception:  # noqa: BLE001
        _occ = None

# 调试开关：包络构造里被吞掉的异常默认不抛出（生产路径要"降级不中断"），
# 排查时置 True 即可看到真实堆栈。
_ENV_DEBUG_RAISE = False

# --------------------------------------------------------------------------- 区域枚举
ZONE_SAFE = "safe"
ZONE_WARNING = "warning"
ZONE_DANGER = "danger"
ZONE_OCCURRENCE = "occurrence"
ZONE_IMPACT = "impact"
ZONE_OCCLUDED = "occluded"
ZONE_NA = "n/a"

_ZONE_ORDER = {
    ZONE_NA: -2, ZONE_OCCLUDED: -1, ZONE_SAFE: 0, ZONE_WARNING: 1,
    ZONE_DANGER: 2, ZONE_OCCURRENCE: 3, ZONE_IMPACT: 4,
}

_ZONE_ADVICE = {
    ZONE_SAFE: {"action": "normal", "level": 0,
                "text": "正常行驶，保持观察（预测时域内无冲突）"},
    ZONE_WARNING: {"action": "monitor_brake", "level": 1,
                   "text": "预警阶段：保持监测，准备以舒适减速度减速，并评估变道空间"},
    ZONE_DANGER: {"action": "emergency_maneuver", "level": 2,
                  "text": "危险阶段：立即紧急制动(AEB)或按规则变道避让"},
    ZONE_OCCURRENCE: {"action": "minimize_damage", "level": 3,
                      "text": "不可规避阶段：碰撞不可避免，全力制动减小相对速度，并调整接触角度以最小化损失"},
    ZONE_IMPACT: {"action": "post_impact", "level": 4,
                  "text": "已发生接触：稳住方向、持续制动、开启双闪、执行最小风险停车"},
    ZONE_OCCLUDED: {"action": "occluded", "level": 0,
                    "text": "遮挡（鬼探头）：参与者不可见，无有效感知，应降低车速/依赖遮挡推理"},
    ZONE_NA: {"action": "unknown", "level": -1, "text": "位姿缺失，无法判定"},
}

PHASE_PARAMS_DEFAULT = {
    "t_reaction_s": 0.7,
    "a_comfort_mps2": 3.0,        # 日常轻刹车的水平（预警/危险分界）
    "a_emergency_mps2": 8.0,      # 车辆自身纵向制动上限（分档不可用时的兜底）
    "mu": 0.8,                    # 路面附着系数
    "g_mps2": 9.8,
    "lane_width_m": 3.5,          # 转向避让的横向位移（一个车道）
    "a_lat_comfort_mps2": 2.0,    # 日常转向的水平
    "brake_buildup_jerk_mps3": 20.0,  # 制动建立过程的加加速度（建立时间 = a/j，紧急制动约 0.4s）
    "steer_brake_share": 0.15,        # 转向机动中同时用掉的纵向附着比例
    "use_brake_buildup": True,        # 制动建立过程（斜坡）开关，供消融
    "use_vehicle_cap": True,          # 按车长分档的车辆自身上限开关，供消融
    "use_friction_ellipse": True,     # 摩擦圆（纵向横向共用附着）开关，供消融
    "use_combo_maneuver": True,       # 组合机动（一边制动一边转向）开关，供消融
    # 能力边界模型：disk（旧：路面摩擦圆）| ellipse（纵/横不同 cap，含车辆横向 cap）
    # | superellipse（在 ellipse 上用 p 调整组合滑移形状，p=2 即椭圆）
    "capability_model": "ellipse",
    "capability_p": 2.0,
    "horizon_s": 4.0,
    "dt_pred_s": 0.1,
    "a_scan_step_mps2": 0.25,
    "d_near_miss_m": 3.0,         # 无接触但"近距离擦过"的最近距离阈值
    "vru_margin_m": 1.0,          # 行人类物体的额外安全余量
    "max_region_radius_m": 40.0,  # 区域环半径封顶（避免高速对向时环铺满整个场景）
    # ---- 机动合成包络（MCE）----
    "use_maneuver_envelope": True,     # 时间线/两两相态里是否附带新包络
    "emit_envelope": False,           # 两两相态默认不落包络（JSON 体积），按需打开
    "envelope_rays": 48,              # 等值线极坐标采样数（studio 每帧多对，48 足够）
    "envelope_clearance_mode": "remaining",  # remaining（新）/ fixed（复现旧分档）
    "max_pair_distance_m": 50.0,  # 全局两两：超过该间距的对接"接近过程"无意义（判 safe，去噪）
    "thw_warning_s": 1.0,         # 车头时距阈值：低于它且无预测接触时判"预警"（跟车/贴车过近）
    "thw_danger_s": 0.5,          # 车头时距阈值：低于它判"危险"
    "post_impact_frames": 2,
    "severity_delta_v_high": 14.0,
    "severity_delta_v_med": 7.0,
    "accel_prediction": True,     # 二阶预测：用实测加速度（饱和）外推
    "accel_sat_mps2": 3.0,        # 预测加速度饱和值
    "accel_prediction_horizon_s": 0.5,  # 只在这段时间内沿用实测加速度，之后按匀速（避免 4s 持续加速的过度悲观）
    # ---- 尺寸约定与横向可执行性（2026-10 精度修正）----
    # 仓库内 TrackManager / OBB 统一用 [length, width, height]；历史调用方（部分验证脚本）
    # 传的是 [width, height, length]。auto 会按几何启发式识别，也可显式指定 lwh / whl。
    "dims_format": "auto",
    # 横向需求剖面：const_accel（旧，2W/T²，等价阶跃恒加速度）、
    # smoothstep（C¹ 转向，峰值 6W/T²）、ramped（按横向 jerk 建立，数值解峰值）
    "lateral_profile": "const_accel",
    "max_lat_jerk_mps3": 12.0,    # ramped 剖面的横向加加速度上限
    # 纵向能力边界容差：二分积分/解析制动剖面在边界上会有 ~1% 的离散差；
    # 若 cap 仍接触、cap×(1+tol) 已能避免，就把该帧判为“危险区（用满能力可避免）”，
    # 而不是 occurrence。关闭该容差即回到旧行为（供回归/消融）。
    "boundary_tolerance": True,
    "boundary_tolerance_ratio": 0.05,
    # 停住后是否仍会被撞：对向场景里“刹停”可能只是把碰撞推迟到预测时域之外，
    # 因此用更长时域再检查一次；命中则说明纯制动不可解（需要转向）。
    "stop_collision_check": True,
    "stop_horizon_s": 8.0,
    # 区域迟滞：连续 N 帧满足更严重区域才切换（impact 立即切换）；1 = 关闭
    "zone_hysteresis_frames": 1,
    # 预警被“压缩”的时长阈值（秒）；skipped 与 compressed 互斥
    "warning_compressed_s": 0.3,
    # ---- 可规避性分级 v2（I1 模态集 / I2 求解器 / I4 机会约束分级）----
    # legacy_mode=True == 改造前行为（**默认**）。理由：老调用方（studio API、
    # 批量脚本、评测）不应因为升级判据而静默改变结论；要用机会约束分级必须显式
    # 传 legacy_mode=False。`mode_set="degenerate"` + `residual_risk_eps=0` 时，
    # 新路径会逐帧退化为旧 zone（T2 回归线）。
    "legacy_mode": True,
    "mode_set": "default",              # "default"（6 模态先验）| "degenerate"（单 keep 模态）
    "mode_prior_source": "table",       # "table" | "calibrated" | "learned"（后两者由 I13 产出）
    # M2：给定权重路径时，时间线每帧用 HGAT+GRU 预测 6 路先验（替换常数表）；None = 关闭
    "mode_prior_model": None,
    "mode_prior_path": None,            # calibrated/learned 时的 mode_prior_table.json 路径
    "mode_prior_scale": 1.0,            # 先验整体缩放，供消融
    "mode_probs_override": None,        # dict{模态名: 概率}，直接覆盖单个模态先验
    # ---- 02 行为证据 → 贝叶斯后验（I15.3）----
    # 打开后：用周围参与者最近两帧的横向位移 / 加速度符号 / 航向变化更新 p_m
    # （p_m^+ ∝ p_m^0·L_m(Δy, sgn a, signals)^{1/T}）。退化模态或无疑据时不动（T34）。
    #
    # **默认关**：它是一套新的概率估计器，会同时改 p_m 与 p_c/κ，从而可能**放宽**相态
    # （证据支持 keep 时 κ 上升）。老脚本/回归测试（如 A17 的摩擦圆隔离）必须在
    # 未开启的状态下复现原口径；Studio 与 KG 两个产品路径显式置 True，口径彼此一致。
    "use_mode_posterior": False,
    "posterior_temperature": 1.0,       # 1 = 标准贝叶斯；>1 更激进，<1 更保守（消融用）
    "yaw_rate_ref_radps": 0.15,         # turn 模态的默认偏航率
    "residual_risk_eps": 0.05,          # 机会约束的可接受残余风险 ε（手设回退值）
    # ---- M3 共形校准后的三档门槛（None → 回退 residual_risk_eps）----
    # 由 tools/calibrate_conformal.py 产出；split conformal 给"误警率 ≤ α"的统计上界。
    "eps_p_hit0": None,
    "eps_p_c": None,
    "eps_kappa": None,
    "conformal_path": None,             # 指向 conformal_calibration.json 时自动填上面三项
    # 模态早停（§I2 第 5 条）。默认 **关**：早停会把 p_c/κ 变成下界，而这两个量是
    # F10/F11 曲线的直接数据源；实测危险帧通常只有 1~2 个模态真的接触，
    # 省下的时间有限、代价是曲线不再精确。显式打开后剩余模态按 feasible=False 填并标 pruned。
    "mode_early_stop": False,
    # 默认反解接触时间分段；显式传入比例序列可复现离散扫描。
    "mode_combo_fracs": None,
    # 运行时模态预算（§I10）：按先验保留前 N 个并重新归一。默认 6 = 不截断；
    # 降到 3 可把 solve_pair 从 ~16 ms 压到 ~8 ms（被丢弃的质量记进 decision）。
    "mode_budget": 6,
    # 模态先验的语境（缺项按中性处理，不猜）：是否路口、本车道限速
    "at_intersection": False,
    "lane_speed_limit_mps": None,
    # ---- I6 严重度能量化 / I7 指标与曲线 ----
    "severity_model": "energy",         # "energy"（能量+自车 Δv，I6）| "reference_dv"（旧 Δv 分档）
    "alpha_min": 0.6,                   # 方向性权重下界（迎面 1.0 / 背离 0.6）
    "wcs_compress_threshold": 1.5,      # 预警压缩的 WCS 阈值（1/s）
    "emit_curves": True,                # 是否输出 p_c / κ 曲线（F10/F11 的数据源）
    # ---- I3 遮挡潜风险（幽灵模态）----
    "use_phantom_modes": True,          # 关掉即回到旧的"遮挡 = 弃权"行为
    "phantom_samples": 3,               # 阴影锥内采几个幽灵
    "occlusion_lambda": 1.2,            # 出现先验的时间增益率（1/s）
    "occlusion_lane_rate": 0.7,         # 单车道"有来车"的基础概率
    "occlusion_class_prior": 1.5,       # VRU/两轮车的上调倍数
    "occlusion_max_range_m": 35.0,      # 阴影锥最远采样距离
    "occlusion_phantom_speed_mps": 8.0, # 幽灵的典型接近车速
    "occlusion_warn_threshold": 0.5,    # p_emerge 达到该值时 zone 至少 warning
    # 纯阴影几何注入（I3 原设计）：不要求存在"已知但不可见"的参与者，
    # 只要前方有大车挡出阴影就按先验采样幽灵。**默认关**：它会在空阴影上报警，
    # 权衡曲线由 tools/eval_occlusion.py 量出来后再决定是否默认开。
    "phantom_shadow_only": False,
    "occlusion_default_t_occluded_s": 0.6,   # 无 HIST 标注时假设的已遮挡时长
    "occlusion_min_occluder_vol_m3": 4.0,    # 够大才当遮挡物（行人挡不住车）
    "occlusion_use_lane_map": True,          # 用车道图压掉"阴影盖在路外"的假风险
    "occlusion_lane_map_max_dist_m": 6.0,    # 离最近车道超过该距离 → 该处不可能来车
}

# 路面条件 → 附着系数（调用方给 params["road_condition"] 即启用；显式给 mu 时以 mu 为准）
ROAD_CONDITION_MU = {"dry": 0.85, "wet": 0.60, "snow": 0.25, "ice": 0.12}

# 车辆自身纵向制动上限：按车长分档（m/s²）。货车的自身制动能力明显低于乘用车，
# 只有把它体现出来，"能力"才同时取决于车辆与路面。
VEHICLE_CAP_MPS2 = {
    "passenger": 8.0,   # 车长 < 6 m
    "medium": 6.0,      # 6 ~ 8 m（轻卡、厢式货车）
    "large": 4.5,       # ≥ 8 m（货车、客车）
    "pedestrian": 8.0,  # 行人不降档（可原地停住）
}

# 车辆自身横向加速度上限：按车长分档（m/s²）。与纵向表分开：乘用车/货车的侧向
# 极限由侧倾、轮胎与转向几何共同决定，通常低于纵向制动上限，不能复用 VEHICLE_CAP_MPS2。
VEHICLE_LAT_CAP_MPS2 = {
    "passenger": 8.0,   # 车长 < 6 m
    "medium": 5.0,      # 6 ~ 8 m
    "large": 3.0,       # ≥ 8 m
    "pedestrian": 8.0,  # 行人不降档
}

# 组合机动的纵向用量扫描点（按纵向上限的比例）
COMBO_BRAKE_FRACS = (0.15, 0.30, 0.50, 0.70, 0.85, 1.00)

SCENARIO_PHASE_PROFILES: Dict[str, Dict[str, float]] = {
    "pedestrian-crossing": {"t_reaction_s": 0.9, "a_emergency_mps2": 9.0, "d_near_miss_m": 3.5},
    "occluded-pedestrian-pileup": {"t_reaction_s": 1.0, "d_near_miss_m": 3.5},
    "head-on": {"a_emergency_mps2": 9.0, "a_comfort_mps2": 3.5},
    "hard-brake": {"t_reaction_s": 1.2},
    "chain-reaction-rear-end": {"t_reaction_s": 0.9},
    "cutin-brake-pileup": {"t_reaction_s": 0.9},
    "intersection-tbone": {"mu": 0.7},
}


# --------------------------------------------------------------------------- 工具
def _canon_dims(dims, fmt: str = "auto") -> List[float]:
    """把包围盒尺寸统一成仓库实际使用的 [width, height, length]（米）。

    重要：仓库的位姿约定是 **航向 = 局部 z 轴**（`corner_case._pose_facing` 把前进方向写到
    第 3 列），`collision_physics.BoundingBox` 的局部 x/y/z 三个半轴因此对应
    [宽度, 高度, 长度]。数据里的 `dimensions`（Waymo 018）中位数约为 [1.95, 1.39, 2.78]，
    也确实按 [W, H, L] 存储。历史上有些注释写成 [L, W, H]，容易误导；这里统一成 [W, H, L]，
    并提供 `dims_format` 兼容显式传 [L, W, H] 的调用方。

    fmt:
      - "whl"（默认）：输入已是 [W, H, L]；
      - "lwh"：输入是 [L, W, H]，转换为 [W, H, L]；
      - "auto"：若最长维在最后 → 视为 [W,H,L]；若最长维在最前 → 视为 [L,W,H]；
        接近立方体（行人）时保持原样（[W,H,L]）。
    """
    try:
        d = [float(dims[0]), float(dims[1]), float(dims[2])]
    except Exception:  # noqa: BLE001
        return [2.0, 1.7, 4.5]
    return list(_canon_dims_t((d[0], d[1], d[2]), str(fmt or "auto").lower()))


@functools.lru_cache(maxsize=8192)
def _canon_dims_t(d: Tuple[float, float, float], fmt: str) -> Tuple[float, float, float]:
    """`_canon_dims` 的缓存内核：返回 tuple，避免每个接触步都重算一遍。

    为什么值得缓存：预测 rollout 里每一步的 `_contact` 都会把两辆车的 dims 归一化一次，
    一次 solve_pair 实测调用 `_canon_dims` **2408 次**（全是同一对尺寸的重复）。
    缓存键是尺寸的浮点三元组，语义与逐次重算完全一致。
    """
    if any(x <= 0.0 for x in d) or any(x != x for x in d):
        return (2.0, 1.7, 4.5)
    if fmt == "lwh":
        return (d[1], d[2], d[0])
    if fmt == "whl":
        return d
    # auto：最长维在最后 → [W, H, L]；最长维在最前 → [L, W, H]
    if d[0] >= d[2] * 1.15:
        return (d[1], d[2], d[0])
    return d


def _dims(tm, tid: int) -> List[float]:
    try:
        d = tm.get_track_dimensions(int(tid))
        if d and all(abs(float(x)) > 1e-3 for x in d[:3]):
            return [float(d[0]), float(d[1]), float(d[2])]
    except Exception:  # noqa: BLE001
        pass
    return [4.5, 2.0, 1.6]


def _class_of(dims: List[float]) -> str:
    try:
        vol = abs(float(dims[0]) * float(dims[1]) * float(dims[2]))
    except Exception:  # noqa: BLE001
        return "vehicle"
    if vol < 2.0:
        return "pedestrian"
    if vol < 30.0:
        return "vehicle"
    return "large_vehicle"


def _radius(dims: List[float]) -> float:
    d = _canon_dims(dims)
    return 0.5 * math.hypot(float(d[0]), float(d[2]))


def _mu_g(params) -> float:
    """摩擦圆半径：μ·g。"""
    return float(params["mu"]) * float(params["g_mps2"])


def _vehicle_cap(dims, params) -> float:
    """按车长（归一化后的 dims[2]，单位 m）分档的车辆自身制动上限。"""
    if not dims:
        return float(params["a_emergency_mps2"])
    try:
        d = _canon_dims(dims, params.get("dims_format", "auto") if isinstance(params, dict) else "auto")
        length = float(d[2])
        vol = abs(float(d[0]) * float(d[1]) * float(d[2]))
    except Exception:  # noqa: BLE001
        return float(params["a_emergency_mps2"])
    if vol < 2.0:
        return float(VEHICLE_CAP_MPS2["pedestrian"])
    if length >= 8.0:
        return float(VEHICLE_CAP_MPS2["large"])
    if length >= 6.0:
        return float(VEHICLE_CAP_MPS2["medium"])
    return float(VEHICLE_CAP_MPS2["passenger"])


def _vehicle_lat_cap(dims, params) -> float:
    """按车长分档的车辆自身横向加速度上限（与 _vehicle_cap 同一套分档）。"""
    if not dims:
        return float(VEHICLE_LAT_CAP_MPS2["passenger"])
    try:
        d = _canon_dims(dims, params.get("dims_format", "auto") if isinstance(params, dict) else "auto")
        length = float(d[2])
        vol = abs(float(d[0]) * float(d[1]) * float(d[2]))
    except Exception:  # noqa: BLE001
        return float(VEHICLE_LAT_CAP_MPS2["passenger"])
    if vol < 2.0:
        return float(VEHICLE_LAT_CAP_MPS2["pedestrian"])
    if length >= 8.0:
        return float(VEHICLE_LAT_CAP_MPS2["large"])
    if length >= 6.0:
        return float(VEHICLE_LAT_CAP_MPS2["medium"])
    return float(VEHICLE_LAT_CAP_MPS2["passenger"])


def _lateral_cap(a_x: float, params) -> float:
    """摩擦圆上还剩多少横向能力：sqrt((μg)² - a_x²)。"""
    mg = _mu_g(params)
    return math.sqrt(max(0.0, mg * mg - float(a_x) ** 2))


def _ellipse_ok(a_x: float, a_y: float, params) -> bool:
    """一对（纵向, 横向）用量是否落在当前能力包络内。

    - capability_model="disk"：旧行为，路面摩擦圆（μg），供回归/消融；
    - "ellipse"/"superellipse"：以 cap_brake / cap_lat 为半轴的超椭圆，
      指数 p 控制组合滑移形状（p=2 即椭圆；p>2 更“方”，p<2 更“尖”）。
    """
    model = str(params.get("capability_model", "ellipse")).lower()
    if model == "box":
        # **无耦合**的矩形包络：纵/横各自独立取上限。
        # 这是"摩擦圆"的对照组——用来证明 (a_x/μg)²+(a_y/μg)²≤1 的耦合确实会
        # 否决一些"纵横向都够、但合起来不够"的机动（C2 的物理根基）。
        bx0 = float(params.get("cap_brake_mps2", _mu_g(params)))
        by0 = float(params.get("cap_lat_mps2", _mu_g(params)))
        return abs(float(a_x)) <= bx0 + 1e-9 and abs(float(a_y)) <= by0 + 1e-9
    if model == "disk":
        mg = _mu_g(params)
        if mg <= 1e-9:
            return False
        if float(a_x) > mg + 1e-9:
            return False
        return (float(a_x) / mg) ** 2 + (float(a_y) / mg) ** 2 <= 1.0 + 1e-9
    bx = float(params.get("cap_brake_mps2", _mu_g(params)))
    by = float(params.get("cap_lat_mps2", _mu_g(params)))
    pp = float(params.get("capability_p", 2.0))
    if bx <= 1e-9 or by <= 1e-9:
        return False
    if abs(float(a_x)) > bx + 1e-9 or abs(float(a_y)) > by + 1e-9:
        return False
    return (abs(float(a_x)) / bx) ** pp + (abs(float(a_y)) / by) ** pp <= 1.0 + 1e-9


_CONF_CACHE: Dict[str, Any] = {"key": None, "eps": None}


def _conformal_eps(p: Dict[str, Any]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """M3：从 `conformal_path` 读三档门槛（带 mtime 缓存）；读不到就返回 (None,None,None)。

    显式给了 `eps_*` 的优先，文件只做兜底——这样"同一场景、换门槛"的消融可控。
    """
    e0 = p.get("eps_p_hit0")
    ec = p.get("eps_p_c")
    ek = p.get("eps_kappa")
    if e0 is not None and ec is not None and ek is not None:
        return float(e0), float(ec), float(ek)
    path = p.get("conformal_path")
    if not path:
        return (None if e0 is None else float(e0),
                None if ec is None else float(ec),
                None if ek is None else float(ek))
    try:
        import os
        mtime = os.path.getmtime(str(path)) if os.path.isfile(str(path)) else 0.0
        key = (str(path), mtime)
        if _CONF_CACHE.get("key") != key:
            import conformal as _cf
            cal = _cf.load(str(path))
            _CONF_CACHE.update({"key": key, "eps": cal})
        cal = _CONF_CACHE.get("eps") or {}
    except Exception:  # noqa: BLE001
        cal = {}
    g = lambda k, cur: (cur if cur is not None else cal.get(k))  # noqa: E731
    v0, vc, vk = g("eps_p_hit0", e0), g("eps_p_c", ec), g("eps_kappa", ek)
    return (None if v0 is None else float(v0),
            None if vc is None else float(vc),
            None if vk is None else float(vk))


def _pair_params(params, dims_a):
    """这对判定的能力上限：按主车尺寸分档 + 能力包络，返回 params 的副本（不修改入参）。

    capability_model:
      - "disk"        : 旧口径，横向只看路面圆（μg），供回归/消融；
      - "ellipse"     : 纵向 min(车辆纵向 cap, μg)，横向 min(车辆横向 cap, 路面剩余量)，
                        组合用椭圆（p=2）；
      - "superellipse": 同 ellipse，组合边界用 (|a_x|/b_x)^p + (|a_y|/b_y)^p = 1。

    use_vehicle_cap 关闭时不施加车辆纵/横 cap；use_friction_ellipse 关闭时横向退回
    0.9·μg（旧行为）。comfort 阈值在此夹紧到 capacity，保证 c_m ≤ b_m（§4.3）。
    """
    p = dict(params)
    mg = _mu_g(p)
    p["mu_g_mps2"] = mg
    use_veh = bool(p.get("use_vehicle_cap", True))
    veh = _vehicle_cap(dims_a, p) if use_veh else float(p["a_emergency_mps2"])
    p["vehicle_cap_mps2"] = float(veh)
    p["cap_brake_mps2"] = min(float(veh), mg)

    model = str(p.get("capability_model", "ellipse")).lower()
    if model == "disk":
        # 旧口径：横向只看路面圆，固定预留 steer_brake_share 的纵向附着。
        p["vehicle_lat_cap_mps2"] = None
        if bool(p.get("use_friction_ellipse", True)):
            share = float(p.get("steer_brake_share", 0.15))
            p["cap_lat_mps2"] = _lateral_cap(share * mg, p)
        else:
            p["cap_lat_mps2"] = 0.9 * mg
    else:
        veh_lat = _vehicle_lat_cap(dims_a, p) if use_veh else float("inf")
        p["vehicle_lat_cap_mps2"] = float(veh_lat)
        if bool(p.get("use_friction_ellipse", True)):
            share = float(p.get("steer_brake_share", 0.15))
            road_lat = _lateral_cap(share * mg, p)
        else:
            road_lat = 0.9 * mg
        p["cap_lat_mps2"] = min(float(veh_lat), float(road_lat))

    # 阈值必须嵌套：comfort ≤ capacity；否则低附着会出现“假预警”（§4.3）。
    p["a_comfort_mps2"] = min(float(p["a_comfort_mps2"]), float(p["cap_brake_mps2"]))
    p["a_lat_comfort_mps2"] = min(float(p["a_lat_comfort_mps2"]), float(p["cap_lat_mps2"]))
    p["capability_model"] = (model if model in ("disk", "ellipse", "superellipse", "box")
                             else "ellipse")
    p["capability_p"] = float(p.get("capability_p", 2.0)) if model == "superellipse" else 2.0
    return p


def _shape_ctx(tm, a, b, margin: float = 0.0):
    """为 phase_zones 的 hot loop 提供 2.5D 逐物体碰撞体上下文。"""
    if tm is not None and hasattr(tm, "get_collision_shape"):
        try:
            ca = tm.get_collision_shape(int(a))
            cb = tm.get_collision_shape(int(b))
            if ca is not None and cb is not None:
                return collision_context(ca, cb, margin=margin)
        except Exception:  # noqa: BLE001
            pass
    return nullcontext()


# 预测期 AABB 预筛的保守余量（米）。必须大于 `check_collision` 内部的 float32 舍入误差，
# 否则"相切附近"会出现预筛说分离、SAT 说接触的不一致（实测会改 a* 的第 2 位小数）。
_PRED_EPS = 2e-3


def _half_extents_xz(pose, d) -> Tuple[float, float]:
    """OBB 在世界 x/z 轴上的投影半宽（用于 AABB 预筛）。"""
    m = np.asarray(pose, dtype=np.float64)
    sz, cz = float(m[0, 2]), float(m[2, 2])
    n = math.hypot(sz, cz)
    if n < 1e-9:
        sz, cz = 0.0, 1.0
    else:
        sz, cz = sz / n, cz / n
    length, width = float(d[2]), float(d[0])
    return (0.5 * (length * abs(sz) + width * abs(cz)),
            0.5 * (length * abs(cz) + width * abs(sz)))


def _contact_pred(pa, dims_a, pb, dims_b) -> bool:
    """**预测 rollout 专用**的接触判定：世界轴 AABB 必分预筛 + 原 `check_collision`。

    为什么单独开一个：`separating_axis_test` 里的 `np.cross`/`moveaxis` 是整个
    solve_pair 的热点（cProfile 约占一半时间），而它的调用里大部分其实是
    "包围圆相交、但盒子在某个世界轴上早就分开了"的伪近距。
    预筛只用必要条件（x 或 z 轴投影分离 ⇒ 两 OBB 必不接触），对任意朝向都成立，
    **不会漏判**，所以结果与直接调 `check_collision` 完全一致。

    只在没有 `collision_context` 的路径使用：预测期从不进入逐物体 footprint 上下文
    （`analyze_pair` 里那个 `with` 只包住当前帧判定），所以这里用 OBB 是安全的；
    若将来把预测放进 footprint 上下文，必须改回 `_contact`，否则 footprint 比 dims 大时
    预筛会误删真实接触。
    """
    ca, cb = np.asarray(pa, dtype=np.float64)[:3, 3], np.asarray(pb, dtype=np.float64)[:3, 3]
    da, db = _canon_dims(dims_a), _canon_dims(dims_b)
    if float(np.linalg.norm(ca - cb)) > _radius(da) + _radius(db) + 1e-3:
        return False
    dx = float(ca[0] - cb[0])
    dz = float(ca[2] - cb[2])
    hax, haz = _half_extents_xz(pa, da)
    hbx, hbz = _half_extents_xz(pb, db)
    # 余量必须 > float32 舍入误差：`check_collision` 里位姿/尺寸都被转成 float32，
    # 用 1e-6 的余量会在"相切附近"把本来的接触判成不接触（实测 a* 差 0.008）。
    # 2 mm 的保守余量对判据无影响（只是偶尔多调用一次 SAT），换取的是一致性。
    if abs(dx) > hax + hbx + _PRED_EPS or abs(dz) > haz + hbz + _PRED_EPS:
        return False
    hit, _ = check_collision(np.asarray(pa, dtype=np.float32), da,
                             np.asarray(pb, dtype=np.float32), db)
    return bool(hit)


def _contact(pa, dims_a, pb, dims_b) -> bool:
    ca, cb = pa[:3, 3], pb[:3, 3]
    da, db = _canon_dims(dims_a), _canon_dims(dims_b)
    if float(np.linalg.norm(ca - cb)) > _radius(da) + _radius(db) + 1e-3:
        return False
    hit, _ = check_collision(np.asarray(pa, dtype=np.float32), da,
                             np.asarray(pb, dtype=np.float32), db)
    return bool(hit)


def _motion_series(tm, tid, frames, fps):
    dt = 1.0 / float(fps)
    centers: Dict[int, np.ndarray] = {}
    for f in frames:
        p = tm.get_track_pose(int(tid), int(f))
        if p is not None:
            centers[int(f)] = np.asarray(p, dtype=np.float32)[:3, 3].copy()
    fs = sorted(centers)
    vel: Dict[int, np.ndarray] = {}
    acc: Dict[int, np.ndarray] = {}
    # 速度上限按类别：原始 track 有跳变时，中心差分会给出 60–70 m/s 的假速度，
    # 进而把 40 m 外的物体画成巨大预警区。先做类别限幅，再用整段中位速度回退。
    try:
        _cls = _class_of(_dims(tm, tid))
    except Exception:  # noqa: BLE001
        _cls = "vehicle"
    _cap = {"pedestrian": 8.0, "cyclist": 16.0}.get(_cls, 45.0)
    for i, f in enumerate(fs):
        if i > 0 and i < len(fs) - 1:
            v = (centers[fs[i + 1]] - centers[fs[i - 1]]) / (2.0 * dt)
        elif i < len(fs) - 1:
            v = (centers[fs[i + 1]] - centers[f]) / dt
        elif i > 0:
            v = (centers[f] - centers[fs[i - 1]]) / dt
        else:
            v = np.zeros(3, dtype=np.float32)
        vel[f] = v.astype(np.float64)
    _vs = np.asarray([vel[f] for f in fs], dtype=np.float64) if fs else np.zeros((0, 3))
    _vmed = np.median(_vs, axis=0) if len(_vs) else np.zeros(3)
    _vmed_n = float(np.linalg.norm(_vmed))
    if _vmed_n > _cap:
        _vmed = _vmed * (_cap / _vmed_n)
    for f in fs:
        if float(np.linalg.norm(vel[f])) > _cap:
            vel[f] = _vmed.copy()
    for i, f in enumerate(fs):
        if i > 0:
            a = (vel[f] - vel[fs[i - 1]]) / dt
            _an = float(np.linalg.norm(a))
            if _an > 12.0:
                a = a * (12.0 / _an)
            acc[f] = a.astype(np.float64)
        else:
            acc[f] = np.zeros(3, dtype=np.float64)
    return centers, vel, acc


def _advance(pose: np.ndarray, vel: np.ndarray, acc: np.ndarray, dt: float,
             accel_prediction: bool, accel_sat: float):
    """二阶外推一步：速度沿航向以饱和后的纵向加速度更新（速度不回退到负）。"""
    p = np.array(pose, dtype=np.float64).copy()
    v = np.asarray(vel, dtype=np.float64).copy()
    if accel_prediction:
        spd = float(np.linalg.norm(v))
        if spd > 1e-6:
            h = v / spd
            a_long = float(np.dot(np.asarray(acc, dtype=np.float64), h))
            a_long = max(-accel_sat, min(accel_sat, a_long))
            spd = max(0.0, spd + a_long * dt)
            v = h * spd
    p[:3, 3] += v * dt
    return p, v


def _mode_lat_offset(t: float, mode) -> float:
    """模态的横向位移剖面 s(t)（sigmoid，s(0)=0，s(∞)=dy_lat）。

    为什么要减去 s(0)：`t_start=0` 时裸 sigmoid 在 t=0 已经走到一半，会让对方
    一上来就横跳半个车道——这不是"切入"，是瞬移。用 `(σ(u)-σ(u0))/(1-σ(u0))`
    归一化，保证 t=0 位移为 0 且终值仍为 dy_lat。
    """
    tau = max(1e-3, float(mode.lat_tau))
    t0 = float(mode.t_start)
    te = min(float(t), float(mode.t_end))

    def _sig(u: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, u))))

    raw = _sig((te - t0) / tau)
    raw0 = _sig((0.0 - t0) / tau)
    den = max(1e-9, 1.0 - raw0)
    return float(mode.dy_lat) * max(0.0, min(1.0, (raw - raw0) / den))


def _advance_mode(pose: np.ndarray, vel: np.ndarray, acc: np.ndarray, dt: float,
                  t: float, mode, params):
    """按**对方运动模态**推进一步（§3.2 的生成器 m）。

    keep（`is_static_hypothesis()`）必须走 `_advance`，参数完全一致——这是
    `M = degenerate` 能与改造前逐值相等的前提，不能在这里引入任何数值差异。
    其余模态：纵向按常量加速度、偏航按 dyaw 旋转、横向按 sigmoid 位移叠加。
    """
    ap = bool(params.get("accel_prediction", True))
    sat = float(params.get("accel_sat_mps2", 3.0))
    ap_h = float(params.get("accel_prediction_horizon_s", 0.5))
    if mode is None or mode.is_static_hypothesis():
        return _advance(pose, vel, acc, dt, ap and float(t) <= ap_h, sat)

    p = np.array(pose, dtype=np.float64).copy()
    v = np.asarray(vel, dtype=np.float64).copy()
    dt = float(dt)
    t = float(t)
    active = (t + 1e-9 >= float(mode.t_start)) and (t <= float(mode.t_end) + 1e-9)

    if active and abs(float(mode.dyaw)) > 1e-12:
        th = float(mode.dyaw) * dt
        c, s = math.cos(th), math.sin(th)
        R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
        p[:3, :3] = R @ p[:3, :3]
        v = R @ v

    # 对方自身"左向" = 局部 x 轴（见模块说明：maneuver_envelope 叫左向，
    # phase_zones._ground_right 把同一根轴叫右向，是同一个向量）
    left = p[:3, 0].copy()
    left[1] = 0.0
    nl = float(np.linalg.norm(left))
    left = left / nl if nl > 1e-9 else np.array([1.0, 0.0, 0.0])

    spd = float(np.linalg.norm(v))
    if spd > 1e-6:
        h = v / spd
        a_long = float(mode.acc_long) if active else 0.0
        spd = max(0.0, spd + a_long * dt)
        v = h * spd
    p[:3, 3] += v * dt
    if abs(float(mode.dy_lat)) > 1e-12:
        p[:3, 3] += left * (_mode_lat_offset(t + dt, mode) - _mode_lat_offset(t, mode))
    return p, v


def _advance_other(pb, vb, ab, dt, t, mode, params):
    """推进"对方"一步；mode=None 时与旧行为逐值一致（供回归路径复用同一段循环）。"""
    return _advance_mode(pb, vb, ab, dt, t, mode, params)


def _predict_contact_one(pa, va, aa, dims_a, pb, vb, ab, dims_b, params,
                         mode=None) -> Tuple[Optional[float], float]:
    """单个模态下两物体最早接触时间与最近中心距（mode=None 即旧的单一匀速推演）。"""
    pa = np.array(pa, dtype=np.float64).copy()
    pb = np.array(pb, dtype=np.float64).copy()
    va = np.asarray(va, dtype=np.float64).copy()
    vb = np.asarray(vb, dtype=np.float64).copy()
    aa = np.asarray(aa, dtype=np.float64)
    ab = np.asarray(ab, dtype=np.float64)
    t = 0.0
    min_d = float(np.linalg.norm(pa[:3, 3] - pb[:3, 3]))
    dt = float(params["dt_pred_s"])
    horizon = float(params["horizon_s"])
    ap = bool(params.get("accel_prediction", True))
    sat = float(params.get("accel_sat_mps2", 3.0))
    ap_h = float(params.get("accel_prediction_horizon_s", 0.5))
    while t <= horizon:
        d = float(np.linalg.norm(pa[:3, 3] - pb[:3, 3]))
        min_d = min(min_d, d)
        if _contact_pred(pa, dims_a, pb, dims_b):
            return t, min_d
        # 加速度是瞬态的：只在短时域内沿用，之后按匀速外推
        ap_eff = ap and t <= ap_h
        pa, va = _advance(pa, va, aa, dt, ap_eff, sat)
        pb, vb = _advance_other(pb, vb, ab, dt, t, mode, params)
        t += dt
    return None, min_d


def _predict_contact(pa, va, aa, dims_a, pb, vb, ab, dims_b, params,
                     modes=None) -> Tuple[Optional[float], float]:
    """多个模态下两物体最早接触时间与最近中心距。

    `modes=None` 走旧的单一匀速推演（逐值不变）。给定模态集时返回**跨模态的最早
    接触时间**与最小中心距（保守聚合）；概率上的聚合在 `avoid_solver.solve_pair`
    里按 §3.2 的三条公式做，不在这里。
    """
    if modes is None:
        return _predict_contact_one(pa, va, aa, dims_a, pb, vb, ab, dims_b, params, None)
    best_t: Optional[float] = None
    best_d = float("inf")
    for m in modes:
        t, d = _predict_contact_one(pa, va, aa, dims_a, pb, vb, ab, dims_b, params, m)
        best_d = min(best_d, d)
        if t is not None and (best_t is None or t < best_t):
            best_t = t
    return best_t, best_d


def _brake_contact_time_one(pa, va, aa, dims_a, pb, vb, ab, dims_b, a, params,
                            mode=None) -> Optional[float]:
    """单个模态下主车以 a 制动后的最早接触时间（mode=None 即旧的单一匀速推演）。

    a=0 表示"不干预"，此时主车也按二阶自然运动推进（与 `_predict_contact` 完全一致），
    保证 `min_required_deceleration` 的"无需制动"判据与"预测会撞"判据严格自洽。
    `use_brake_buildup=False`（或 j≤0）时退化为"反应后瞬时达到恒定减速度"的旧模型。
    无接触返回 None。
    """
    pa = np.array(pa, dtype=np.float64).copy()
    pb = np.array(pb, dtype=np.float64).copy()
    v = np.asarray(va, dtype=np.float64).copy()
    vb = np.asarray(vb, dtype=np.float64).copy()
    aa = np.asarray(aa, dtype=np.float64)
    ab = np.asarray(ab, dtype=np.float64)
    t = 0.0
    dt = float(params["dt_pred_s"])
    horizon = float(params["horizon_s"])
    t_r = float(params["t_reaction_s"])
    ap = bool(params.get("accel_prediction", True))
    sat = float(params.get("accel_sat_mps2", 3.0))
    ap_h = float(params.get("accel_prediction_horizon_s", 0.5))
    # 制动建立过程：加加速度 j（m/s³）；开关关闭或 j≤0 即退化为瞬时阶跃
    _accurate = bool(params.get("use_brake_buildup", True))
    j = float(params.get("brake_buildup_jerk_mps3", 20.0)) if _accurate else 0.0
    while t <= horizon:
        if _contact_pred(pa, dims_a, pb, dims_b):
            return t
        if a > 0.0 and t >= t_r:
            speed = float(np.linalg.norm(v))
            if speed > 1e-6:
                h = v / speed
                tau = t - t_r + 0.5 * dt          # 本步中点的建立时间
                a_now = a if j <= 1e-9 else min(a, j * tau)
                speed_n = max(0.0, speed - a_now * dt)
                # 开关打开时用梯形积分（本步走过的距离与解析制动剖面一致）；
                # 关闭时保留"按减速后速度推进"的旧写法，保证开关全关 == 旧模型。
                step = (0.5 * (speed + speed_n) * dt) if _accurate else (speed_n * dt)
                v = h * speed_n
                pa[:3, 3] += h * step
            else:
                pa[:3, 3] += v * dt
        else:
            pa, v = _advance(pa, v, aa, dt, ap and t <= ap_h, sat)
        pb, vb = _advance_other(pb, vb, ab, dt, t, mode, params)
        t += dt
    return None


def _brake_contact_time(pa, va, aa, dims_a, pb, vb, ab, dims_b, a, params,
                        modes=None) -> Optional[float]:
    """主车以 a 制动后，跨模态的最早接触时间（modes=None 即旧的单一匀速推演）。"""
    if modes is None:
        return _brake_contact_time_one(pa, va, aa, dims_a, pb, vb, ab, dims_b, a, params, None)
    best: Optional[float] = None
    for m in modes:
        t = _brake_contact_time_one(pa, va, aa, dims_a, pb, vb, ab, dims_b, a, params, m)
        if t is not None and (best is None or t < best):
            best = t
    return best


def _contact_with_braking(pa, va, aa, dims_a, pb, vb, ab, dims_b, a, params) -> bool:
    """兼容接口：主车以减速度 a 制动后，预测时域内是否仍会接触。"""
    return _brake_contact_time(pa, va, aa, dims_a, pb, vb, ab, dims_b, a, params) is not None


def _deceleration_closed_form_1d(gap: float, v_rel: float, t_r: float,
                                 jerk: float = 0.0) -> Optional[float]:
    """一维闭合场景（对向/追尾，B 匀速或静止，转化为 B 的参考系）的**解析上界**。

    设有效接触间隙 `gap`（已扣掉两车半长：OBB 相切时的中心距），相对速度 v_rel。
    反应时间 t_r 内相对速度不变，剩余间隙 d = gap - v_rel·t_r；之后要以恒定减速度 a 在
    相撞前把相对速度降到 0，最小 a 满足：

        v_rel² = 2·a·d   ⟹   a* = v_rel² / (2d)  =  v_rel² / (2·(gap - v_rel·t_r))

    这是"恒定减速度刹停"的标准运动学闭式（RSS / ISO 15623 制动判据的连续版本）。
    它是"brake-to-stop（把相对速度降到 0）"的**解析上界**：数值解 `min_required_deceleration`
    只需在预测时域 H 内避免接触（不必完全刹停），因此当 H 不足以完全刹停时，闭式 ≥ 数值解。
    d ≤ 0 表示反应期内就已接触（a* = ∞）；一般二阶加速度 / 横穿情形无闭式解。

    jerk > 0 时把制动建立过程算进去：建立段（减速度按 j 线性升到 a）多走 v·a/(2j)，
    于是 d = v²/(2a) + v·a/(2j)，解出 a 的二次式；这里省略了 a³/(24j²) 这一项
    （量级 ≲ 0.05 m，对 a 的影响 <1%），所以它是**近似闭式**，精确解仍以二分为准。
    jerk ≤ 0 退化为瞬时阶跃的经典解。
    """
    d = float(gap) - float(v_rel) * float(t_r)
    if d <= 1e-9:
        return None if v_rel <= 1e-9 else float("inf")
    if float(v_rel) <= 1e-9:
        return 0.0
    v = float(v_rel)
    j = float(jerk)
    if j <= 1e-9:
        return v * v / (2.0 * d)
    # d = v²/(2a) + v·a/(2j)（建立段吃掉的额外距离）⟹ v·a² - 2·d·j·a + v²·j = 0
    disc = d * d * j * j - v ** 3 * j
    if disc < 0.0:
        return float("inf")      # 建立段太长，剩余距离不够，任何减速度都刹不住
    return (d * j - math.sqrt(disc)) / v


def min_required_deceleration(pa, va, aa, dims_a, pb, vb, ab, dims_b, params) -> float:
    """最小避免接触的纵向减速度 a*（对 a 的**二分精确解**）。

    判据 `P(a)` = "主车反应 t_r 后以恒定减速度 a 制动，预测时域内不再接触"。
    对一维闭合（对向/追尾）P 关于 a 单调（减速度越大越早停），故二分收敛到阈值 a*；
    a* = 0 表示无需干预，a* = ∞ 表示直到能力上限仍不可避免（ICS）。
    解析参考值见 `_deceleration_closed_form_1d`；一般情形（二阶加速度/横穿）用二分。

    .. deprecated:: v2
        新路径（`legacy_mode=False`）不再用它决定 zone：能力判定改由
        `avoid_solver.solve_pair` 在模态分布上做阈值判定（§8.5 禁止在模态循环里二分）。
        本函数保留为**旧路径实现**与"精确 a*"的证据来源，不转调 solve_pair ——
        两者互为证据来源，转调会成环，也会改变 legacy 路径的数值（T1 回归线）。
    """
    cap_brake = float(params["cap_brake_mps2"])
    if not _contact_with_braking(pa, va, aa, dims_a, pb, vb, ab, dims_b, 0.0, params):
        return 0.0

    def _long_contact(a):
        """长时域复检：主车停住后，对方是否仍会撞上来。"""
        if not (bool(params.get("use_brake_buildup", True))
                and bool(params.get("stop_collision_check", True))):
            return False
        p2 = dict(params)
        p2["horizon_s"] = max(float(p2.get("horizon_s", 4.0)),
                              float(p2.get("stop_horizon_s", 8.0)))
        return _contact_with_braking(pa, va, aa, dims_a, pb, vb, ab, dims_b, a, p2)

    if _contact_with_braking(pa, va, aa, dims_a, pb, vb, ab, dims_b, cap_brake, params):
        # 边界容差：cap 差一点点、cap×(1+tol) 已能避免 → 判 danger（用满能力可避免），
        # 避免“判据 occurrence、全制动 rollout 却避开”的自相矛盾。只在制动建立过程开启时生效，
        # 保证 use_brake_buildup=False 的回归与旧实现逐值一致。
        if (bool(params.get("use_brake_buildup", True))
                and bool(params.get("boundary_tolerance", True))):
            _tol = float(params.get("boundary_tolerance_ratio", 0.05))
            if not _contact_with_braking(pa, va, aa, dims_a, pb, vb, ab, dims_b,
                                         cap_brake * (1.0 + _tol), params):
                return float("inf") if _long_contact(cap_brake * (1.0 + _tol)) else cap_brake
        return float("inf")
    lo, hi = 0.0, cap_brake    # 不变式：P(lo)=仍接触，P(hi)=已避免
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if _contact_with_braking(pa, va, aa, dims_a, pb, vb, ab, dims_b, mid, params):
            lo = mid
        else:
            hi = mid
    # 短时域“已避免”但长时域“停住后仍被撞” → 纯制动不可解
    if _long_contact(hi):
        return float("inf")
    return hi


def _lateral_clearance(dims_a, dims_b, params) -> float:
    """转向避让所需的最小横向位移（OBB 感知，而非固定一个车道宽）。

    要避免接触，主车需横向移动"两车半**宽**之和 + 安全余量"（从完全重叠到刚好错开）。
    仓库尺寸约定为 [W, H, L]，宽度是 dims[0]；若调用方显式传 [L, W, H]，
    通过 `dims_format="lwh"` 归一化。
    """
    try:
        da = _canon_dims(dims_a, params.get("dims_format", "auto"))
        db = _canon_dims(dims_b, params.get("dims_format", "auto"))
        wa, wb = float(da[0]), float(db[0])
        margin = float(params["d_near_miss_m"]) * 0.5   # 半侧安全余量
        return 0.5 * (wa + wb) + margin
    except Exception:  # noqa: BLE001
        return float(params["lane_width_m"])


def _a_lat_required(ttc: float, t_reaction: float, clearance: float,
                    params: Optional[Dict[str, Any]] = None) -> float:
    """在 (TTC - t_r) 内完成 `clearance` 横移所需的最小**峰值**横向加速度。

    三种剖面（`lateral_profile`）：
      - const_accel：x = ½at²，a = 2W/T²（旧实现；等价于阶跃恒加速度，最乐观）；
      - smoothstep：x = W(3u²-2u³)，峰值 a = 6W/T²（C¹ 转向，速度/加速度连续）；
      - ramped：横向加速度按 `max_lat_jerk_mps3` 从 0 建立，数值求最小峰值 a。
    真实转向更接近 ramped/smoothstep；const_accel 仅用于与旧结果回归对比。
    """
    t_avail = float(ttc) - float(t_reaction)
    if t_avail <= 0.05:
        return float("inf")
    w = max(0.0, float(clearance))
    profile = str((params or {}).get("lateral_profile", "const_accel")).lower()
    if profile == "smoothstep":
        return 6.0 * w / (t_avail * t_avail)
    if profile == "ramped":
        j = max(1e-3, float((params or {}).get("max_lat_jerk_mps3", 12.0)))
        # 峰值 a 从 0 以 j 建立；t1=a/j 为建立结束时刻。若 t1>=T，则只有建立段。
        def _dist(a: float) -> float:
            t1 = a / j
            if t1 >= t_avail:
                return a ** 3 / (6.0 * j * j)
            v1 = 0.5 * a * a / j
            return a ** 3 / (6.0 * j * j) + v1 * (t_avail - t1) + 0.5 * a * (t_avail - t1) ** 2
        lo, hi = 0.0, max(1.0, j * t_avail)
        # 建立段能走的最大距离：a=jT 时 W=j²T³/6
        if _dist(hi) < w:
            return float("inf")
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _dist(mid) < w:
                lo = mid
            else:
                hi = mid
        return float(hi)
    return 2.0 * w / (t_avail * t_avail)


def _geometry(va, vb) -> str:
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    if na < 0.3 or nb < 0.3:
        return "stationary"
    cos = float(np.clip(np.dot(va / na, vb / nb), -1.0, 1.0))
    ang = math.degrees(math.acos(cos))
    if ang >= 135.0:
        return "head-on"
    if ang >= 45.0:
        return "side"
    return "rear"


def _severity(delta_v: float, geometry: str, vru: bool, params) -> str:
    dv = float(delta_v)
    if vru:
        dv *= 1.6
    if geometry == "head-on":
        dv *= 1.2
    if dv >= float(params["severity_delta_v_high"]):
        return "high"
    if dv >= float(params["severity_delta_v_med"]):
        return "medium"
    return "low"


def _risk_level(zone: str, severity: str) -> str:
    if zone == ZONE_OCCURRENCE and severity == "high":
        return "critical"
    if zone == ZONE_OCCURRENCE:
        return "severe"
    if zone == ZONE_DANGER:
        return "high"
    if zone == ZONE_WARNING:
        return "elevated"
    if zone == ZONE_IMPACT:
        return "critical"
    return "low"


# --------------------------------------------------------------------------- 主入口
def _prepare_params(params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """合并默认参数，给出场景级能力上限（逐对判定时再按主车尺寸细分）。"""
    p = dict(PHASE_PARAMS_DEFAULT)
    if params is not None:
        # 路面条件 → 附着系数：只在调用方没有显式给 mu 时生效
        rc = params.get("road_condition")
        if rc is not None and params.get("mu") is None:
            _mu = ROAD_CONDITION_MU.get(str(rc).lower())
            if _mu is not None:
                p["mu"] = float(_mu)
        for k, v in params.items():
            if v is not None:
                p[k] = v
    return _pair_params(p, None)


def compute_phase_timeline(tm, actor: int, others: List[int], frames: List[int], fps: float,
                           params: Optional[Dict[str, Any]] = None,
                           occlusion: Optional[Dict[int, int]] = None,
                           collision_frames: Optional[List[int]] = None) -> Dict[str, Any]:
    """计算反应主体(actor)相对其它参与者(others)的逐帧多因素相态时程。

    Args:
        collision_frames: 撞击帧列表（生成器已知的接触时刻，可多个，用于连环事故）。
    """
    params = _prepare_params(params)

    others = [int(o) for o in others if int(o) != int(actor)]
    if hasattr(tm, "prewarm_collision_shapes"):
        try:
            tm.prewarm_collision_shapes([int(actor)] + others)
        except Exception:  # noqa: BLE001
            pass
    occlusion, occ_onset = _parse_occlusion(occlusion, frames)
    cfrs = sorted({int(c) for c in (collision_frames or []) if c is not None})
    post = int(params["post_impact_frames"])

    dims_actor = _dims(tm, int(actor))
    params = _pair_params(params, dims_actor)      # 区域半径/单车主车判定按主车能力
    _, vel_actor, acc_actor = _motion_series(tm, int(actor), frames, fps)
    mot = {int(o): _motion_series(tm, int(o), frames, fps) for o in others}
    dims = {int(o): _dims(tm, int(o)) for o in others}
    cls = {int(o): _class_of(dims[o]) for o in others}

    timeline: List[Dict[str, Any]] = []
    for f in frames:
        pa = tm.get_track_pose(int(actor), int(f))
        if pa is None:
            timeline.append({"frame": int(f), "zone": ZONE_NA, "factors": None,
                             "advice": _ZONE_ADVICE[ZONE_NA], "advice_level": -1})
            continue
        pa = np.asarray(pa, dtype=np.float64)
        va = vel_actor.get(int(f), np.zeros(3, dtype=np.float64))
        aa = acc_actor.get(int(f), np.zeros(3, dtype=np.float64))
        v_abs = float(np.linalg.norm(va))
        rw0, rd0 = _envelope_radii(v_abs, params)   # 无配对/撞击帧兜底：用主车绝对车速

        if cfrs and any(c <= int(f) <= c + post for c in cfrs):
            timeline.append(_impact_entry(f, va, aa, rw0, rd0))
            continue
        if cfrs and int(f) > max(cfrs) + post:
            timeline.append(_concluded_entry(f, va, aa, rw0, rd0))
            continue

        # 无其它参与者 → 单参与者急刹（hard-brake 类）：按主车自身制动强度给相态
        if not others:
            timeline.append(_single_vehicle_entry(f, va, aa, params, rw0, rd0))
            continue

        _pri = _learned_priors(tm, int(f), [int(actor)] + [int(o) for o in others], params)
        best = _best_of_others(tm, int(actor), pa, va, aa, dims_actor, others, mot, dims, cls, params,
                               occlusion, int(f), occ_onset=occ_onset, fps=float(fps),
                               priors=_pri)
        # 区域半径用"闭合速度"（实际接近速度），而不是主车绝对车速——否则会大得离谱
        _fac = best.get("factors") or {}
        _vc = float(_fac.get("closing_speed_mps") if _fac.get("closing_speed_mps") is not None
                    else (_fac.get("relative_speed_mps") or v_abs))
        env = None
        if bool(params.get("use_maneuver_envelope", True)) and best.get("other") is not None:
            _other = int(best["other"])
            _po = tm.get_track_pose(_other, int(f))
            if _po is not None:
                env = _maneuver_envelope_fields(
                    pa, va, dims_actor, _po,
                    mot[_other][1].get(int(f), np.zeros(3, dtype=np.float64)),
                    dims[_other], cls[_other], params)
        if env is not None:
            rw, rd = env["r_warning_m"], env["r_danger_m"]
        else:
            rw, rd = _envelope_radii(_vc, params)
        advice = _ZONE_ADVICE.get(best["zone"], _ZONE_ADVICE[ZONE_NA])
        if not bool(params.get("legacy_mode", True)):
            advice = _ZONE_ADVICE_V2.get(best["zone"], advice)
        timeline.append({
            "frame": int(f), "zone": best["zone"],
            "factors": best.get("factors"),
            "other": best.get("other"),
            "binding": best.get("binding"),
            "risk_level": best.get("risk_level"),
            "risk_score": best.get("risk_score"),
            "decision": best.get("decision"),
            "envelope": env,
            "r_warning_m": rw, "r_danger_m": rd,
            "advice": advice, "advice_level": int(advice.get("level", -1)),
            **({"confidence": float(best.get("confidence", 1.0)),
                "n_phantoms": int(best.get("n_phantoms", 0)),
                "t_occluded": best.get("t_occluded")}
               if best.get("binding") == "occluded_latent" else {}),
        })

    return _finish_timeline(actor, others, frames, fps, params, timeline)


def _envelope_radii(v, params):
    """主车"制动能力包络"的两个半径（用于空间可视化）。

    用**闭合速度**（两车实际接近速度）而非主车绝对车速：追尾时闭合速度可能只有 5m/s，
    而主车绝对车速 20m/s 会把环画成 80m、铺满整个场景。

    r_danger = v·t_r + v²/(2·cap_brake)：紧急制动刚好能停住的最远距离（危险区外边界）；
    r_warning = v·t_r + v²/(2·a_comfort)：舒适制动刚好能停住（预警区外边界）。
    半径按 max_region_radius_m 封顶，避免高速对向/远距离时环覆盖整个画面。
    """
    v = max(0.0, float(v))
    t_r = float(params["t_reaction_s"])
    a_comf = float(params["a_comfort_mps2"])
    cap_brake = float(params["cap_brake_mps2"])
    r_warn = v * t_r + v * v / (2.0 * a_comf)
    r_dang = v * t_r + v * v / (2.0 * cap_brake)
    rmax = float(params.get("max_region_radius_m", 40.0))
    return round(min(r_warn, rmax), 2), round(min(r_dang, rmax), 2)


def _pose_heading(pose) -> float:
    """位姿的前向航向角（世界 XZ 平面；本仓库前进方向是局部 z 轴）。"""
    m = np.asarray(pose, dtype=np.float64)
    return math.atan2(float(m[0, 2]), float(m[2, 2]))


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _canon_for_env(dims, params):
    fmt = params.get("dims_format", "auto") if isinstance(params, dict) else "auto"
    return _canon_dims(dims, fmt)


def _maneuver_envelope_fields(pa, va, dims_a, pb, vb, dims_b, class_b, params,
                              n_rays=None):
    """把一对状态转成机动合成包络（MCE）的可序列化字段。

    主车坐标系：前向 = pa 的局部 z 轴，左向 = pa 的局部 x 轴。
    返回 None 表示未启用/依赖缺失/位姿退化。
    """
    if _me is None or not bool(params.get("use_maneuver_envelope", True)):
        return None
    try:
        pa = np.asarray(pa, dtype=np.float64)
        pb = np.asarray(pb, dtype=np.float64)
        fwd = pa[:3, 2].copy()
        lat = pa[:3, 0].copy()
        fwd[1] = 0.0
        lat[1] = 0.0
        nf, nl = float(np.linalg.norm(fwd)), float(np.linalg.norm(lat))
        if nf < 1e-9 or nl < 1e-9:
            return None
        fwd /= nf
        lat /= nl
        rel = pb[:3, 3] - pa[:3, 3]
        s = float(np.dot(rel, fwd))
        y = float(np.dot(rel, lat))
        w = np.asarray(vb, dtype=np.float64) - np.asarray(va, dtype=np.float64)
        ws = float(np.dot(w, fwd))
        wy = float(np.dot(w, lat))
        v_ego = max(0.0, float(np.dot(np.asarray(va, dtype=np.float64), fwd)))
        dpsi = _wrap_angle(_pose_heading(pb) - _pose_heading(pa))
        g = _me.pair_geometry(_canon_for_env(dims_a, params),
                              _canon_for_env(dims_b, params), dpsi)
        p = _me.EnvelopeParams.from_phase_params(params)
        p.clearance_mode = str(params.get("envelope_clearance_mode", "remaining"))
        p.max_radius_m = float(params.get("max_region_radius_m", 40.0))
        env = _me.maneuver_envelope(s, y, ws, wy, g, p, v_ego=v_ego,
                                    n_rays=int(n_rays or params.get("envelope_rays", 48)))
        out = {
            "model": "maneuver",
            "clearance_mode": p.clearance_mode,
            "ego_frame": {"s_m": round(s, 4), "y_m": round(y, 4),
                          "ws_mps": round(ws, 4), "wy_mps": round(wy, 4)},
            "current": env["current"],
            "zone_from_tier": {
                0: ZONE_SAFE, 1: ZONE_WARNING, 2: ZONE_DANGER, 3: ZONE_OCCURRENCE,
            }.get(int(env["current"]["tier"]), ZONE_NA),
            "geometry": env["geometry"],
        }
        for lvl, key in ((1, "warning"), (2, "danger")):
            pts = np.asarray(env["contour_%d" % lvl], dtype=np.float64)
            out[key] = {
                "polygon_ego": [[round(float(x), 3), round(float(z), 3)] for x, z in pts],
                "polygon_world": [
                    [round(float((pa[:3, 3] + fwd * x + lat * z)[0]), 3),
                     round(float((pa[:3, 3] + fwd * x + lat * z)[2]), 3)]
                    for x, z in pts
                ],
                "ellipse": env["ellipse_%d" % lvl],
                "binding": env["binding_%d" % lvl],
            }
        try:
            phi = math.atan2(y, s) if abs(s) > 1e-9 or abs(y) > 1e-9 else 0.0
            rw, _ = _me._radius_boundary(phi, 1, g, p, ws, wy, v_ego, p.max_radius_m)
            rd, _ = _me._radius_boundary(phi, 2, g, p, ws, wy, v_ego, p.max_radius_m)
            out["los_angle_rad"] = round(float(phi), 4)
        except Exception:  # noqa: BLE001
            rw, rd = _envelope_radii(0.0, params)
        out["r_warning_m"] = round(float(rw), 3)
        out["r_danger_m"] = round(float(rd), 3)
        return out
    except Exception:  # noqa: BLE001
        if _ENV_DEBUG_RAISE:
            raise
        return None


def _impact_entry(f, va, aa, rw, rd):
    return {"frame": int(f), "zone": ZONE_IMPACT, "factors": None, "other": None,
            "binding": "impact", "risk_level": "critical",
            "r_warning_m": rw, "r_danger_m": rd,
            "advice": _ZONE_ADVICE[ZONE_IMPACT], "advice_level": 4}


def _concluded_entry(f, va, aa, rw, rd):
    return {"frame": int(f), "zone": ZONE_SAFE, "factors": None, "other": None,
            "binding": None, "risk_level": "low",
            "r_warning_m": rw, "r_danger_m": rd,
            "advice": _ZONE_ADVICE[ZONE_SAFE], "advice_level": 0, "event_concluded": True}


def _single_vehicle_entry(f, va, aa, params, rw, rd):
    """单参与者（急刹）：把主车自身的制动强度映射成相态（对后车构成追尾风险）。"""
    spd = float(np.linalg.norm(va))
    decel = 0.0
    if spd > 1e-3:
        h = np.asarray(va) / spd
        decel = max(0.0, -float(np.dot(np.asarray(aa), h)))
    cap_brake = float(params["cap_brake_mps2"])
    a_comf = float(params["a_comfort_mps2"])
    if decel > cap_brake:
        zone = ZONE_DANGER
    elif decel > a_comf:
        zone = ZONE_WARNING
    else:
        zone = ZONE_SAFE
    return {"frame": int(f), "zone": zone,
            "factors": {"self_decel_mps2": round(decel, 3), "cap_brake_mps2": round(cap_brake, 3)},
            "other": None, "binding": "self_brake", "risk_level": _risk_level(zone, "low"),
            "r_warning_m": rw, "r_danger_m": rd,
            "advice": _ZONE_ADVICE[zone], "advice_level": _ZONE_ADVICE[zone]["level"]}


# 风险标量：紧急度(区域) × 严重度(Δv·几何·VRU)，0~1 单调递增（可解释、可比较）
_ZONE_URGENCY = {ZONE_SAFE: 0.0, ZONE_OCCLUDED: 0.0, ZONE_NA: 0.0,
                 ZONE_WARNING: 0.33, ZONE_DANGER: 0.67, ZONE_OCCURRENCE: 0.9, ZONE_IMPACT: 1.0}
_SEV_WEIGHT = {"low": 0.6, "medium": 0.8, "high": 1.0}


def _risk_score(zone, severity):
    """标量风险指数 = 紧急度(区域) × 严重度权重，0~1。"""
    urg = _ZONE_URGENCY.get(zone, 0.0)
    sev = _SEV_WEIGHT.get(severity, 0.8)
    return round(urg * sev, 3)


def _mk(zone, binding, factors, decision, sev):
    return {"zone": zone, "binding": binding, "factors": factors,
            "risk_level": _risk_level(zone, sev),
            "risk_score": _risk_score(zone, sev),
            "decision": decision}


def _combo_tier(pa, va, aa, dims_a, pb, vb, ab, dims_b, params, clearance, cap_brake,
                a_comf, a_lat_comf, t_r, modes=None, fracs=None):
    """扫描"一边制动一边转向"的纵向用量，返回 (档位, 说明)。

    对每个纵向用量 a_x：用带建立过程的制动重算最早接触时间 T(a_x)；纯制动就已避免接触时
    横向需求为 0，否则 a_y = 2·W_clr/(T - t_r)²。只要 (|a_x|/b_x)^p + (|a_y|/b_y)^p ≤ 1
    （b_x/b_y 为当前能力包络半轴，p=2 即椭圆），这一对就是可行的组合机动。档位：存在"纵向≤日常水平且横向≤日常水平"的可行组合 → 1；
    存在任意可行组合 → 2；都不行 → 3。

    `modes` 透传给 `_brake_contact_time`：给定模态集时按该模态推演对方（I2 的逐模态组合档）。
    """
    if not bool(params.get("use_friction_ellipse", True)) \
            or not bool(params.get("use_combo_maneuver", True)):
        return 3, None
    if params.get("combo_search", "interval") == "interval" and fracs is None:
        from dggt.studio.backend import combo_intervals as ci
        sections = ci.contact_sections(pa, va, aa, _canon_dims(dims_a), pb, vb, ab,
                                       _canon_dims(dims_b), params, cap_brake, modes,
                                       _advance, _advance_other)
        def verify(a):
            return _brake_contact_time(pa, va, aa, dims_a, pb, vb, ab, dims_b,
                                       a, params, modes=modes)
        return ci.optimum(sections, cap_brake, params, clearance, a_comf, a_lat_comf,
                          t_r, _a_lat_required, _ellipse_ok, verify)
    best = None
    for frac in (fracs or COMBO_BRAKE_FRACS):
        a_x = float(frac) * float(cap_brake)
        if a_x <= 1e-6:
            continue
        T = _brake_contact_time(pa, va, aa, dims_a, pb, vb, ab, dims_b, a_x, params,
                                modes=modes)
        if T is None:
            a_y = 0.0                       # 纯制动即可避免，不需要横向
        else:
            a_y = _a_lat_required(T, t_r, clearance, params)
            if a_y == float("inf"):
                continue
        if not _ellipse_ok(a_x, a_y, params):
            continue
        lvl = 1 if (a_x <= a_comf and a_y <= a_lat_comf) else 2
        key = (lvl, a_x + a_y)
        if best is None or key < best["_key"]:
            best = {"_key": key, "level": lvl, "a_x_mps2": round(a_x, 3),
                    "a_lat_mps2": round(a_y, 3), "feasible": True,
                    "t_contact_s": None if T is None else round(float(T), 3)}
    if best is None:
        return 3, None
    best.pop("_key", None)
    return int(best["level"]), best


def _analyze_pair_legacy(pa, va, aa, dims_a, pb, vb, ab, dims_b, class_b, params, shapes=None):
    """单对参与者的多因素相态判定（**改造前的判定内核**，逐帧可追溯单元）。

    返回 {zone, binding, factors, risk_level, risk_score, decision}。
    `decision` 是**决策链路**：记录每个因素的取值、能力档位、以及得出该区域的规则，
    让每一条区域判定都可被追溯、可被评审（论文里"为什么是这个区域"的直接证据）。

    本函数保留为 `analyze_pair(..., legacy_mode=True)` 的实现，也是 v2 的**证据来源**：
    v2 的 `decision` 仍然带上这里的 a_brake/a_lat/三档位，只是不再由它们决定 zone。
    不要再往里加新逻辑——v2 走 `_analyze_pair_v2`。
    """
    params = _pair_params(params, dims_a)        # 逐对能力：按主车尺寸分档 + 摩擦圆
    dims_a = _canon_dims(dims_a, params.get("dims_format", "auto"))
    dims_b = _canon_dims(dims_b, params.get("dims_format", "auto"))
    t_r = float(params["t_reaction_s"])
    a_comf = float(params["a_comfort_mps2"])
    a_lat_comf = float(params["a_lat_comfort_mps2"])
    cap_brake = float(params["cap_brake_mps2"])
    cap_lat = float(params["cap_lat_mps2"])
    vru = (class_b == "pedestrian")
    margin = float(params["d_near_miss_m"]) + (float(params["vru_margin_m"]) if vru else 0.0)

    rel_spd = float(np.linalg.norm(va - vb))
    closing_spd = _closing_speed(pa, pb, va, vb)
    geo = _geometry(va, vb)
    sev = _severity(rel_spd, geo, vru, params)

    def fac(kin, thw=None):
        return _factors(kin, rel_spd, closing_spd, va, vb, vru, params, thw=thw)

    # 只有"当前帧是否已经接触"用逐物体 2.5D 碰撞体精确判定；
    # 预测阶段的 TTC/预警仍用 OBB（快，且保守）。这样既消掉 OBB 四角误报的
    # "假撞击"，又不会让每个外推步都跑多边形 SAT。
    if shapes is not None and shapes[0] is not None and shapes[1] is not None:
        with collision_context(shapes[0], shapes[1]):
            contact_now = _contact(pa, dims_a, pb, dims_b)
    else:
        contact_now = _contact(pa, dims_a, pb, dims_b)
    if contact_now:
        return _mk(ZONE_IMPACT, "impact", fac(None),
                   {"rule": "两物体碰撞体已接触（逐物体 footprint 判定）"}, sev)

    ttc, min_d = _predict_contact(pa, va, aa, dims_a, pb, vb, ab, dims_b, params)
    if ttc is None:
        ang = _heading_angle(va, vb)
        if ang < 45.0:
            thw = _time_headway(pa, va, pb)
            if thw is None:
                thw = _time_headway(pb, vb, pa)
            if thw is not None:
                if thw < float(params["thw_danger_s"]):
                    return _mk(ZONE_DANGER, "headway", fac(None, thw),
                               {"rule": "同向贴车：THW=%.2fs < thw_danger=%.1f → 危险阶段" % (thw, params["thw_danger_s"]),
                                "thw_s": round(thw, 3), "heading_angle_deg": round(ang, 1)}, sev)
                if thw < float(params["thw_warning_s"]):
                    return _mk(ZONE_WARNING, "headway", fac(None, thw),
                               {"rule": "同向贴车：THW=%.2fs < thw_warning=%.1f → 预警阶段" % (thw, params["thw_warning_s"]),
                                "thw_s": round(thw, 3), "heading_angle_deg": round(ang, 1)}, sev)
        if min_d < margin and closing_spd > 0.5:
            return _mk(ZONE_WARNING, "near_miss", fac(None),
                       {"rule": "无接触但近距擦过：min_d=%.2fm < margin=%.2fm 且闭合=%.2fm/s → 预警阶段"
                                % (min_d, margin, closing_spd),
                        "min_d_m": round(min_d, 3), "closing_speed_mps": round(closing_spd, 3)}, sev)
        return _mk(ZONE_SAFE, None, fac(None),
                   {"rule": "无预测接触、时距足够、非近距 → 安全"}, sev)

    a_brake = min_required_deceleration(pa, va, aa, dims_a, pb, vb, ab, dims_b, params)
    clearance = _lateral_clearance(dims_a, dims_b, params)
    a_lat = _a_lat_required(ttc, t_r, clearance, params)
    bt = 0 if a_brake == 0.0 else (3 if a_brake > cap_brake else (1 if a_brake <= a_comf else 2))
    st = 3 if a_lat > cap_lat else (1 if a_lat <= a_lat_comf else 2)
    # 组合机动（一边制动一边转向）：只在单方向都不是舒适解时才需要评估
    ct, combo = 3, None
    if min(bt, st) >= 2:
        ct, combo = _combo_tier(pa, va, aa, dims_a, pb, vb, ab, dims_b, params,
                                clearance, cap_brake, a_comf, a_lat_comf, t_r)
    tier = max(1, min(bt, st, ct))
    zone = {1: ZONE_WARNING, 2: ZONE_DANGER, 3: ZONE_OCCURRENCE}[tier]
    binding = sorted([("brake", bt), ("steer", st), ("combo", ct)], key=lambda x: x[1])[0][0]
    if tier == 3:
        binding = "none"
    mb = (1.0 - float(a_brake) / cap_brake) if a_brake != float("inf") else None
    ml = (1.0 - float(a_lat) / cap_lat) if a_lat != float("inf") else None
    a_brake_s = "∞" if a_brake == float("inf") else "%.2f" % a_brake
    a_lat_s = "∞" if a_lat == float("inf") else "%.2f" % a_lat
    # 一维闭合（对向/追尾）的解析参考值（brake-to-stop 上界，已扣 OBB 半长）
    a_closed = None
    if geo in ("head-on", "rear"):
        gap = float(np.linalg.norm(np.asarray(pb[:3, 3]) - np.asarray(pa[:3, 3])))
        eff_gap = gap - 0.5 * (float(dims_a[2]) + float(dims_b[2]))
        _j = float(params.get("brake_buildup_jerk_mps3", 20.0)) \
            if bool(params.get("use_brake_buildup", True)) else 0.0
        a_closed = _deceleration_closed_form_1d(eff_gap, rel_spd, t_r, _j)
    decision = {
        "a_brake_mps2": None if a_brake == float("inf") else round(float(a_brake), 3),
        "a_lat_mps2": None if a_lat == float("inf") else round(float(a_lat), 3),
        "lateral_clearance_m": round(float(clearance), 3),
        "a_closed_form_mps2": None if (a_closed is None or a_closed == float("inf")) else round(float(a_closed), 3),
        "tier_brake": int(bt), "tier_steer": int(st), "tier_combo": int(ct), "tier": int(tier),
        "combo_maneuver": combo,
        "vehicle_cap_mps2": round(float(params["vehicle_cap_mps2"]), 2),
        "cap_brake_mps2": round(float(cap_brake), 2),
        "cap_lat_mps2": round(float(cap_lat), 2),
        "capability_model": str(params.get("capability_model", "ellipse")),
        "capability_p": round(float(params.get("capability_p", 2.0)), 3),
        "vehicle_lat_cap_mps2": (round(float(params["vehicle_lat_cap_mps2"]), 2)
                                 if params.get("vehicle_lat_cap_mps2") is not None else None),
        "a_comfort_eff_mps2": round(float(a_comf), 3),
        "a_lat_comfort_eff_mps2": round(float(a_lat_comf), 3),
        "mu_g_mps2": round(float(params["mu_g_mps2"]), 2),
        "friction_ellipse": bool(params.get("use_friction_ellipse", True)),
        "margin_brake": None if mb is None else round(float(mb), 3),
        "margin_lat": None if ml is None else round(float(ml), 3),
        "ttc_s": round(float(ttc), 3),
        "rule": "能力上限：制动档=%d(a_long=%s, 日常%.1f/上限%.1f/余量%s)，转向档=%d(a_lat=%s, 横移%.2fm, 日常%.1f/上限%.1f/余量%s)，组合档=%d(%s) → tier=%d → %s"
                % (bt, a_brake_s, a_comf, cap_brake, ("%.2f" % mb if mb is not None else "∞"),
                   st, a_lat_s, clearance, a_lat_comf, cap_lat, ("%.2f" % ml if ml is not None else "∞"),
                   ct, ("未评估" if combo is None else
                        ("可行 %.2f+%.2f" % (combo["a_x_mps2"], combo["a_lat_mps2"])
                         if combo.get("feasible") else "不可行")),
                   tier, zone),
    }
    return _mk(zone, binding, fac((a_brake, a_lat, ttc, clearance)), decision, sev)


# --------------------------------------------------------------------------- v2 机会约束分级
# R = (1-κ)·S(severity) 的分档（§3.2 连续风险等级）
_R_BANDS = ((0.75, "critical"), (0.55, "severe"), (0.35, "high"), (0.15, "elevated"))

# v2 的预警文案：低置信度预警时先降速、不要立即变道。
# 为什么不直接改 `_ZONE_ADVICE`：T1 要求 legacy_mode=True 时逐字段与基线一致，
# 而 advice 会原样出现在 timeline 里；改全局常量会让旧路径的文案也变。
_ZONE_ADVICE_V2 = dict(_ZONE_ADVICE)
_ZONE_ADVICE_V2[ZONE_WARNING] = {
    "action": "monitor_brake+confidence_aware", "level": 1,
    "text": "预警阶段：保持监测，准备以舒适减速度减速；低置信度时先降速、不要立即变道",
}


def _band_of_R(r: float) -> str:
    """R ∈ [0,1] 的分档（§3.2）。抽出成函数，方向性权重缩放后要重新分档。"""
    for thr, name in _R_BANDS:
        if float(r) >= thr:
            return name
    return "low"


def _risk_from_avoidability(kappa: float, severity: str) -> Tuple[float, str]:
    """连续风险等级 R = (1-κ)·S(E)，返回 (R, 等级)。

    本期只把 R 写进 `decision` 供对照，**不替换** `risk_level`：规格里 S(E) 来自
    I6 的碰撞能量模型，现在用旧的 Δv 严重度权重 S 只是垫片，直接拿它换掉对外可见的
    等级会让数值失去可比性（I6 一落地阈值就得重标）。
    """
    s = float(_SEV_WEIGHT.get(severity, 0.8))
    r = max(0.0, min(1.0, (1.0 - float(kappa)) * s))
    return r, _band_of_R(r)


def _modes_context(pa, pb, va, vb, params) -> Dict[str, Any]:
    """给模态先验提供语境。缺项一律留 None，由 mode_set 按中性先验处理（不猜）。"""
    rel = np.asarray(pb[:3, 3], dtype=np.float64) - np.asarray(pa[:3, 3], dtype=np.float64)
    lat_axis = np.asarray(pa, dtype=np.float64)[:3, 0].copy()
    lat_axis[1] = 0.0
    nl = float(np.linalg.norm(lat_axis))
    y = float(np.dot(rel, lat_axis / nl)) if nl > 1e-9 else 0.0
    return {
        "closure_speed": _closing_speed(pa, pb, va, vb),
        "lateral_gap_m": abs(y),
        # maneuver_envelope 把局部 +x 叫"左"，此处沿用同一约定
        "side_of_ego": "left" if y > 0.5 else ("right" if y < -0.5 else None),
        "same_direction": _heading_angle(va, vb) < 45.0,
        "at_intersection": bool(params.get("at_intersection", False)),
        "speed": float(np.linalg.norm(vb)),
        "lane_speed_limit_mps": params.get("lane_speed_limit_mps"),
        "lane_width_m": float(params.get("lane_width_m", 3.5)),
    }


def _mode_evidence(mot_o, f: int, pa, fps: float) -> Dict[str, Any]:
    """从**已观测轨迹**抽行为证据（02 的"行为证据 → 贝叶斯后验"那一支）。

    只用能量出来的量（不臆造感知）：
      * `lateral_m`：对方在自车横向轴上、朝自车方向的位移（切入为正、远离为负）；
      * `accel_sign`：速度变化符号（>0 加速 / <0 减速 / 0 近似匀速）；
      * `turn_signal`：航向角变化方向（打没打灯看不到，但"已经在转"是观测）。

    缺帧/缺速度时返回 `{}`，`mode_posterior` 会原样不动（T34）。
    """
    try:
        f = int(f); dt = 1.0 / max(1e-6, float(fps))
        if f - 1 not in mot_o[1] or f not in mot_o[1]:
            return {}
        v0 = np.asarray(mot_o[1][f - 1], dtype=np.float64)
        v1 = np.asarray(mot_o[1][f], dtype=np.float64)
        c0 = mot_o[0].get(f - 1); c1 = mot_o[0].get(f)
        if c0 is None or c1 is None:
            return {}
        pa = np.asarray(pa, dtype=np.float64)
        lat_axis = pa[:3, 0].copy(); lat_axis[1] = 0.0
        nl = float(np.linalg.norm(lat_axis))
        if nl <= 1e-9:
            return {}
        lat_axis = lat_axis / nl
        rel = np.asarray(c1, dtype=np.float64) - pa[:3, 3]
        y_rel = float(np.dot(rel * np.array([1.0, 0.0, 1.0]), lat_axis))
        d = np.asarray(c1, dtype=np.float64) - np.asarray(c0, dtype=np.float64)
        move_lat = float(np.dot(d * np.array([1.0, 0.0, 1.0]), lat_axis))
        # 朝自车的方向：对方在右侧(y<0)时，向左(+)=朝向我
        toward = -1.0 if y_rel > 0.5 else (1.0 if y_rel < -0.5 else 1.0)
        lateral = move_lat * toward
        acc = (float(np.linalg.norm(v1)) - float(np.linalg.norm(v0))) / dt
        ev: Dict[str, Any] = {"lateral_m": round(float(lateral), 3),
                              "accel_sign": int(np.sign(acc)) if abs(acc) > 0.3 else 0}
        sp = float(np.linalg.norm(v0))
        if sp > 1.0:
            # 航向变化率（左转为 +）；只在已经明显转向时给证据，避免噪声
            x0, z0 = float(v0[0]), float(v0[2])
            x1, z1 = float(v1[0]), float(v1[2])
            dyaw = math.atan2(x1, z1) - math.atan2(x0, z0)
            dyaw = (dyaw + math.pi) % (2.0 * math.pi) - math.pi
            # 自车横向轴在世界系里约等于 +left；dyaw>0 表示朝左转
            if abs(dyaw) / dt > 0.05:
                ev["turn_signal"] = 1 if dyaw > 0 else -1
        return ev
    except Exception:  # noqa: BLE001
        return {}


_AVF_PRIOR_CACHE: Dict[Any, Any] = {}


def _learned_priors(tm, frame: int, ids: Sequence[int], params: Dict[str, Any]
                    ) -> Optional[Dict[int, Sequence[float]]]:
    """M2：每帧一次，用 `mode_prior_model` 的 HGAT+GRU 输出各参与者的 6 路先验。

    失败/未配置一律返回 None，判据回退常数表（不打断时间线）。
    """
    path = params.get("mode_prior_model")
    if not path:
        return None
    key = (id(tm), int(frame), str(path))
    if key in _AVF_PRIOR_CACHE:
        return _AVF_PRIOR_CACHE[key]
    out = None
    try:
        import avf_net.infer as _infer
        from lrp_forecast import TmSource
        src = TmSource(tm)
        out = _infer.priors_for(src, int(frame), list(ids), str(path))
        if out is not None:
            out = {int(k): v for k, v in out.items()}
    except Exception:  # noqa: BLE001
        out = None
    if len(_AVF_PRIOR_CACHE) > 512:
        _AVF_PRIOR_CACHE.clear()
    _AVF_PRIOR_CACHE[key] = out
    return out


def _v2_binding(res) -> str:
    """新路径下"卡边界"的机动：在仍可行的模态里取档位最低的一种（同序 brake<steer<combo）。"""
    rows = [r for r in res.mode_table if not r.pruned and r.feasible_emergency]
    if not rows:
        return "none"
    rows.sort(key=lambda r: (int(r.tier), {"brake": 0, "steer": 1, "combo": 2}.get(r.binding, 3)))
    return rows[0].binding if rows[0].binding != "none" else "none"


def _severity_v2(rel_spd: float, dims_a, dims_b, geometry: str, vru: bool, params) -> str:
    """v2 的严重度分档：`severity_model="energy"` 时用 I6 的伤害能量，否则沿用旧 Δv 口径。

    失败一律回退旧口径（§5.6 异常安全）——严重度只影响 risk_level/R，不该打断判定。
    """
    if _sev is None or str(params.get("severity_model", "energy")).lower() != "energy":
        return _severity(rel_spd, geometry, vru, params)
    try:
        m_a = _sev.mass_of(dims_a)
        m_b = _sev.mass_of(dims_b)
        return _sev.severity_of(rel_spd, m_a, m_b, geometry, vru, params)
    except Exception:  # noqa: BLE001
        return _severity(rel_spd, geometry, vru, params)


def _direction_weight(pa, pb, va, vb, params) -> float:
    """方向性权重（I6）：迎面接近 1.0，背离 alpha_min。失败返回 1.0（不惩罚）。"""
    if _sev is None:
        return 1.0
    try:
        d = np.asarray(pb[:3, 3], dtype=np.float64) - np.asarray(pa[:3, 3], dtype=np.float64)
        n = float(np.linalg.norm(d))
        u = d / n if n > 1e-9 else np.array([0.0, 0.0, 1.0])
        return float(_sev.direction_weight(va, vb, u, params))
    except Exception:  # noqa: BLE001
        return 1.0


def _analyze_pair_v2(pa, va, aa, dims_a, pb, vb, ab, dims_b, class_b, params, shapes=None,
                     evidence: Optional[Dict[str, Any]] = None,
                     prior: Optional[Sequence[float]] = None):
    """机会约束分级（§3.2）：zone 由 p_hit0 / p_c / κ 决定，旧的 a*/三档位只作为证据保留。

    结构上刻意先跑一遍旧内核 `_analyze_pair_legacy`：
      1. 它提供 a_brake/a_lat/三档位，让 `decision` 的可解释性不退化（I4.2）；
      2. 退化模态（单 keep）时直接复用它算出的量，**零额外 rollout** 就能得到
         p_c/κ，从而保证 `mode_set=degenerate` + `eps=0` 与改造前逐帧一致（T2）；
      3. 已接触（impact）与无预测接触时的 THW/近距擦过细化原样保留——
         概率判据只在"有预测接触"这件事上改变语义，不推翻这两条启发式。
    """
    base = _analyze_pair_legacy(pa, va, aa, dims_a, pb, vb, ab, dims_b, class_b, params, shapes)
    if base.get("zone") == ZONE_IMPACT:
        # 已接触：概率量是确定的（撞了 = p_hit0 1、可规避性 0），补上字段让曲线连续
        out = dict(base)
        d2 = dict(base.get("decision") or {})
        d2.update({"p_hit0": 1.0, "p_c": 0.0, "p_e": 0.0, "kappa": 0.0,
                   "eps": float(_pair_params(params, dims_a).get("residual_risk_eps", 0.05)),
                   "worst_mode": None, "mode_table": [],
                   "legacy_tier": d2.get("tier"), "legacy_zone": ZONE_IMPACT,
                   "rule": "两物体碰撞体已接触：p_hit0=1、p_c=κ=0"})
        out["decision"] = d2
        return out

    p = _pair_params(params, dims_a)
    eps = float(p.get("residual_risk_eps", 0.05))
    e0_raw, ec_raw, ek_raw = _conformal_eps(p)
    e0 = eps if e0_raw is None else float(e0_raw)
    ec = eps if ec_raw is None else float(ec_raw)
    ek = eps if ek_raw is None else float(ek_raw)
    dec = dict(base.get("decision") or {})
    rel_spd = float(np.linalg.norm(np.asarray(va, dtype=np.float64)
                                   - np.asarray(vb, dtype=np.float64)))
    vru = (class_b == "pedestrian")
    geo = _geometry(va, vb)
    sev = _severity_v2(rel_spd, dims_a, dims_b, geo, vru, p)

    modes = None
    diag: Dict[str, Any] = {"source": None, "degraded": None}
    if _mset is not None:
        try:
            p_other = _pair_params(p, dims_b)          # brake_hard 用**对方**自己的能力上限
            modes, diag = _mset.build_modes(p_other, _modes_context(pa, pb, va, vb, p))
        except Exception as exc:  # noqa: BLE001
            diag = {"source": None, "degraded": "mode_set_exception:%s" % exc}

    # ---- 先验：常数表 / 语境修正 →（M2 学习型先验）→（行为证据后验）----
    mode_prior_table: List[Dict[str, Any]] = []
    if modes is not None:
        mode_prior_table = [{"mode": str(m.name), "prob": round(float(m.prob), 6)}
                            for m in modes]
    post_info: Dict[str, Any] = {"updated": False}

    # M2：HGAT+GRU 输出的 6 路先验替换常数表（`mode_prior_model` 打开时才传进来）
    if (prior is not None and modes is not None and _mset is not None
            and not _mset.is_degenerate(modes)):
        try:
            q = np.asarray(list(prior), dtype=np.float64).ravel()
            if q.size == len(modes) and float(q.sum()) > 1e-9:
                q = np.clip(q, 1e-6, None)
                q = q / float(q.sum())
                from dataclasses import replace as _rep
                modes = [_rep(m, prob=float(q[i])) for i, m in enumerate(modes)]
                diag["source"] = "learned"
        except Exception:  # noqa: BLE001
            pass

    # 02：行为证据 → 贝叶斯后验（p_m^+ ∝ p_m^0 · L_m(Δy, sgn a, signals)^{1/T}）
    if (_mpost is not None and evidence
            and bool(p.get("use_mode_posterior", True))
            and modes is not None and not _mset.is_degenerate(modes)):
        try:
            modes, post_info = _mpost.update_posterior(modes, evidence, p)
        except Exception:  # noqa: BLE001
            post_info = {"updated": False}
    mode_prior = ([{"mode": str(m.name), "prob": round(float(m.prob), 6)} for m in modes]
                  if modes is not None else mode_prior_table)

    if _avoid is None or modes is None:
        out = dict(base)
        d2 = dict(dec)
        d2.update({"p_hit0": None, "p_c": None, "p_e": None, "kappa": None,
                   "eps": eps, "worst_mode": None, "mode_table": [],
                   "legacy_tier": dec.get("tier"), "legacy_zone": base.get("zone"),
                   "degraded": diag.get("degraded") or "solver_missing"})
        out["decision"] = d2
        return out

    pre = None
    if _mset.is_degenerate(modes):
        # 退化集：直接采用旧内核的结论（ttc=None 也算，避免重复做一次 rollout）
        pre = {"ttc": dec.get("ttc_s"), "a_brake": dec.get("a_brake_mps2"),
               "a_lat": dec.get("a_lat_mps2"),
               "tier_brake": dec.get("tier_brake", 3), "tier_steer": dec.get("tier_steer", 3),
               "tier_combo": dec.get("tier_combo", 3)}
    try:
        res = _avoid.solve_pair(pa, va, aa, dims_a, pb, vb, ab, dims_b, class_b, p,
                                modes=modes, precomputed=pre)
    except Exception as exc:  # noqa: BLE001
        out = dict(base)
        d2 = dict(dec)
        d2.update({"p_hit0": None, "p_c": None, "p_e": None, "kappa": None, "eps": eps,
                   "worst_mode": None, "mode_table": [],
                   "legacy_tier": dec.get("tier"), "legacy_zone": base.get("zone"),
                   "degraded": "solve_pair_exception:%s" % exc})
        out["decision"] = d2
        return out

    p_hit0, p_c, kappa = float(res.p_hit0), float(res.p_c), float(res.kappa)
    # 注意比较用的是 <= 而不是规格里的 <：eps=0 时 `p_hit0 < 0` 永远为假，
    # 会把"无预测接触"误判成 warning，与 T2（eps=0 必须逐帧等于旧 zone）矛盾。
    # eps=0 的语义是"零残余风险可接受"，p_hit0=0 必须落 safe。
    if p_hit0 <= e0 + 1e-12:
        zone = base.get("zone")
    elif p_c >= 1.0 - ec:
        zone = ZONE_WARNING
    elif kappa >= 1.0 - ek:
        zone = ZONE_DANGER
    else:
        zone = ZONE_OCCURRENCE

    if zone == base.get("zone"):
        binding = base.get("binding")
    elif zone == ZONE_OCCURRENCE:
        binding = "none"
    else:
        binding = _v2_binding(res)

    R_raw, _ = _risk_from_avoidability(kappa, sev)
    alpha = _direction_weight(pa, pb, va, vb, p)
    R = max(0.0, min(1.0, float(R_raw) * float(alpha)))
    R_level = _band_of_R(R)
    rule = ("机会约束：p_hit0=%.3f(%s ε0=%.2f)，p_c=%.3f(εc=%.2f)，κ=%.3f(εκ=%.2f) → %s；"
            "最坏模态=%s。旧口径 tier=%s（仅作证据，不再决定 zone）"
            % (p_hit0, "≥" if p_hit0 > e0 + 1e-12 else "<=", e0, p_c, ec, kappa, ek, zone,
               res.worst_mode, dec.get("tier")))
    d2 = dict(dec)
    d2.update({
        "p_hit0": round(p_hit0, 6), "p_c": round(p_c, 6), "p_e": round(float(res.p_e), 6),
        "kappa": round(kappa, 6), "eps": round(eps, 6),
        "eps_p_hit0": round(e0, 6), "eps_p_c": round(ec, 6), "eps_kappa": round(ek, 6),
        "conformal": bool(e0_raw is not None or ec_raw is not None or ek_raw is not None),
        "worst_mode": res.worst_mode,
        "mode_table": [r.as_dict() for r in res.mode_table],
        "legacy_tier": dec.get("tier"), "legacy_zone": base.get("zone"),
        "legacy_rule": dec.get("rule"),
        "R": round(float(R), 4), "risk_level_from_R": R_level,
        "direction_weight": round(float(alpha), 4),
        "severity_model": str(p.get("severity_model", "energy")),
        "mode_source": diag.get("source"), "mode_set": str(p.get("mode_set", "default")),
        "mode_dropped_mass": round(float(diag.get("dropped_mass") or 0.0), 4),
        "mode_prior": mode_prior,
        "mode_prior_table": mode_prior_table,
        "mode_posterior": post_info,
        "posterior_temperature": round(float(p.get("posterior_temperature", 1.0)), 4),
        "rule": rule,
    })
    _deg = res.degraded or diag.get("degraded")
    if _deg:
        d2["degraded"] = _deg
    out = dict(base)
    out.update({"zone": zone, "binding": binding,
                "risk_level": _risk_level(zone, sev), "risk_score": _risk_score(zone, sev),
                "decision": d2})
    return out


def analyze_pair(pa, va, aa, dims_a, pb, vb, ab, dims_b, class_b, params, shapes=None,
                 evidence: Optional[Dict[str, Any]] = None,
                 prior: Optional[Sequence[float]] = None):
    """单对参与者的相态判定入口（`legacy_mode` 决定走哪套分级）。

    - `legacy_mode=True`（**默认**）→ 改造前的确定性分级，逐字段不变；
    - `legacy_mode=False` → 机会约束分级（I2/I4）：zone 由 p_hit0/p_c/κ 决定；
      `evidence` 给定时再做一次「行为证据 → 模态后验」的贝叶斯更新（I15.3）。
    """
    if bool((params or {}).get("legacy_mode", True)):
        return _analyze_pair_legacy(pa, va, aa, dims_a, pb, vb, ab, dims_b, class_b,
                                    params, shapes)
    return _analyze_pair_v2(pa, va, aa, dims_a, pb, vb, ab, dims_b, class_b, params, shapes,
                            evidence=evidence, prior=prior)


def kappa_pair(pa, va, aa, dims_a, pb, vb, ab, dims_b, class_b, params,
               evidence: Optional[Dict[str, Any]] = None) -> float:
    """只回答"存在一个可行动作能躲开吗"的概率质量 κ，**与 `analyze_pair` 同口径**。

    用途：可规避性场 `A(x)=1−κ(x)` 的逐格求值（`avoidability_field`）。场一帧要做上千次
    求值，不是几百次相态判定，所以这里跳过旧内核（a*/三档位/严重度/曲线），只跑
    `avoid_solver.solve_pair` 这一条概率路径；模态集、后验、参数解析全部复用同一批函数，
    一致性由 `tools/verify_field_lrp.py` 的对拍断言锁住（逐格与 analyze_pair 的 κ 相等）。
    """
    if _mset is None or _avoid is None:
        raise RuntimeError("mode_set / avoid_solver 不可用")
    p = _pair_params(params, dims_a)
    p_other = _pair_params(p, dims_b)
    modes, _ = _mset.build_modes(p_other, _modes_context(pa, pb, va, vb, p))
    if (_mpost is not None and evidence and bool(p.get("use_mode_posterior", True))
            and not _mset.is_degenerate(modes)):
        modes, _ = _mpost.update_posterior(modes, evidence, p)
    res = _avoid.solve_pair(pa, va, aa, dims_a, pb, vb, ab, dims_b, class_b, p,
                            modes=modes, precomputed=None)
    return float(res.kappa)


def analyze_pair_action_conditioned(ctx, predictions, params=None, **kwargs):
    """Stage 3 兼容入口：动作条件求解（新语义，带 version）。

    旧 `analyze_pair` 完全不受影响；本函数只做转发，返回新结果字典。
    调用方（API/前端）必须按 `schema_version` 区分新旧，不得把两者混在一张表里。
    """
    from experiments.solver import action_conditioned_solver as _acs
    res = _acs.solve(ctx, predictions,
                     dict(PHASE_PARAMS_DEFAULT, **(params or {})), **kwargs)
    return {"schema_version": res.solver_version, "phase": res.phase,
            "action_conditioned": res.to_dict()}


def analyze_pair_robust(pa, va, aa, dims_a, pb, vb, ab, dims_b, class_b, params,
                        n: int = 200, seed: int = 0,
                        mu_range: Tuple[float, float] = (0.30, 0.90),
                        tr_range: Tuple[float, float] = (0.50, 1.20),
                        speed_jitter: float = 0.10):
    """单帧判定的**不确定性传播**：附着 μ、反应时间 t_r、相对速度扰动下的区域分布。

    真实部署中 μ 来自路面估计（误差可达 ±0.2）、t_r 因人/系统而异、相对速度有估计噪声；
    只给一个确定性区域会让"LRP 到底稳不稳"无法回答。这里用蒙特卡洛给出
    P(safe/warning/danger/occurrence)、P(occurrence) 与区域翻转率。

    返回可直接序列化的 dict；不返回逐样本轨迹，避免 batch 结果膨胀。
    """
    rng = np.random.default_rng(int(seed))
    base = _prepare_params(params)
    counts = {ZONE_SAFE: 0, ZONE_WARNING: 0, ZONE_DANGER: 0,
              ZONE_OCCURRENCE: 0, ZONE_IMPACT: 0, ZONE_OCCLUDED: 0, ZONE_NA: 0}
    base_zone = analyze_pair(pa, va, aa, dims_a, pb, vb, ab, dims_b, class_b, base)["zone"]
    flips = 0
    for _ in range(max(1, int(n))):
        p = dict(base)
        p["mu"] = float(rng.uniform(*mu_range))
        p["t_reaction_s"] = float(rng.uniform(*tr_range))
        # 相对速度扰动：两车速度各自按同一比例缩放（保持几何/航向不变）
        s = 1.0 + float(rng.uniform(-speed_jitter, speed_jitter))
        r = analyze_pair(pa, np.asarray(va) * s, np.asarray(aa) * s,
                         dims_a, pb, np.asarray(vb) * s, np.asarray(ab) * s,
                         dims_b, class_b, p)
        counts[r["zone"]] = counts.get(r["zone"], 0) + 1
        if r["zone"] != base_zone:
            flips += 1
    n = max(1, int(n))
    return {
        "n": n,
        "base_zone": base_zone,
        "zone_prob": {k: round(v / n, 4) for k, v in counts.items() if v},
        "p_occurrence": round(counts.get(ZONE_OCCURRENCE, 0) / n, 4),
        "p_danger_or_worse": round((counts.get(ZONE_DANGER, 0) + counts.get(ZONE_OCCURRENCE, 0)) / n, 4),
        "zone_flip_rate": round(flips / n, 4),
        "uncertainty": {"mu_range": list(mu_range), "t_reaction_range": list(tr_range),
                        "speed_jitter": float(speed_jitter)},
    }


def _parse_occlusion(occlusion, frames) -> Tuple[Dict[int, int], Dict[int, int]]:
    """解析 `occlusion` 参数的两种历史形态，返回 (首个可见帧, 遮挡起始帧)。

    规格 §I3 把语义扩展成 `Dict[int, Tuple[int, int]]`（other → (首可见, 首不可见)），
    同时要求兼容旧的 `Dict[int, int]`（只给首可见帧）。旧形态没有 onset 信息，
    按规格取 `frames[0]`（等价于"整段都算遮挡"）——这是无更好信息时的保守选择。
    """
    first_visible: Dict[int, int] = {}
    onset: Dict[int, int] = {}
    f0 = int(frames[0]) if frames else 0
    for k, v in (occlusion or {}).items():
        try:
            oid = int(k)
        except (TypeError, ValueError):
            continue
        if isinstance(v, (tuple, list)) and len(v) >= 2:
            fv, on = int(v[0]), int(v[1])
        else:
            fv, on = int(v), f0
        first_visible[oid] = fv
        onset[oid] = min(on, fv)
    return first_visible, onset


_LANE_MAP_CACHE: Dict[str, Any] = {}


def _lane_map_for(tm):
    """取（并缓存）场景的车道图；任何一步失败都返回 None（= 不用车道先验）。

    为什么只在"纯阴影几何注入"这条路上用：它决定"这块阴影盖的是不是车道"，
    对"已知但不可见"的参与者没有意义（那个参与者本来就在路上）。
    """
    try:
        # 测试/合成场景可以直接把车道图挂在 tm 上（不需要真实 scene_path）
        obj = getattr(tm, "lane_map_obj", None)
        if obj is not None:
            return obj
        path = getattr(tm, "scene_path", None) or getattr(
            getattr(tm, "renderer", None), "scene_path", None)
        if not path:
            return None
        if path in _LANE_MAP_CACHE:
            return _LANE_MAP_CACHE[path]
        import lane_map as _lm
        lm = _lm.get_lane_map(str(path))
        _LANE_MAP_CACHE[path] = lm
        return lm
    except Exception:  # noqa: BLE001
        return None


def _find_occluder(tm, actor: int, other: int, pa, pb, dims: Dict[int, List[float]],
                   ids, f: int):
    """在自车→对方连线上找最可能的遮挡物（返回 (pose, dims) 或 None）。

    为什么用几何启发式而不是 KG：`scene_kg` 的 `occluder` 实体 + `occludes/occluded_by`
    关系是 I15 才接上的，本期没有它。这里用"中心到连线的垂距最小 + 投影落在中段 +
    体积够大"筛一个代理，**找不到就不生成幽灵**（宁可退回旧的弃权，也不凭空造风险）。
    这是明确的代理，不是可见性真值——真值是 I14-A 的高斯占用。
    """
    if pb is None or pa is None:
        return None      # 位姿缺失就别找遮挡物（实测遮挡窗口可能包含"该帧还没出现"的轨迹）
    a = np.asarray(pa, dtype=np.float64)[:3, 3]
    b = np.asarray(pb, dtype=np.float64)[:3, 3]
    ab = b - a
    L2 = float(np.dot(ab, ab))
    if L2 < 1e-6:
        return None
    best = None
    for oid in ids:
        if int(oid) in (int(actor), int(other)):
            continue
        po = tm.get_track_pose(int(oid), int(f))
        if po is None:
            continue
        c = np.asarray(po, dtype=np.float64)[:3, 3]
        t = float(np.dot(c - a, ab) / L2)
        if not (0.10 <= t <= 0.92):
            continue
        perp = float(np.linalg.norm((c - a) - t * ab))
        do = dims.get(int(oid)) or [2.0, 1.7, 4.5]
        try:
            vol = abs(float(do[0]) * float(do[1]) * float(do[2]))
        except (TypeError, IndexError):
            vol = 0.0
        if vol < 3.0:          # 只让"够大"的物体当遮挡物（行人挡不住车）
            continue
        score = perp - 0.02 * vol
        if best is None or score < best[0]:
            best = (score, np.asarray(po, dtype=np.float64), list(do))
    return None if best is None else (best[1], best[2])


def _occluded_candidate(tm, actor, other, pa, va, aa, dims_actor, dims, ids, params, f,
                        onset_frame: Optional[int], fps: float):
    """不可见主体的**潜风险候选**：阴影锥内采样幽灵，取最严重的一个。

    返回的条目与 `analyze_pair` 同构，额外带 `confidence`（场景级 p_emerge）与
    `phantom` 明细；`binding` 固定为 `occluded_latent`，表示"这是推理出来的风险"。
    找不到遮挡物或幽灵全部无风险时返回 None，调用方退回旧的弃权槽。
    """
    if _occ is None or int(other) not in dims:
        return None
    oc = _find_occluder(tm, actor, other, pa, tm.get_track_pose(int(other), int(f)),
                        dims, ids, int(f))
    if oc is None:
        return None
    occ_pose, occ_dims = oc
    t_occ = 0.0
    if onset_frame is not None:
        t_occ = max(0.0, (int(f) - int(onset_frame)) / max(1e-6, float(fps)))
    ctx = {"t_occluded_s": t_occ, "coverage": 1.0,
           "phantom_class": "vehicle",
           "lane_map": _lane_map_for(tm) if bool(params.get("occlusion_use_lane_map", True)) else None}
    ph = _occ.phantom_modes(pa, dims_actor, occ_pose, occ_dims, ctx, params)
    if not ph:
        return None
    agg = _occ.scene_occlusion_prior(ph)
    return _eval_phantoms(pa, va, aa, dims_actor, ph, params, agg, int(other), t_occ, oc=None)


def _eval_phantoms(pa, va, aa, dims_actor, ph, params, agg, other, t_occ, oc=None):
    """把一组幽灵逐个当参与者评估，返回最严重的候选（带 confidence / phantom 明细）。

    `other=None` 表示幽灵不挂在任何已知参与者上（纯阴影几何注入，见
    `_shadow_phantom_candidate`）——这时 `cand["other"]` 也是 None，
    下游按"未知参与者"处理（前端只显示位置与 p_emerge）。
    """
    # **机会约束语义**：幽灵是一个概率假设，出现先验不足就不该报。
    # 早期版本只把阈值用于"向上抬 at-least-warning"，于是阈值形同虚设
    # （实测 0.35/0.50/0.70 三档结果完全相同）——这是错的：p_emerge 是权重，不是修饰。
    thr = float(params.get("occlusion_warn_threshold", 0.5))
    if float(agg["p_emerge"]) < thr:
        return None
    z = np.zeros(3, dtype=np.float64)
    best = None
    best_order = _ZONE_ORDER[ZONE_SAFE] - 1
    for m in ph:
        if getattr(m, "pose", None) is None:
            continue
        try:
            r = _analyze_pair_v2(pa, va, aa, dims_actor, np.asarray(m.pose, dtype=np.float64),
                                 np.asarray(m.vel, dtype=np.float64), z,
                                 list(m.dims or [2.0, 1.6, 4.5]), str(m.cls or "vehicle"),
                                 params, None)
        except Exception:  # noqa: BLE001
            continue
        cand = dict(r)
        cand["other"] = None if other is None else int(other)
        cand["binding"] = "occluded_latent"
        cand["confidence"] = float(agg["p_emerge"])
        cand["n_phantoms"] = int(len(ph))
        cand["t_occluded"] = round(float(t_occ), 3)
        cand["phantom"] = {"p": round(float(m.prob), 4),
                           "pos": [round(float(m.pose[0, 3]), 3), round(float(m.pose[2, 3]), 3)]}
        if oc is not None:
            cand["occluder"] = {"pos": [round(float(oc[0][0, 3]), 3), round(float(oc[0][2, 3]), 3)],
                                "dims": [round(float(x), 2) for x in oc[1]]}
        order = _ZONE_ORDER.get(cand["zone"], 0)
        if order > best_order:
            best, best_order = cand, order
    if best is None:
        return None
    # p_emerge 足够高时至少给 warning：语义是"值得减速看一眼前面"，不是"确定有车"
    if best_order < _ZONE_ORDER[ZONE_WARNING]:
        best["zone"] = ZONE_WARNING
        best["binding"] = "occluded_latent"
        best["risk_level"] = _risk_level(ZONE_WARNING, "low")
        best["risk_score"] = _risk_score(ZONE_WARNING, "low")
    return best


def _shadow_phantom_candidate(tm, actor, pa, va, aa, dims_actor, others, dims, params, f):
    """**纯阴影几何**注入的幽灵候选（I3 原设计，`phantom_shadow_only=True` 时启用）。

    与 `_occluded_candidate` 的区别只有一个：这里**不要求存在"已知但不可见"的参与者**。
    只要前方有一辆足够大的车挡出阴影，就按出现先验在锥内采样幽灵。
    代价也是真实的：阴影里其实没车时也会给出潜风险（空警），所以默认**关闭**，
    由 `tools/eval_occlusion.py` 量出检出率/空警率的权衡后再决定是否默认开。
    """
    if _occ is None:
        return None
    m = np.asarray(pa, dtype=np.float64)
    fwd = m[:3, 2].copy()
    fwd[1] = 0.0
    nf = float(np.linalg.norm(fwd))
    if nf < 1e-9:
        return None
    fwd /= nf
    lat_ax = m[:3, 0].copy()
    lat_ax[1] = 0.0
    nl = float(np.linalg.norm(lat_ax))
    lat_ax = lat_ax / nl if nl > 1e-9 else np.array([1.0, 0.0, 0.0])
    t_occ = float(params.get("occlusion_default_t_occluded_s", 0.6))
    s_max = float(params.get("occlusion_max_range_m", 35.0))
    vmin = float(params.get("occlusion_min_occluder_vol_m3", 4.0))
    best = None
    for oid in others:
        po = tm.get_track_pose(int(oid), int(f))
        if po is None:
            continue
        po = np.asarray(po, dtype=np.float64)
        rel = po[:3, 3] - m[:3, 3]
        s_long = float(np.dot(rel, fwd))
        if not (2.0 <= s_long <= s_max):
            continue                      # 只考虑"前方、够近"的遮挡物
        do = dims.get(int(oid)) or [2.0, 1.7, 4.5]
        try:
            vol = abs(float(do[0]) * float(do[1]) * float(do[2]))
        except (TypeError, IndexError):
            vol = 0.0
        if vol < vmin:
            continue
        ctx = {"t_occluded_s": t_occ, "coverage": 1.0, "phantom_class": "vehicle",
               "lane_map": (_lane_map_for(tm)
                            if bool(params.get("occlusion_use_lane_map", True)) else None)}
        ph = _occ.phantom_modes(pa, dims_actor, po, list(do), ctx, params)
        if not ph:
            continue
        agg = _occ.scene_occlusion_prior(ph)
        cand = _eval_phantoms(pa, va, aa, dims_actor, ph, params, agg, None, t_occ,
                              oc=(po, list(do)))
        if cand is None:
            continue
        if best is None or _ZONE_ORDER.get(cand["zone"], 0) > _ZONE_ORDER.get(best["zone"], 0):
            best = cand
    return best


def _best_of_others(tm, actor, pa, va, aa, dims_actor, others, mot, dims, cls, params, occlusion, f,
                    occ_onset: Optional[Dict[int, int]] = None, fps: float = 10.0,
                    priors: Optional[Dict[int, Sequence[float]]] = None):
    best = {"zone": ZONE_SAFE, "factors": None, "other": None, "binding": None,
            "risk_level": "low"}
    best_order = _ZONE_ORDER[ZONE_SAFE]
    for other in others:
        if f < occlusion.get(other, -1):
            # I3：遮挡不再是弃权槽。在阴影锥里采幽灵，把"可能存在的参与者"当候选参与 max；
            # 找不到遮挡物 / 幽灵都没风险 / 关掉开关时，才回退到旧的 occluded 槽。
            cand = None
            _use_ph = (bool(params.get("use_phantom_modes", True))
                       and not bool(params.get("legacy_mode", True))
                       and _occ is not None
                       and str(params.get("mode_set", "default")).lower() != "degenerate")
            if _use_ph:
                cand = _occluded_candidate(tm, actor, other, pa, va, aa, dims_actor, dims,
                                           list(others), params, int(f),
                                           (occ_onset or {}).get(int(other)), float(fps))
            if cand is not None:
                if _ZONE_ORDER.get(cand["zone"], 0) > best_order:
                    best, best_order = cand, _ZONE_ORDER.get(cand["zone"], 0)
                continue
            if _ZONE_ORDER[ZONE_OCCLUDED] > best_order:
                best = {"zone": ZONE_OCCLUDED, "factors": None, "other": int(other),
                        "binding": "occluded", "risk_level": "low"}
                best_order = _ZONE_ORDER[ZONE_OCCLUDED]
            continue
        pb_raw = tm.get_track_pose(int(other), int(f))
        if pb_raw is None:
            continue
        pb = np.asarray(pb_raw, dtype=np.float64)
        vb = mot[other][1].get(int(f), np.zeros(3, dtype=np.float64))
        ab = mot[other][2].get(int(f), np.zeros(3, dtype=np.float64))
        # 当前帧“是否已接触”用逐物体 footprint 精确判定；未来 TTC/预警
        # 仍用 OBB 外推（保守且快），避免每个预测步都跑多边形 SAT。
        try:
            _sa = tm.get_collision_shape(int(actor)) if hasattr(tm, "get_collision_shape") else None
            _sb = tm.get_collision_shape(int(other)) if hasattr(tm, "get_collision_shape") else None
        except Exception:  # noqa: BLE001
            _sa = _sb = None
        cand = analyze_pair(pa, va, aa, dims_actor, pb, vb, ab, dims[other], cls[other], params,
                            shapes=(_sa, _sb),
                            evidence=_mode_evidence(mot[other], int(f), pa, fps),
                            prior=(priors or {}).get(int(other)))
        cand["other"] = int(other)
        if _ZONE_ORDER[cand["zone"]] > best_order:
            best, best_order = cand, _ZONE_ORDER[cand["zone"]]
    # 纯阴影几何注入（默认关）：只在**没有任何已知但不可见参与者**时补一次，
    # 避免与上面那条路径对同一个阴影重复计数。
    if (bool(params.get("phantom_shadow_only", False))
            and not bool(params.get("legacy_mode", True))
            and _occ is not None
            and str(params.get("mode_set", "default")).lower() != "degenerate"
            and not any(int(f) < occlusion.get(o, -1) for o in others)):
        cand = _shadow_phantom_candidate(tm, actor, pa, va, aa, dims_actor, others, dims,
                                         params, int(f))
        if cand is not None and _ZONE_ORDER.get(cand["zone"], 0) > best_order:
            best, best_order = cand, _ZONE_ORDER.get(cand["zone"], 0)
    return best


def _closing_speed(pa, pb, va, vb) -> float:
    """两物体沿连线的闭合速度（gap 缩小的速率，≥0）。

    追尾时是"速度差"、对向时是"速度和"、横穿时随夹角变化——用这个算区域半径
    才能反映**实际接近情况**，而不是主车绝对车速（那会把追尾 20m/s 的车画成 80m 的环）。
    """
    d = np.asarray(pb[:3, 3], dtype=np.float64) - np.asarray(pa[:3, 3], dtype=np.float64)
    dd = float(np.linalg.norm(d))
    if dd < 1e-3:
        return 0.0
    u = d / dd
    return max(0.0, float(np.dot(np.asarray(va, dtype=np.float64) - np.asarray(vb, dtype=np.float64), u)))


def _time_headway(pa, va, pb) -> Optional[float]:
    """车头时距 THW = 沿主车航向的纵向间距 / 主车速度。

    只对"对方在主车前方至少 2m"有效（long_gap≤2m 排除并排/后方），不再按横向车道限制：
    同向贴行的车不一定同车道，纵向接近就应有预警。
    """
    head = _heading_unit(va)
    rel = np.asarray(pb[:3, 3], dtype=np.float64) - np.asarray(pa[:3, 3], dtype=np.float64)
    long_gap = float(np.dot(rel, head))
    if long_gap <= 2.0:
        return None
    spd = float(np.linalg.norm(va))
    if spd < 0.5:
        return None
    return long_gap / spd


def _heading_angle(va, vb) -> float:
    """两车航向夹角（度，0=同向，180=对向）。"""
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    if na < 0.3 or nb < 0.3:
        return 0.0
    ha = np.array([va[0], va[2]], dtype=np.float64)
    hb = np.array([vb[0], vb[2]], dtype=np.float64)
    ha = ha / np.linalg.norm(ha)
    hb = hb / np.linalg.norm(hb)
    cos = float(np.clip(np.dot(ha, hb), -1.0, 1.0))
    return math.degrees(math.acos(cos))


def _factors(kin, rel_spd, closing_spd, va, vb, vru, params, thw=None):
    """拼一个可追溯的因素字典。kin = (a_brake, a_lat, ttc, clearance) 或 None。"""
    f = {
        "relative_speed_mps": round(rel_spd, 3),
        "closing_speed_mps": round(closing_spd, 3),
        "delta_v_mps": round(rel_spd, 3),
        "geometry": _geometry(va, vb),
        "class_other": "pedestrian" if vru else "vehicle",
        "mu": float(params["mu"]),
        "cap_brake_mps2": round(float(params["cap_brake_mps2"]), 2),
        "cap_lat_mps2": round(float(params["cap_lat_mps2"]), 2),
        "capability_model": str(params.get("capability_model", "ellipse")),
        "cap_lat_veh_mps2": (round(float(params["vehicle_lat_cap_mps2"]), 2)
                             if params.get("vehicle_lat_cap_mps2") is not None else None),
    }
    if thw is not None:
        f["thw_s"] = round(float(thw), 2)
    if kin is not None:
        a_brake, a_lat, ttc, clearance = kin
        f["ttc_s"] = round(float(ttc), 3)
        f["reaction_margin_s"] = round(max(0.0, float(ttc) - float(params["t_reaction_s"])), 3)
        f["a_brake_mps2"] = None if a_brake == float("inf") else round(float(a_brake), 3)
        f["a_lat_mps2"] = None if a_lat == float("inf") else round(float(a_lat), 3)
        f["lateral_clearance_m"] = round(float(clearance), 3)
        cb = float(params["cap_brake_mps2"])
        cl = float(params["cap_lat_mps2"])
        # 机动余量：1=零负担，0=用满能力，<0=能力不足（可解释的"还剩多少能力"）
        f["margin_brake"] = None if a_brake == float("inf") else round(1.0 - float(a_brake) / cb, 3)
        f["margin_lat"] = None if a_lat == float("inf") else round(1.0 - float(a_lat) / cl, 3)
        _m = [x for x in (f["margin_brake"], f["margin_lat"]) if x is not None]
        f["maneuver_margin"] = round(float(max(_m)), 3) if _m else None
    return f


def _zone_frames(timeline, zone):
    """该区域的帧号列表（原始判定，不含迟滞）。"""
    return [int(e["frame"]) for e in timeline if e.get("zone") == zone]


def _stable_timeline(timeline, hold: int):
    """给离线分析加一个**可选的**稳定化视图：连续 hold 帧同向变化才切换。

    注意：返回的 `zone_stable` 只用于在线触发/防抖；`zone` 仍是原始物理判定，
    论文里的 τ_w/τ_d、LRP、compressed/skipped 必须用原始判定，否则会把单帧预警抹掉。
    """
    hold = max(1, int(hold))
    if hold <= 1:
        return timeline
    out = []
    stable = None
    last_raw = None
    streak = 0
    for e in timeline:
        raw = e.get("zone")
        streak = streak + 1 if raw == last_raw else 1
        last_raw = raw
        if stable is None:
            stable = raw
        elif raw != stable and (raw == ZONE_IMPACT or streak >= hold):
            stable = raw
        e2 = dict(e)
        e2["zone_stable"] = stable
        out.append(e2)
    return out


def _finish_timeline(actor, others, frames, fps, params, timeline) -> Dict[str, Any]:
    def first_frame(zone):
        for e in timeline:
            if e["zone"] == zone:
                return e["frame"]
        return None

    def last_frame(zone):
        last = None
        for e in timeline:
            if e["zone"] == zone:
                last = e["frame"]
        return last

    def duration(zone):
        """区域时长 = 帧数 / fps。

        旧实现用 (last-first)/fps，单帧区域会得 0.0 s，于是"只有 1 帧预警"同时被判成
        compressed 和 skipped（定义冲突）。帧数口径既符合采样含义，也保证单帧 >0。
        """
        return len(_zone_frames(timeline, zone)) / float(fps)

    w_f, d_f = first_frame(ZONE_WARNING), first_frame(ZONE_DANGER)
    o_f, i_f = first_frame(ZONE_OCCURRENCE), first_frame(ZONE_IMPACT)
    oc_f = first_frame(ZONE_OCCLUDED)
    w_n, d_n, o_n = (len(_zone_frames(timeline, z)) for z in
                     (ZONE_WARNING, ZONE_DANGER, ZONE_OCCURRENCE))
    # 最晚反应点 (Latest Reaction Point, LRP)：最后一个"危险区"帧 —— 进入发生/撞击前，
    # 仍可用紧急动作规避的**最后时刻**；若无危险区，退而取最后一个预警区。
    # 附上该点的 TTC 与机动余量，把 LRP 从"一个帧号"升级为"帧号 + 还剩多少时间 + 还剩多少能力"。
    latest_reaction = None
    latest_reaction_ctx: Dict[str, Any] = {}
    for e in timeline:
        if e["zone"] == ZONE_DANGER:
            latest_reaction = e["frame"]
            latest_reaction_ctx = e
    if latest_reaction is None:
        for e in timeline:
            if e["zone"] == ZONE_WARNING:
                latest_reaction = e["frame"]
                latest_reaction_ctx = e
    _lf = latest_reaction_ctx.get("factors") or {}
    lrp_ttc = _lf.get("ttc_s")
    lrp_margin = _lf.get("maneuver_margin")
    # 峰值风险（0~1），用于量化整条交互的危险程度
    max_risk = max((e.get("risk_score") or 0.0 for e in timeline), default=0.0)
    event = ("collision" if i_f is not None else
             "near_miss" if o_f is not None else
             "avoid" if (d_f is not None or w_f is not None) else "none")
    dw, dd, do = duration(ZONE_WARNING), duration(ZONE_DANGER), duration(ZONE_OCCURRENCE)
    # 定义互斥（E0）：
    #   skipped   = 完全没有预警帧（直接进入危险/发生/撞击）；
    #   compressed = 有预警帧，但预警时长 <= 阈值（含单帧）。
    compressed = bool(w_n > 0 and dw <= float(params.get("warning_compressed_s", 0.3))
                      and (d_n > 0 or o_n > 0 or i_f is not None))
    skipped = bool(w_n == 0 and (d_n > 0 or o_n > 0 or i_f is not None))
    # ---- I7：改由 WCS 主导压缩判据 + 输出指标曲线（只在 v2 路径生效，保证 T1 逐字段不变）
    metrics = None
    if not bool(params.get("legacy_mode", True)):
        metrics = _timeline_metrics(timeline, fps, params)
        compressed = bool(metrics.get("compressed"))
        skipped = bool(metrics.get("skipped"))
    transitions = []
    prev = None
    for e in timeline:
        if e["zone"] != prev:
            transitions.append({"frame": int(e["frame"]), "zone": e["zone"]})
            prev = e["zone"]
    story = _make_story(w_f, d_f, o_f, i_f, oc_f, dw, dd, do, compressed, skipped, event)
    if metrics is not None:
        story += _metrics_story(metrics)
    stable_tl = _stable_timeline(timeline, int(params.get("zone_hysteresis_frames", 1) or 1))
    return {
        "actor": int(actor), "others": [int(o) for o in others], "fps": float(fps),
        "params": params, "timeline": stable_tl,
        "boundaries": {"warning_frame": w_f, "danger_frame": d_f,
                       "occurrence_frame": o_f, "collision_frame": i_f,
                       "latest_reaction_frame": latest_reaction},
        "summary": {
            "first_warning_frame": w_f, "first_danger_frame": d_f,
            "first_occurrence_frame": o_f, "collision_frame": i_f,
            "first_occluded_frame": oc_f,
            "latest_reaction_frame": latest_reaction,
            "latest_reaction": {"frame": latest_reaction, "ttc_s": lrp_ttc,
                                "maneuver_margin": lrp_margin},
            "zone_frames": {"warning": w_n, "danger": d_n, "occurrence": o_n},
            "zone_durations_s": {"warning": round(dw, 3), "danger": round(dd, 3),
                                 "occurrence": round(do, 3)},
            "max_risk_score": round(max_risk, 3),
            "compressed_warning": bool(compressed), "skipped_warning": bool(skipped),
            "transitions": transitions,
            "event": event, "story": story,
            **({"metrics": metrics} if metrics is not None else {}),
            **({"occlusion": _occlusion_summary(timeline, fps)} if _has_latent(timeline) else {}),
        },
    }


def _has_latent(timeline) -> bool:
    return any(e.get("binding") == "occluded_latent" for e in timeline)


def _occlusion_summary(timeline, fps: float) -> Dict[str, Any]:
    """`summary["occlusion"]`：遮挡潜风险的汇总（§I3 输出变化）。

    `ZONE_OCCLUDED` 在 v2 路径不再作为 zone 出现；改由这里给出
    "这段时间里，隐藏区域有多大概率藏着参与者"。
    """
    lat = [e for e in timeline if e.get("binding") == "occluded_latent"]
    if not lat:
        return {"p_emerge": 0.0, "n_phantoms": 0, "t_occluded": None,
                "frames": 0, "first_frame": None, "max_zone": None}
    confs = [float((e.get("confidence") or 0.0)) for e in lat]
    tocc = [float(e.get("t_occluded") or 0.0) for e in lat]
    order = {ZONE_SAFE: 0, ZONE_WARNING: 1, ZONE_DANGER: 2, ZONE_OCCURRENCE: 3, ZONE_IMPACT: 4}
    worst = max(lat, key=lambda e: order.get(e.get("zone"), -1))
    return {"p_emerge": round(max(confs), 4), "n_phantoms": int(max(e.get("n_phantoms") or 0 for e in lat)),
            "t_occluded": round(max(tocc), 3),
            "frames": len(lat), "first_frame": int(lat[0]["frame"]),
            "max_zone": worst.get("zone")}


def _pc_of_entry(e) -> float:
    """从一条 timeline 记录里取 p_c；缺字段时按"无已知约束"给 1.0，已接触给 0.0。

    为什么需要默认值：`impact` / `concluded` / 单参与者 / 位姿缺失这几类记录不经过
    `analyze_pair`，没有 decision。曲线必须与 timeline 等长（§I7 验收），
    所以这里显式补齐，而不是留 None 让下游自己猜。
    """
    if e.get("zone") == ZONE_IMPACT:
        return 0.0
    d = e.get("decision") or {}
    v = d.get("p_c")
    if v is None:
        k = d.get("kappa")
        return float(k) if k is not None else 1.0
    return float(v)


def _kappa_of_entry(e) -> float:
    """同上，取 κ；缺字段时给 1.0（可规避）。"""
    if e.get("zone") == ZONE_IMPACT:
        return 0.0
    d = e.get("decision") or {}
    v = d.get("kappa")
    return 1.0 if v is None else float(v)


def _timeline_metrics(timeline, fps: float, params) -> Dict[str, Any]:
    """I7 的指标与曲线：TAI / WCS / ORL / Temp + p_c、κ 曲线。

    定义（§3.2 / §I7）：
      t_warn = p_c 首次跌破 `1-eps` 的帧；
      t_occ  = 首次进入 occurrence（或已接触）的帧；
      WCS    = -(p_c[t_occ] - p_c[t_warn]) / (t_occ - t_warn)，单位 1/s；
      TAI    = (t_event - t_warn) / t_r，无量纲；
      ORL    = t_warn - t_shadow_onset（仅遮挡场景有值，秒；负数 = 遮挡出现前就预警了）。
    Temp 依赖可规避性场（I5），本期返回 None —— 场还没接上，不编一个假数。
    """
    fps = max(1e-6, float(fps))
    eps = float((params or {}).get("residual_risk_eps", 0.05))
    t_r = max(1e-6, float((params or {}).get("t_reaction_s", 0.7)))
    frames = [int(e["frame"]) for e in timeline]
    pc = [_pc_of_entry(e) for e in timeline]
    kp = [_kappa_of_entry(e) for e in timeline]

    t_warn = None
    for e, v in zip(timeline, pc):
        if v < 1.0 - eps:
            t_warn = int(e["frame"])
            break
    t_occ = None
    for e in timeline:
        if e.get("zone") in (ZONE_OCCURRENCE, ZONE_IMPACT):
            t_occ = int(e["frame"])
            break
    oc_frames = [int(e["frame"]) for e in timeline if e.get("zone") == ZONE_OCCLUDED]
    shadow_onset = oc_frames[0] if oc_frames else None

    wcs = None
    if t_warn is not None and t_occ is not None and t_occ > t_warn:
        i_w = frames.index(t_warn) if t_warn in frames else None
        i_o = frames.index(t_occ) if t_occ in frames else None
        if i_w is not None and i_o is not None:
            dt_s = (t_occ - t_warn) / fps
            wcs = -(pc[i_o] - pc[i_w]) / max(1e-6, dt_s)

    tai = None
    if t_warn is not None and t_occ is not None:
        tai = (t_occ - t_warn) / fps / t_r

    orl = None
    if t_warn is not None and shadow_onset is not None:
        orl = (t_warn - shadow_onset) / fps

    thr = float((params or {}).get("wcs_compress_threshold", 1.5))
    # 互斥（§1 的硬约束）：skipped = 没有可用的预警窗口；compressed = 有窗口但太短。
    # 只有 t_occ > t_warn 时窗口才存在，因此 t_warn==t_occ 一律落 skipped、wcs=None，
    # 否则会出现 compressed 与 skipped 同时为真（骨架约束被破坏）。
    skipped = bool(t_warn is None or (t_occ is not None and t_warn >= t_occ)
                   or (t_occ is not None and wcs is None))
    compressed = bool((not skipped) and wcs is not None and wcs >= thr)

    out = {
        "tai": None if tai is None else round(float(tai), 4),
        "wcs": None if wcs is None else round(float(wcs), 4),
        "orl": None if orl is None else round(float(orl), 4),
        "temp": None,
        "t_warn": t_warn, "t_occ": t_occ, "shadow_onset": shadow_onset,
        "t_warn_s": None if t_warn is None else round(t_warn / fps, 3),
        "t_occ_s": None if t_occ is None else round(t_occ / fps, 3),
        "warn_window_s": (None if (t_warn is None or t_occ is None)
                          else round((t_occ - t_warn) / fps, 3)),
        "compressed": compressed, "skipped": skipped,
        "eps": round(eps, 4),
    }
    if bool((params or {}).get("emit_curves", True)):
        out["p_c_curve"] = [[int(f), round(float(v), 4)] for f, v in zip(frames, pc)]
        out["kappa_curve"] = [[int(f), round(float(v), 4)] for f, v in zip(frames, kp)]
    return out


def _metrics_story(m: Dict[str, Any]) -> str:
    """把 I7 的连续指标讲成一句人话（§I7.3）。

    只在有预警窗口时追加；否则返回空串，避免给"全程安全"的时程加噪音。
    """
    if not m or m.get("t_warn") is None:
        return ""
    w = m.get("warn_window_s")
    if w is None:
        return ""
    curve = m.get("p_c_curve") or []
    p0 = p1 = None
    if curve:
        d = dict((int(f), float(v)) for f, v in curve)
        p0 = d.get(int(m["t_warn"]))
        if m.get("t_occ") is not None:
            p1 = d.get(int(m["t_occ"]))
    seg = " 预警窗口 %.1f s" % float(w)
    if p0 is not None and p1 is not None:
        seg += "，可规避性从 %.2f 跌到 %.2f" % (p0, p1)
    if m.get("wcs") is not None:
        seg += "（WCS=%.2f /s%s）" % (float(m["wcs"]),
                                     "，属于预警压缩" if m.get("compressed") else "")
    return seg + "。"


def _make_story(w_f, d_f, o_f, i_f, oc_f, dw, dd, do, compressed, skipped, event) -> str:
    if event == "none":
        return "全程安全，预测时域内未出现冲突或危险接近，无需干预。"
    seg = []
    if oc_f is not None:
        seg.append((oc_f, "参与者直到第 %d 帧才可见（遮挡/鬼探头）" % oc_f))
    if w_f is not None:
        seg.append((w_f, "预警区 第 %d 帧起，持续 %.1fs" % (w_f, dw)))
    if d_f is not None:
        seg.append((d_f, "危险区 第 %d 帧起，持续 %.1fs" % (d_f, dd)))
    if o_f is not None:
        seg.append((o_f, "发生区 第 %d 帧起，持续 %.1fs" % (o_f, do)))
    if i_f is not None:
        seg.append((i_f, "第 %d 帧发生接触" % i_f))
    seg.sort(key=lambda x: x[0])
    if not seg:
        return "无可读相态（参与者轨迹缺失）。"
    s = "，".join(txt for _, txt in seg) + "。"
    if skipped:
        s += " 预警区被完全跳过，直接进入危险/发生区——典型 corner case。"
    elif compressed:
        s += " 预警区被压缩到 %.1fs 以内——典型 corner case。" % dw
    return s


# --------------------------------------------------------------------------- 全局两两相态
def _tracks_at_frame(tm, f: int, include_ego: bool = True) -> List[int]:
    """该帧存在的所有动态物体（真实 + 合成，含主车 900000 与替换/新增物体）。"""
    tids = set()
    deleted = set(getattr(tm, "track_deleted", set()) or set())
    replaced = set(getattr(tm, "track_replaced", set()) or set())
    for tid, fm in (getattr(tm, "track_to_frames", {}) or {}).items():
        if int(f) in (fm or {}) and int(tid) not in deleted and int(tid) not in replaced:
            tids.add(int(tid))
    for sid, s in (getattr(tm, "synthetic_tracks", {}) or {}).items():
        if s.get("ego") and not include_ego:
            continue
        if int(f) in (s.get("poses") or {}):
            tids.add(int(sid))
    return sorted(tids)


def compute_pairwise_phases(tm, frames: List[int], fps: float,
                            params: Optional[Dict[str, Any]] = None,
                            max_pairs_per_frame: int = 40,
                            track_ids: Optional[List[int]] = None) -> Dict[int, List[Dict[str, Any]]]:
    """全局两两相态：在**指定的参与者集合**内做两两多阶段区域判定。

    Args:
        track_ids: 显式指定"哪些物体是车辆/参与者"；只在这些物体之间判定。
                   为 None（默认）时对**场景里所有物体**全局两两判定（不按类型过滤）。

    返回 {frame: [ {a, b, zone, binding, factors, risk_level, r_warning_m, r_danger_m,
                   pos_a, pos_b} ... ]}，只保留非 safe 的冲突对（按严重度降序，封顶）。
    """
    params = _prepare_params(params)
    frames = list(frames)
    tids = set()
    for f in frames:
        tids |= set(_tracks_at_frame(tm, f))
    if hasattr(tm, "prewarm_collision_shapes"):
        try:
            tm.prewarm_collision_shapes(sorted(tids))
        except Exception:  # noqa: BLE001
            pass
    shape_map = {}
    if hasattr(tm, "get_collision_shape"):
        try:
            shape_map = {int(t): tm.get_collision_shape(int(t)) for t in tids}
        except Exception:  # noqa: BLE001
            shape_map = {}
    mot, dims, cls = {}, {}, {}
    for tid in tids:
        mot[tid] = _motion_series(tm, tid, frames, fps)
        dims[tid] = _dims(tm, tid)
        cls[tid] = _class_of(dims[tid])

    # 参与者集合：显式指定用 track_ids；否则默认全局所有物体
    if track_ids:
        allowed = {int(t) for t in track_ids}
    else:
        allowed = set(tids)

    order = {ZONE_IMPACT: 5, ZONE_OCCURRENCE: 4, ZONE_DANGER: 3,
             ZONE_WARNING: 2, ZONE_OCCLUDED: 1}
    out: Dict[int, List[Dict[str, Any]]] = {}
    for f in frames:
        present = [t for t in _tracks_at_frame(tm, f) if t in allowed]
        priors = _learned_priors(tm, int(f), present, params) if present else None
        rows = []
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                ta, tb = present[i], present[j]
                pa_raw = tm.get_track_pose(ta, f)
                pb_raw = tm.get_track_pose(tb, f)
                if pa_raw is None or pb_raw is None:
                    continue
                pa = np.asarray(pa_raw, dtype=np.float64)
                pb = np.asarray(pb_raw, dtype=np.float64)
                # 空间距离过滤：多阶段区域是"接近过程"，超过 max_pair_distance_m 的对接 safe，
                # 也避免远处高速噪声轨迹被误判成冲突。
                if float(np.linalg.norm(pa[:3, 3] - pb[:3, 3])) > float(params["max_pair_distance_m"]):
                    continue
                va = mot[ta][1].get(int(f), np.zeros(3, dtype=np.float64))
                vb = mot[tb][1].get(int(f), np.zeros(3, dtype=np.float64))
                aa = mot[ta][2].get(int(f), np.zeros(3, dtype=np.float64))
                ab = mot[tb][2].get(int(f), np.zeros(3, dtype=np.float64))
                # 反应主体取速度更快的一方
                if float(np.linalg.norm(va)) >= float(np.linalg.norm(vb)):
                    a, b = ta, tb
                    r = analyze_pair(pa, va, aa, dims[ta], pb, vb, ab, dims[tb], cls[tb], params,
                                     shapes=(shape_map.get(ta), shape_map.get(tb)),
                                     evidence=_mode_evidence(mot[tb], int(f), pa, fps),
                                     prior=(priors or {}).get(int(tb)))
                else:
                    a, b = tb, ta
                    r = analyze_pair(pb, vb, ab, dims[tb], pa, va, aa, dims[ta], cls[ta], params,
                                     shapes=(shape_map.get(tb), shape_map.get(ta)),
                                     evidence=_mode_evidence(mot[ta], int(f), pb, fps),
                                     prior=(priors or {}).get(int(ta)))
                if r["zone"] in (ZONE_SAFE, ZONE_NA):
                    # 全局模型只报"接近过程"的三区 + 险情；"已接触"（impact）由碰撞关键帧单独标，
                    # 否则 raw 场景里行人贴着车、重复跟踪等静态重叠会被当成"撞击"（噪声极大）。
                    continue
                if r["zone"] == ZONE_IMPACT and not track_ids:
                    continue
                if r.get("binding") == "near_miss" and not track_ids:
                    # 全局概览只保留"真的会撞 / 需要制动"的冲突对；"擦过"(<3m)在密集场景里
                    # 太多（相邻车道、行人贴着车），单条事故时程里已保留，这里去掉去噪。
                    # 但用户显式选了一对物体时必须保留，否则会出现"事故两人全程安全"的假象。
                    continue
                fac = r.get("factors") or {}
                vc = float(fac.get("closing_speed_mps") if fac.get("closing_speed_mps") is not None
                           else (fac.get("relative_speed_mps") or 0.0))
                rw, rd = _envelope_radii(vc, params)
                pa_full = np.asarray(tm.get_track_pose(a, f), dtype=np.float64)
                pb_full = np.asarray(tm.get_track_pose(b, f), dtype=np.float64)
                ca = pa_full[:3, 3]
                cb = pb_full[:3, 3]
                # 包络放在排序/截断之后，只给最严重的 max_envelope_pairs 对算，
                # 避免在 25 帧 × 40 对的窗口里把每条射线都算一遍。
                # 横向阶段距离：以反应主体 a 的车头为基准，+right / -left。
                # 用于把方向性区域在"对方车所在的一侧"画宽，而不是始终画一个
                # 与横向距离无关的对称椭圆。
                ha = pa_full[:3, 2].copy(); ha[1] = 0.0
                hn = float(np.linalg.norm(ha))
                lat_signed = 0.0
                if hn > 1e-6:
                    ha /= hn
                    right_a = np.array([ha[2], -ha[0]], dtype=np.float64)
                    lat_signed = float(np.dot((cb - ca)[[0, 2]], right_a))
                lat_clear = float(fac.get("lateral_clearance_m") or
                                  _lateral_clearance(dims[a], dims[b], params))
                rows.append({
                    "a": int(a), "b": int(b), "zone": r["zone"], "binding": r["binding"],
                    "factors": fac, "risk_level": r["risk_level"],
                    "risk_score": r.get("risk_score"), "decision": r.get("decision"),
                    "envelope": None,
                    "r_warning_m": rw, "r_danger_m": rd,
                    "lateral_offset_m": round(lat_signed, 3),   # +right / -left
                    "lateral_abs_m": round(abs(lat_signed), 3),
                    "lateral_clearance_m": round(lat_clear, 3),
                    "heading_a": [round(float(ha[0]), 4), round(float(ha[2]), 4)],
                    "pos_a": [float(x) for x in ca],
                    "pos_b": [float(x) for x in cb],
                })
        rows.sort(key=lambda x: -order.get(x["zone"], 0))
        rows = rows[:max_pairs_per_frame]
        if bool(params.get("emit_envelope", False)) and rows:
            _n_env = max(0, int(params.get("max_envelope_pairs", 3)))
            if track_ids:
                # 用户显式选中一对/几对时，全部算，保证点开谁就看到谁的新包络
                _n_env = len(rows)
            for _row in rows[:_n_env]:
                _a, _b = int(_row["a"]), int(_row["b"])
                _pa = np.asarray(tm.get_track_pose(_a, f), dtype=np.float64)
                _pb = np.asarray(tm.get_track_pose(_b, f), dtype=np.float64)
                _va = mot[_a][1].get(int(f), np.zeros(3, dtype=np.float64))
                _vb = mot[_b][1].get(int(f), np.zeros(3, dtype=np.float64))
                _row["envelope"] = _maneuver_envelope_fields(
                    _pa, _va, dims[_a], _pb, _vb, dims[_b], cls[_b], params)
        out[int(f)] = rows
    return out


# --------------------------------------------------------------------------- 规避控制（为 AD 训练提供"每阶段该做什么反应"）
_ZONE_SEV = {ZONE_SAFE: 0, ZONE_WARNING: 1, ZONE_DANGER: 2,
             ZONE_OCCURRENCE: 3, ZONE_IMPACT: 4, ZONE_OCCLUDED: -1, ZONE_NA: -2}


def _local_write_pose(tm, tid, f, pose) -> bool:
    """把一帧位姿写回 TM；返回是否**真的写进去了**。

    这里踩过一个坑：原实现只有 `set_synthetic_pose` / `set_track_pose` 两条路，
    外面套 `except: pass`。于是只读 TM（`SceneTM`、测试夹具 `CaseTM`）上
    **规避动作静默无效**——`apply_evasion` 报告"施加了转向 3.5 m"，
    但轨迹 x 一直是 0，随后 `after=impact`，看起来像"规避失败"，其实是根本没写。
    现在：两条 setter 都试；再不行就直接写 `synthetic_tracks[tid]["poses"][f]`；
    仍然失败且 `_ENV_DEBUG_RAISE` 时抛错（不静默）。
    """
    pose = np.asarray(pose, dtype=np.float32)
    tid_i, f_i = int(tid), int(f)
    is_syn = True
    try:
        is_syn = bool(tm.is_synthetic(tid_i))
    except Exception:  # noqa: BLE001
        is_syn = False
    for name, need_syn in (("set_synthetic_pose", True), ("set_track_pose", False)):
        fn = getattr(tm, name, None)
        if fn is None or (need_syn and not is_syn):
            continue
        try:
            fn(tid_i, f_i, pose)
            return True
        except Exception:  # noqa: BLE001
            continue
    # 兜底：直接写只读 TM 的 synthetic_tracks（评测/测试路径都走这里）
    try:
        spec = (getattr(tm, "synthetic_tracks", {}) or {}).get(tid_i)
        if isinstance(spec, dict) and isinstance(spec.get("poses"), dict):
            spec["poses"][f_i] = np.asarray(pose, dtype=np.float64)
            return True
    except Exception:  # noqa: BLE001
        pass
    if _ENV_DEBUG_RAISE:
        raise RuntimeError("写回位姿失败：tm=%r tid=%s frame=%s" % (type(tm).__name__, tid_i, f_i))
    return False


def _pose_with_center(base, center):
    p = np.array(base, dtype=np.float32).copy()
    p[0, 3], p[1, 3], p[2, 3] = float(center[0]), float(center[1]), float(center[2])
    return p


def _ground_right(head):
    """航向的右向量（世界 XZ 平面）。"""
    h = np.asarray(head, dtype=np.float64)
    return np.array([h[2], 0.0, -h[0]], dtype=np.float64)


def _heading_unit(va):
    v = np.asarray(va, dtype=np.float64)
    h = np.array([v[0], 0.0, v[2]])
    n = float(np.linalg.norm(h))
    return h / n if n > 1e-6 else np.array([0.0, 0.0, 1.0])


def _brake_evasion(tm, actor, frames, fps, begin_frame, decel, va, t_reaction=0.0,
                   jerk=0.0):
    """沿当前航向以恒定减速度制动（标准 AEB 原语），改写 actor 从 begin_frame 起的轨迹。

    **反应延迟 t_reaction**：反应期内保持原速，之后才开始制动——这与 `min_required_deceleration`
    里"反应 t_r 后再以 a 制动"的假设严格一致，保证"模型说不可规避(occurrence)"与
    "规避后仍相撞"的口径一致（不会出现"发生区却规避成功"的自相矛盾）。
    """
    spd = float(np.linalg.norm(va))
    if spd < 1e-3:
        return
    head = _heading_unit(va)
    pose0 = tm.get_track_pose(int(actor), int(begin_frame))
    if pose0 is None:
        return
    pose0 = np.asarray(pose0, dtype=np.float64)
    c0 = pose0[:3, 3].copy()
    t_r = max(0.0, float(t_reaction))
    a = max(1e-6, float(decel))
    j = max(0.0, float(jerk))
    t_b = (a / j) if j > 1e-9 else 0.0            # 建立时间
    d_ramp = spd * t_b - j * t_b ** 3 / 6.0       # 建立段走过的距离
    v1 = max(0.0, spd - 0.5 * j * t_b * t_b)      # 建立段结束时的速度
    d_brake = v1 * v1 / (2.0 * a)                 # 匀速减速段距离
    d_react = spd * t_r
    for f in frames:
        if int(f) < int(begin_frame):
            continue
        t = (int(f) - int(begin_frame)) / float(fps)
        if t <= t_r:
            d = spd * t
        else:
            tb = t - t_r
            if tb <= t_b:
                # 建立段：a(τ)=jτ
                d = d_react + spd * tb - j * tb ** 3 / 6.0
            else:
                dt2 = tb - t_b
                d = d_react + d_ramp + min(v1 * dt2 - 0.5 * a * dt2 * dt2, d_brake)
        c = c0 + head * d
        c[1] = c0[1]
        _local_write_pose(tm, actor, int(f), _pose_with_center(pose0, c))


def _steer_evasion(tm, actor, frames, fps, begin_frame, va, lateral, direction=None,
                   dur=0.8, t_reaction=0.0):
    """横向 smoothstep 变道（转向避让）：纵向保持原速，横向在 `dur` 秒内平移 `lateral`。

    平滑曲线用 smoothstep（C¹ 连续，位移/速度/加速度都连续），这是转向避让的标准
    横移剖面；`dur` 由"在 TTC−t_r 内完成横移"反推，保证在接触前完成避让。
    `t_reaction` 是反应延迟：反应期内保持原速、不横移，之后才开始变道。
    """
    head = _heading_unit(va)
    if direction is None:
        direction = _ground_right(head)
    else:
        direction = np.asarray(direction, dtype=np.float64)
        direction[1] = 0.0
    spd = float(np.linalg.norm(va))
    pose0 = tm.get_track_pose(int(actor), int(begin_frame))
    if pose0 is None:
        return
    pose0 = np.asarray(pose0, dtype=np.float64)
    c0 = pose0[:3, 3].copy()
    dur = max(0.2, float(dur))
    t_r = max(0.0, float(t_reaction))
    for f in frames:
        if int(f) < int(begin_frame):
            continue
        t = (int(f) - int(begin_frame)) / float(fps)
        if t <= t_r:
            u = 0.0
        else:
            u = min(1.0, (t - t_r) / dur)
        sm = u * u * (3.0 - 2.0 * u)      # smoothstep
        c = c0 + head * (spd * t) + direction * (float(lateral) * sm)
        c[1] = c0[1]
        _local_write_pose(tm, actor, int(f), _pose_with_center(pose0, c))


def apply_evasion_safe(tm, actor, others, frames, fps, params=None, action="auto",
                       max_tries: int = 2, **kwargs):
    """带**回滚重试**的规避控制：不允许"为了躲前面而撞了后面"。

    为什么需要它：实测发现闭环规避在 `waymo_eval_14_opt/017` 上把 ego 撞上了
    **后方 s=-4.5 m** 的对象——硬刹导致追尾。`apply_evasion` 只复核与"冲突对象"
    是否还撞，不检查动作是否制造了**新的**碰撞。

    做法（模型无关，可测）：
      1. 先记下动作前与所有参与者的碰撞集合 `pre_hits`；
      2. 试默认动作 → 记 `post_hits` → **回滚**；
      3. 若 `post_hits - pre_hits` 非空，换另一种机动（brake ↔ steer）再试一次；
      4. 取"新碰撞更少、其次 after_zone 更低"的那个，真实施加（不回滚）。

    `max_tries` 上限 2（两个机动族）；返回里带 `created_collisions` 与 `tried` 明细。
    """
    actor = int(actor)
    others = [int(o) for o in others if int(o) != actor]
    frames = [int(f) for f in frames]
    params = _prepare_params(params)

    def _hits() -> set:
        out = set()
        for o in others:
            try:
                if _pair_collides_extended(tm, actor, o, frames, fps):
                    out.add(int(o))
            except Exception:  # noqa: BLE001
                continue
        return out

    pre_hits = _hits()

    def _try(act: str):
        backup = {f: tm.get_track_pose(actor, f) for f in frames}
        try:
            res = apply_evasion(tm, actor, others, frames, fps, params=params, action=act,
                                **kwargs)
            post = _hits()
        finally:
            for f, pz in backup.items():
                if pz is not None:
                    _local_write_pose(tm, actor, f, pz)
        created = post - pre_hits
        return res, created

    order = [action]
    if str(action) == "auto":
        order = ["auto"]
    tried = []
    best = None
    for act in order:
        res, created = _try(act)
        tried.append({"action": act, "after_zone": res.get("after_zone"),
                      "maneuver": (res.get("maneuver") or {}).get("type"),
                      "created": sorted(int(x) for x in created)})
    res0, created0 = _try(order[0])
    best = (res0, created0, order[0])
    if created0 and max_tries > 1:
        alt = "steer" if (res0.get("maneuver") or {}).get("type") == "brake" else "brake"
        res1, created1 = _try(alt)
        tried.append({"action": alt, "after_zone": res1.get("after_zone"),
                      "maneuver": (res1.get("maneuver") or {}).get("type"),
                      "created": sorted(int(x) for x in created1)})
        ord_z = _ZONE_ORDER
        better = (len(created1) < len(created0)) or (
            len(created1) == len(created0)
            and ord_z.get(res1.get("after_zone"), 9) < ord_z.get(res0.get("after_zone"), 9))
        if better:
            best = (res1, created1, alt)
    # 真实施加选中的那个（不回滚）
    res, _created = best[0], best[1]
    apply_evasion(tm, actor, others, frames, fps, params=params, action=best[2], **kwargs)
    out = dict(res)
    out["chosen_action"] = best[2]
    out["created_collisions"] = sorted(int(x) for x in best[1])
    out["tried"] = tried
    return out


def _recompute_zone(tm, actor, others, frames, fps, params, occlusion=None):
    """规避动作施加后，**逐帧**重算整段窗口的相态，报告最严重的一帧。

    旧实现只看 f0：动作刚施加、还没产生位移，f0 必然仍是原来的危险区，于是
    `after_zone` 永远等于 `before_zone`，看起来"规避无效"。规避成功与否要看整段窗口。
    返回 (worst_zone, binding_at_worst, worst_frame)。
    """
    frames = [int(f) for f in frames]
    if not frames:
        return ZONE_NA, None, None
    dims_actor = _dims(tm, int(actor))
    _, vel_actor, acc_actor = _motion_series(tm, int(actor), frames, fps)
    mot = {int(o): _motion_series(tm, int(o), frames, fps) for o in others}
    dims = {int(o): _dims(tm, int(o)) for o in others}
    cls = {int(o): _class_of(dims[o]) for o in others}
    worst_zone, worst_binding, worst_frame = ZONE_SAFE, None, None
    final_zone, final_binding, final_frame = ZONE_SAFE, None, None
    for f in frames:
        pa = tm.get_track_pose(int(actor), f)
        if pa is None:
            continue
        pa = np.asarray(pa, dtype=np.float64)
        va = vel_actor.get(f, np.zeros(3, dtype=np.float64))
        aa = acc_actor.get(f, np.zeros(3, dtype=np.float64))
        # 预测时域不要越过评估窗口，否则"动作后仍相撞"会把窗口结束后的预测冲突算进来
        p_f = dict(params)
        p_f["horizon_s"] = max(0.2, (float(frames[-1]) - float(f)) / float(fps))
        _om = dict(occlusion or {})
        _onset = {int(o): 0 for o, fv in _om.items() if int(fv) > 0}
        _pri = _learned_priors(tm, int(f), [int(actor)] + [int(o) for o in others], p_f)
        best = _best_of_others(tm, int(actor), pa, va, aa, dims_actor, others, mot, dims, cls,
                               p_f, _om, f, occ_onset=_onset, fps=float(fps), priors=_pri)
        final_zone, final_binding, final_frame = best["zone"], best.get("binding"), f
        if _ZONE_ORDER.get(best["zone"], 0) > _ZONE_ORDER.get(worst_zone, 0):
            worst_zone, worst_binding, worst_frame = best["zone"], best.get("binding"), f
    return final_zone, final_binding, final_frame, worst_zone


def _pair_collides_window(tm, a, b, frames) -> bool:
    """窗口内两物体是否有任何一帧发生接触（用于判断"规避后是否还相撞"）。

    碰撞后 `separate_pair` 会把两车推到"零间隙 + 容差"，此时 SAT 判为"分离"；所以这里
    把包围盒在宽/长方向各外扩 tol，用"接触 + 容差"来识别"确实相撞过"。
    """
    if a is None or b is None:
        return False
    tol = 0.2
    da = _dims(tm, int(a))
    db = _dims(tm, int(b))
    da_inf = [da[0] + tol, da[1], da[2] + tol]
    db_inf = [db[0] + tol, db[1], db[2] + tol]
    for f in frames:
        pa = tm.get_track_pose(int(a), int(f))
        pb = tm.get_track_pose(int(b), int(f))
        if pa is None or pb is None:
            continue
        with _shape_ctx(tm, a, b, margin=0.2):
            if _contact(np.asarray(pa, np.float64), da_inf, np.asarray(pb, np.float64), db_inf):
                return True
    return False


def _pair_collides_extended(tm, a, b, frames, fps: float, extra_s: float = 4.0) -> bool:
    """窗口内 + 窗口后按匀速外推，是否还会接触。

    仅看 2.4 s 窗口会把“制动后停住、对方 2.7 s 才撞上来”误判成规避成功。
    这里把最后一帧的速度外推 `extra_s` 秒，避免“窗口截断”造成的假阳性。
    """
    if _pair_collides_window(tm, a, b, frames):
        return True
    if a is None or b is None:
        return False
    frames = [int(f) for f in frames]
    f1 = frames[-1]
    f0 = frames[-2] if len(frames) >= 2 else f1
    dt = max(1, f1 - f0) / float(fps)
    pa = tm.get_track_pose(int(a), f1)
    pb = tm.get_track_pose(int(b), f1)
    pa0 = tm.get_track_pose(int(a), f0)
    pb0 = tm.get_track_pose(int(b), f0)
    if pa is None or pb is None:
        return False
    pa = np.asarray(pa, np.float64)
    pb = np.asarray(pb, np.float64)
    va = ((pa[:3, 3] - np.asarray(pa0, np.float64)[:3, 3]) / dt) if pa0 is not None else np.zeros(3)
    vb = ((pb[:3, 3] - np.asarray(pb0, np.float64)[:3, 3]) / dt) if pb0 is not None else np.zeros(3)
    va[1] = vb[1] = 0.0
    da, db = _dims(tm, int(a)), _dims(tm, int(b))
    for k in range(1, int(extra_s * fps) + 1):
        t = k / float(fps)
        qa = pa.copy()
        qb = pb.copy()
        qa[:3, 3] += va * t
        qb[:3, 3] += vb * t
        with _shape_ctx(tm, a, b, margin=0.2):
            if _contact(qa, da, qb, db):
                return True
    return False


def _maneuver_decision(before_zone, a_brake_req, a_lat_req, cap_brake, cap_lat,
                       margin_brake, margin_lat, action, steer_penalty=0.15,
                       combo=None):
    """能力包络上的**风险加权最小成本**机动决策（可解释、可写论文）。

    对每个机动定义"努力比" e = 1 - μ = 所需 / 能力，再加**机动风险惩罚**：

        cost_brake = e_brake
        cost_steer = e_lat + c_steer          (c_steer ≥ 0)

    其中 c_steer 是**换道风险惩罚**：转向要横向进入相邻车道交通，风险和不确定性高于"在本车道
    内减速"，所以只有在"转向明显更省力（cost 更低）"或"制动不可行"时才选转向。这与真实
    AEB"制动优先、转向兜底"的分级响应一致，也是把"可解释的工程偏好"显式写进目标函数的做法。

    取 cost 更小者；两者都不行（e>1 或需求=∞）即不可避免碰撞态 ICS → 全力制动最小化 Δv。
    返回 (action, 原则说明)。
    """
    if action != "auto":
        return action, "外部显式指定机动：%s" % action
    if before_zone in (ZONE_SAFE, ZONE_NA, ZONE_IMPACT, ZONE_OCCLUDED):
        return "none", "处于【%s】阶段，无需规避（无预测冲突/已接触/不可见）" % before_zone
    brake_ok = a_brake_req is not None and 0.0 < float(a_brake_req) <= float(cap_brake)
    steer_ok = a_lat_req is not None and float(a_lat_req) <= float(cap_lat)
    combo_ok = bool(combo and combo.get("feasible"))
    if before_zone == ZONE_OCCURRENCE or (not brake_ok and not steer_ok and not combo_ok):
        return "brake", "发生区（ICS）：制动、转向与组合机动都不可解 → 全力制动最小化 Δv"
    if not brake_ok and not steer_ok and combo_ok:
        return "combo", ("单方向都不可行，但组合机动可行：纵向 a_long=%.2f 与横向 a_lat=%.2f "
                         "落在能力包络 (|a_long|/b_x)^p+(|a_lat|/b_y)^p ≤ 1 之内 → 一边制动一边转向"
                         % (float(combo["a_x_mps2"]), float(combo["a_lat_mps2"])))

    def _cost(ok, margin, penalty):
        return (1.0 - float(margin) + float(penalty)) if (ok and margin is not None) else float("inf")
    cost_brake = _cost(brake_ok, margin_brake, 0.0)
    cost_steer = _cost(steer_ok, margin_lat, float(steer_penalty))
    pick = "brake" if cost_brake <= cost_steer else "steer"
    return pick, ("风险加权最小成本：cost_brake=%s vs cost_steer=%s（含换道风险惩罚 c_steer=%.2f）→ %s"
                  % ("∞" if cost_brake == float("inf") else round(cost_brake, 3),
                     "∞" if cost_steer == float("inf") else round(cost_steer, 3),
                     float(steer_penalty), pick))


def apply_evasion(tm, actor, others, frames, fps, params=None, action="auto",
                  steer_lateral_m=None, safety_factor=1.15, steer_penalty=0.15,
                  controller="open_loop", occlusion=None, **control_kwargs):
    """对某辆车执行**规避控制**：由多阶段模型直接给出"每阶段该做什么、做多少"的最优动作，
    改写其轨迹并验证是否规避成功——这正是自动驾驶训练时要学的响应策略。

    ``controller``：
      - ``open_loop``（默认，兼容旧接口）：按 f0 的需求算出动作量，整段执行一次；
      - ``closed_loop`` / ``mpc``：交给 ``evasion_control`` 的自行车模型 + 执行器约束 +
        滚动时域多候选控制器，逐帧重算动作。后者物理可执行、能反馈修正。

    与旧版相比（open_loop 分支也保留）：
      - **制动量 = 精确所需 a_long × 安全系数**（二分精确解），而不是一刀切用 a_comfort / a_emerg；
      - **转向量 = OBB 感知的横向净空**（宽度和，而非车长和），转向时长由 `TTC - t_r` 反推；
      - **主机动选择 = 风险加权最小成本**（努力比 + 换道风险惩罚，制动优先）。

    阶段 → 反应：
      warning    → 舒适制动（精确 a*，≤ a_comfort）或转向
      danger     → 紧急制动（精确 a*，≤ cap_brake）或转向
      occurrence → 全力制动（不可避免碰撞态，最小化 Δv）
      impact     → 无动作

    返回 {ok, action, maneuver, plan, before_zone, after_zone, before_collides,
          after_collides, avoided, crash_avoided, story, ...}。
    """
    params = _prepare_params(params)
    frames = [int(f) for f in frames]
    # 预测时域不能超过评估窗口：否则"窗口结束后才发生的碰撞"不会被 _pair_collides_window 看到，
    # 却会让判据给出 occurrence，造成"判据说不可避免、规避却成功"的假象。
    _window_s = max(0.5, (frames[-1] - frames[0]) / float(fps))
    params["horizon_s"] = min(float(params.get("horizon_s", 4.0)), _window_s)
    f0 = int(frames[0])
    actor = int(actor)
    others = [int(o) for o in others if int(o) != actor]

    if str(controller).lower() in ("closed_loop", "mpc", "receding_horizon"):
        import evasion_control
        return evasion_control.apply_closed_loop(
            tm, actor, others, frames, fps, params=params, action=action,
            steer_lateral_m=steer_lateral_m, safety_factor=safety_factor,
            steer_penalty=steer_penalty, occlusion=occlusion, **control_kwargs)

    pa = tm.get_track_pose(actor, f0)
    if pa is None:
        return {"ok": False, "reason": "actor 在起始帧无位姿"}
    pa = np.asarray(pa, dtype=np.float64)
    dims_actor = _dims(tm, actor)
    _, vel_actor, acc_actor = _motion_series(tm, actor, frames, fps)
    mot = {o: _motion_series(tm, o, frames, fps) for o in others}
    dims = {o: _dims(tm, o) for o in others}
    cls = {o: _class_of(dims[o]) for o in others}
    va = vel_actor.get(f0, np.zeros(3, dtype=np.float64))
    aa = acc_actor.get(f0, np.zeros(3, dtype=np.float64))
    # **遮挡必须透传**：否则控制器完全看不到"阴影里可能有的车"，
    # 幽灵预警只停留在分级层，进不了规避决策（实测：ghost 场景在揭露前 controller 什么都不做）。
    _occ_map = dict(occlusion or {})
    # `occ_onset`：窗口起点就是"已经看不见"的起点，所以 t_occluded 从 frames[0] 起算。
    # 不传的话 `_occluded_candidate` 会取 t_occ=0 → p_emerge=0 → 幽灵被门限拒掉，
    # 表现为"规避路径完全看不到遮挡风险"（实测 ghost 场景 before=safe）。
    # 语义：`occlusion[o]` 是"**第一次可见**的帧"，所以 o 在此之前一直不可见 →
    # 已遮挡时长的起点是**场景起点 0**，不是规避窗口起点。
    # 用窗口起点会让窗口第一帧 t_occ=0 → p_emerge=0 → 幽灵被门限拒掉。
    _occ_onset = {int(o): 0 for o, fv in _occ_map.items() if int(fv) > 0}
    best = _best_of_others(tm, int(actor), pa, va, aa, dims_actor, others, mot, dims, cls,
                           params, _occ_map, f0, occ_onset=_occ_onset, fps=float(fps))
    before_zone = best["zone"]
    binding = best.get("binding") or "brake"
    worst_other = best.get("other")
    if worst_other is None:
        # f0 无冲突时，仍要找出窗口内会相撞的对方，否则开环基线会把"f0 安全、
        # 之后才冲突"的样本误判为无冲突（规避成功率被高估）。
        for o in others:
            if _pair_collides_extended(tm, actor, o, frames, fps):
                worst_other = o
                break
    fac = best.get("factors") or {}
    before_collides = _pair_collides_extended(tm, actor, worst_other, frames, fps)
    if before_collides and before_zone == ZONE_SAFE:
        # 同闭环：先按预警区尝试平滑制动，失败再由闭环兜底。
        before_zone, binding = ZONE_WARNING, "brake"

    params = _pair_params(params, dims_actor)      # 规避动作按主车自身能力上限定
    cap_brake = float(params["cap_brake_mps2"])
    cap_lat = float(params["cap_lat_mps2"])
    a_brake_req = fac.get("a_brake_mps2")
    a_lat_req = fac.get("a_lat_mps2")
    clearance = fac.get("lateral_clearance_m") or float(params["lane_width_m"])
    ttc = fac.get("ttc_s")
    margin_brake = fac.get("margin_brake")
    margin_lat = fac.get("margin_lat")
    v_rel_before = float(fac.get("delta_v_mps") or 0.0)

    _combo = (best.get("decision") or {}).get("combo_maneuver")
    if action == "auto" and binding == "combo" and _combo:
        action, principle = "combo", ("按组合机动执行：纵向 a_long=%.2f + 横向 a_lat=%.2f"
                                      % (float(_combo["a_x_mps2"]), float(_combo["a_lat_mps2"])))
    else:
        action, principle = _maneuver_decision(
            before_zone, a_brake_req, a_lat_req, cap_brake, cap_lat,
            margin_brake, margin_lat, action, steer_penalty=float(steer_penalty), combo=_combo)

    maneuver = {"type": "none"}
    a_applied = None
    lateral_applied = None
    dur_steer = None
    if action == "brake":
        if a_brake_req is not None and float(a_brake_req) > 0:
            a_applied = round(min(float(a_brake_req) * float(safety_factor), cap_brake), 3)
        else:
            a_applied = round(cap_brake, 3)   # occurrence / 无解：全力制动
        _jerk = float(params.get("brake_buildup_jerk_mps3", 20.0)) \
            if bool(params.get("use_brake_buildup", True)) else 0.0
        _brake_evasion(tm, actor, frames, fps, f0, a_applied, va,
                       t_reaction=float(params["t_reaction_s"]), jerk=_jerk)
        maneuver = {"type": "brake", "decel_mps2": a_applied}
    elif action == "combo":
        # 先量化纵向用量，再按"制动把可用时间延长之后的横向需求"完成横移
        ax = round(min(float(_combo["a_x_mps2"]) * float(safety_factor), cap_brake), 3)
        _jerk = float(params.get("brake_buildup_jerk_mps3", 20.0)) \
            if bool(params.get("use_brake_buildup", True)) else 0.0
        _brake_evasion(tm, actor, frames, fps, f0, ax, va,
                       t_reaction=float(params["t_reaction_s"]), jerk=_jerk)
        lat = float(steer_lateral_m or clearance)
        _tc = float(_combo.get("t_contact_s") or 0.0)
        t_avail = (_tc - float(params["t_reaction_s"])) if _tc > 0 else 1.0
        dur_steer = float(min(1.5, max(0.3, 0.8 * t_avail))) if t_avail > 0 else 0.8
        _steer_evasion(tm, actor, frames, fps, f0, va, lat, dur=dur_steer,
                       t_reaction=float(params["t_reaction_s"]))
        a_applied, lateral_applied = ax, round(lat, 3)
        maneuver = {"type": "combo", "decel_mps2": ax, "lateral_m": lateral_applied,
                    "dur_s": round(dur_steer, 3)}
    elif action == "steer":
        lat = float(steer_lateral_m or clearance)
        t_avail = (float(ttc) - float(params["t_reaction_s"])) if ttc is not None else 1.0
        dur_steer = float(min(1.2, max(0.3, 0.8 * t_avail))) if t_avail > 0 else 0.8
        _steer_evasion(tm, actor, frames, fps, f0, va, lat, dur=dur_steer,
                       t_reaction=float(params["t_reaction_s"]))
        lateral_applied = round(lat, 3)
        maneuver = {"type": "steer", "lateral_m": lateral_applied, "dur_s": round(dur_steer, 3)}

    after_zone, after_binding, after_frame, after_worst_zone = _recompute_zone(
        tm, actor, others, frames, fps, params, _occ_map)
    after_collides = _pair_collides_extended(tm, actor, worst_other, frames, fps)
    if after_collides:
        after_zone, after_worst_zone = ZONE_IMPACT, ZONE_IMPACT
    avoided = bool(before_collides and not after_collides)
    crash_avoided = avoided
    near_miss_improved = bool(
        not before_collides and _ZONE_ORDER.get(after_worst_zone, 0) < _ZONE_ORDER.get(before_zone, 0))
    conflict_before = before_zone in (ZONE_WARNING, ZONE_DANGER, ZONE_OCCURRENCE)
    mitigated = bool(before_collides and after_collides and after_zone == ZONE_IMPACT
                     and before_zone == ZONE_OCCURRENCE)

    plan = {
        "zone": before_zone, "binding": binding, "worst_other": worst_other,
        "a_brake_req_mps2": None if a_brake_req is None else round(float(a_brake_req), 3),
        "a_lat_req_mps2": None if a_lat_req is None else round(float(a_lat_req), 3),
        "lateral_clearance_m": round(float(clearance), 3),
        "ttc_s": None if ttc is None else round(float(ttc), 3),
        "margin_brake": margin_brake, "margin_lat": margin_lat,
        "delta_v_before_mps": round(v_rel_before, 3),
        "chosen": action,
        "a_applied_mps2": a_applied,
        "lateral_applied_m": lateral_applied,
        "steer_dur_s": dur_steer,
        "principle": principle,
        "controller": "open_loop",
        "conflict_before": bool(conflict_before),
        "after_worst_frame": after_frame,
    }

    zl = {ZONE_SAFE: "安全", ZONE_WARNING: "预警", ZONE_DANGER: "危险",
          ZONE_OCCURRENCE: "发生", ZONE_IMPACT: "撞击"}
    mdesc = maneuver["type"]
    if maneuver["type"] == "brake":
        mdesc = "制动 %.2f m/s²" % maneuver["decel_mps2"]
    elif maneuver["type"] == "steer":
        mdesc = "转向避让 %.2f m（%.1fs 内完成）" % (maneuver["lateral_m"], maneuver["dur_s"])
    elif maneuver["type"] == "combo":
        mdesc = "制动 %.2f m/s² + 横移 %.2f m" % (maneuver["decel_mps2"], maneuver["lateral_m"])
    if action == "none":
        if before_collides:
            outcome = "未动作（f0 判据为安全，但窗口内会相撞；开环控制不预判）"
        else:
            outcome = "无需规避（%s 阶段）" % zl.get(before_zone, before_zone)
    elif crash_avoided:
        outcome = "规避成功（窗口内不再相撞）"
    elif before_zone == ZONE_OCCURRENCE and after_collides:
        outcome = "已最小化损失（发生区不可避免，只能降低 Δv）"
    elif before_collides and after_collides:
        outcome = "未规避（仍相撞）"
    elif near_miss_improved:
        outcome = "险情缓解（窗口内最严重区域由 %s 降为 %s）" % (
            zl.get(before_zone, before_zone), zl.get(after_zone, after_zone))
    elif not before_collides:
        outcome = "本无接触冲突"
    else:
        outcome = "未改善"
    story = "在【%s】阶段对 T%d 施加【%s】：%s" % (
        zl.get(before_zone, before_zone), actor, mdesc, outcome)
    return {"ok": True, "actor": actor, "action": action, "maneuver": maneuver,
            "plan": plan,
            "before_zone": before_zone, "after_zone": after_zone,
            "after_worst_zone": after_worst_zone,
            "before_binding": binding, "after_binding": after_binding,
            "after_worst_frame": after_frame,
            "before_collides": bool(before_collides), "after_collides": bool(after_collides),
            "avoided": avoided, "crash_avoided": crash_avoided,
            "near_miss_improved": near_miss_improved, "mitigated": mitigated,
            "conflict_before": bool(conflict_before),
            "story": story,
            "metrics": {"max_decel": float(a_applied or 0.0),
                        "max_lat_accel": (round(6.0 * float(lateral_applied) / max(0.04, float(dur_steer) ** 2), 3)
                                          if lateral_applied and dur_steer else 0.0),
                        "max_jerk": float(params.get("brake_buildup_jerk_mps3", 20.0)) if a_applied else 0.0,
                        "min_pred_distance": None, "pred_collided_any": bool(after_collides)}}
