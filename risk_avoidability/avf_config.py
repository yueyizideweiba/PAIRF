# -*- coding: utf-8 -*-
"""新框架统一配置入口（Stage 0：只建配置与校验，不接半成品算法）。

为什么单独一个模块
------------------
改造要**渐进**：旧链路（`avoid_solver` 的 p_c/p_e/κ + `phase_zones` 相态）必须能原样跑，
新链路（动作条件风险 A_c/A_e）逐步接进来。两条链路的差异不能靠"改个变量名"表达，
所以引入一个显式的 `risk_model_version` 开关 + 分组配置 + schema 版本：

    risk_model_version = "legacy_pairwise_v1"      # 旧：逐模态各找可行动作再相加
    risk_model_version = "action_conditioned_v2"   # 新：固定 u 跨全部假设评估后再比动作

Stage 0 只做三件事：
1. 定义默认值、分组、版本号；
2. 校验（非法值/越界/路径缺失/划分重叠/未知键一律报错，不静默回退）；
3. 提供落盘/加载/哈希，便于把"这次实验用的是哪份配置"写进产物。

**本阶段不读取 `risk_model_version` 去改变任何数值逻辑**——只做解析与校验，
供 Stage 1+ 在各自模块里显式取用。
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from typing import Any, Dict, Iterable, List, Optional, Tuple

SCHEMA_VERSION = "avf-config/1.0.0"
RISK_MODEL_LEGACY = "legacy_pairwise_v1"
RISK_MODEL_V2 = "action_conditioned_v2"
RISK_MODEL_VERSIONS = (RISK_MODEL_LEGACY, RISK_MODEL_V2)

DATASETS = ("highD", "inD", "rounD", "exiD", "waymo")
# 本文件现在在 <repo>/risk_avoidability/ 下（独立模块），仓库根是上一级。
# 旧位置 <repo>/studio/backend/avf_config.py 需要三级 dirname；这里用可选环境变量
# 覆盖，默认按"父目录即仓库根"解析，避免配置里的相对路径（checkpoint/calibrator）
# 被解析到仓库外面。
REPO_ROOT = os.environ.get(
    "RISK_REPO_ROOT",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULT_CONFIG: Dict[str, Any] = {
    "schema_version": SCHEMA_VERSION,
    # 默认旧链路：改造期间不改变任何现有实验/脚本的数值行为
    "risk_model_version": RISK_MODEL_LEGACY,
    "compat": {
        # 旧响应字段（p_c/p_e/kappa 等）继续输出，供旧前端/旧脚本消费
        "legacy_response_fields": True,
        # 新字段必须带 schema 标记；True 时缺标记的响应视为 bug
        "require_new_schema_tag": True,
        # 旧 ε（手设 0.05）与新 ε（校准）分开存，避免静默混用
        "legacy_epsilon": 0.05,
    },
    "data": {
        "roots": {
            "highD": "testdata/highD-dataset/highD-dataset-v1.0/data",
            "inD": "testdata/inD-dataset/data",
            "rounD": "testdata/rounD-dataset/data",
            "exiD": "testdata/exiD-dataset/data",
        },
        "fps": 25.0,                 # LevelX 原生 25 Hz；Waymo/合成场景 10 Hz，由调用方覆盖
        "window_len": 40,
        "radius_m": 80.0,
        "min_others": 2,
        "split": {"train": [], "val": [], "test": []},
        "seed": 0,
        "allow_synthetic_fixtures": True,
    },
    "model": {
        # 新的 K 条多模态轨迹预测器：只声明契约，Stage 2 才实现
        "kind": "vectornet_like",
        "checkpoint": None,
        "k_modes": 6,
        "horizon_s": 4.0,
        "dt_s": 0.1,
        "use_unknown_branch": True,
        "min_unknown_prob": 0.0,     # p_u 下限；0 表示允许"完全已知"
        "encoder": {"d": 64, "heads": 4, "hist": 10},
    },
    "calibration": {
        "path": None,                # 校准器 JSON/权重；None → 明确 unavailable
        "alpha": 0.05,
        "horizon_s": 4.0,
        "method": "split_conformal",
        "calibration_split": "val",
    },
    "solver": {
        # 新求解器（Stage 4）的参数；Stage 0 只校验不消费
        "epsilon": 0.05,
        "reaction_s": 0.7,
        "jerk_mps3": 20.0,
        "a_comfort_mps2": 3.0,
        "a_emergency_mps2": 8.0,
        "mu": 0.8,
        "horizon_s": 4.0,
        "dt_s": 0.1,
        "lateral_clearance_margin_m": 0.2,
        "u_c": {"brake_fracs": [0.0, 0.25, 0.5, 0.75, 1.0], "steer_fracs": [-1.0, 0.0, 1.0]},
        "u_e": {"brake_fracs": [0.5, 0.75, 1.0], "steer_fracs": [-1.0, 0.0, 1.0]},
        # 未知分支的风险只允许显式上界，禁止静默置零
        "r_u_model": "conservative_bound",
    },
    "kg": {
        "enabled": True,
        "fusion_mode": "shift",
        "level_source": "a_req",
        "epsilon_tighten_only": True,   # 图事件只允许固定或收紧 ε
        "offline_ga2ad_root": None,     # 离线负样本与在线证据必须分开存
    },
    "mpc": {
        "enabled": True,
        "horizon_steps": 5,
        "execute_steps": 1,             # 每帧只执行第一步
        "quantile": 0.1,                # 保守分位数（p10）
        "asm_enabled": True,
    },
    "experiment": {
        "out_dir": "output/experiments",
        "save_artifacts": True,
        "datasets": ["highD", "inD", "rounD", "exiD"],
        "decimals": 6,
    },
}


class ConfigError(ValueError):
    """配置非法：带全部问题，不静默回退。"""

    def __init__(self, errors: Iterable[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


def _deep_merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _repo_path(p: Optional[str]) -> Optional[str]:
    if not p:
        return None
    return p if os.path.isabs(p) else os.path.join(REPO_ROOT, p)


def default_config() -> Dict[str, Any]:
    return copy.deepcopy(DEFAULT_CONFIG)


def load_config(path: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None,
                validate: bool = True) -> Dict[str, Any]:
    """加载并合并默认值；`validate=True` 时非法即抛 `ConfigError`。"""
    cfg = default_config()
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            user = json.load(fh)
        if not isinstance(user, dict):
            raise ConfigError(["配置文件顶层必须是对象"])
        cfg = _deep_merge(cfg, user)
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    if validate:
        errs = validate_config(cfg)
        if errs:
            raise ConfigError(errs)
    return cfg


def _unknown_keys(cfg: Dict[str, Any], ref: Dict[str, Any], prefix: str = "") -> List[str]:
    out: List[str] = []
    for k in cfg:
        if k not in ref:
            out.append("%s%s 不是已知配置项" % (prefix, k))
        elif isinstance(cfg[k], dict) and isinstance(ref.get(k), dict):
            out.extend(_unknown_keys(cfg[k], ref[k], prefix + k + "."))
    return out


def validate_config(cfg: Dict[str, Any]) -> List[str]:
    """返回全部问题（空列表 = 合法）。不抛异常，便于一次性报告。"""
    errs: List[str] = []
    if not isinstance(cfg, dict):
        return ["配置顶层必须是对象"]
    errs.extend(_unknown_keys(cfg, DEFAULT_CONFIG))
    if cfg.get("schema_version") != SCHEMA_VERSION:
        errs.append("schema_version 必须为 %s（实际 %r）" % (SCHEMA_VERSION, cfg.get("schema_version")))
    rmv = cfg.get("risk_model_version")
    if rmv not in RISK_MODEL_VERSIONS:
        errs.append("risk_model_version 必须是 %s 之一（实际 %r）"
                    % ("/".join(RISK_MODEL_VERSIONS), rmv))

    def _num(path: str, lo: Optional[float] = None, hi: Optional[float] = None,
             integer: bool = False) -> Optional[float]:
        cur: Any = cfg
        for part in path.split("."):
            if not isinstance(cur, dict) or part not in cur:
                errs.append("缺少配置项 %s" % path)
                return None
            cur = cur[part]
        if cur is None:
            return None
        if not isinstance(cur, (int, float)) or isinstance(cur, bool):
            errs.append("%s 必须是数值（实际 %r）" % (path, cur))
            return None
        if integer and int(cur) != cur:
            errs.append("%s 必须是整数（实际 %r）" % (path, cur))
        if lo is not None and float(cur) < lo:
            errs.append("%s 不能小于 %s（实际 %r）" % (path, lo, cur))
        if hi is not None and float(cur) > hi:
            errs.append("%s 不能大于 %s（实际 %r）" % (path, hi, cur))
        return float(cur)

    _num("compat.legacy_epsilon", 0.0, 1.0)
    _num("data.fps", 1.0, 100.0)
    _num("data.window_len", 2, 10000, integer=True)
    _num("data.radius_m", 1.0, 500.0)
    _num("data.min_others", 1, 100, integer=True)
    _num("data.seed", 0, 2 ** 31 - 1, integer=True)
    _num("model.k_modes", 1, 64, integer=True)
    _num("model.horizon_s", 0.1, 30.0)
    _num("model.dt_s", 0.01, 1.0)
    _num("model.min_unknown_prob", 0.0, 1.0)
    _num("calibration.alpha", 0.0, 1.0)
    _num("solver.epsilon", 0.0, 1.0)
    _num("solver.reaction_s", 0.0, 5.0)
    _num("solver.jerk_mps3", 0.1, 200.0)
    _num("solver.a_comfort_mps2", 0.1, 20.0)
    _num("solver.a_emergency_mps2", 0.1, 20.0)
    _num("solver.mu", 0.05, 1.5)
    _num("solver.horizon_s", 0.1, 30.0)
    _num("solver.dt_s", 0.01, 1.0)
    _num("mpc.horizon_steps", 1, 200, integer=True)
    _num("mpc.execute_steps", 1, 200, integer=True)
    _num("mpc.quantile", 0.0, 1.0)
    _num("experiment.decimals", 0, 12, integer=True)

    a_c = (cfg.get("solver") or {}).get("a_comfort_mps2")
    a_e = (cfg.get("solver") or {}).get("a_emergency_mps2")
    if isinstance(a_c, (int, float)) and isinstance(a_e, (int, float)) and a_c > a_e:
        errs.append("solver.a_comfort_mps2 不能大于 a_emergency_mps2")
    if (cfg.get("mpc") or {}).get("execute_steps", 1) > (cfg.get("mpc") or {}).get("horizon_steps", 1):
        errs.append("mpc.execute_steps 不能超过 mpc.horizon_steps")

    # 数据划分：互斥、不得把 test 混进 train/val
    split = (cfg.get("data") or {}).get("split") or {}
    sets = {}
    for name in ("train", "val", "test"):
        v = split.get(name) or []
        if not isinstance(v, list) or any(not isinstance(x, str) for x in v):
            errs.append("data.split.%s 必须是字符串列表" % name)
            v = []
        sets[name] = set(v)
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        inter = sets[a] & sets[b]
        if inter:
            errs.append("data.split.%s 与 %s 重叠：%s" % (a, b, sorted(inter)[:5]))
    test = sets["test"]
    if rmv == RISK_MODEL_V2 and not test:
        errs.append("risk_model_version=action_conditioned_v2 时必须显式声明 data.split.test（禁止拿训练集当测试）")
    if (cfg.get("calibration") or {}).get("calibration_split") == "test":
        errs.append("校准不得使用 test 划分（calibration.calibration_split）")

    # 数据集名与路径
    roots = (cfg.get("data") or {}).get("roots") or {}
    if not isinstance(roots, dict):
        errs.append("data.roots 必须是对象")
    else:
        for k in roots:
            if k not in DATASETS:
                errs.append("data.roots.%s 不是支持的数据集（%s）" % (k, "/".join(DATASETS)))
    for k in (cfg.get("experiment") or {}).get("datasets", []):
        if k not in DATASETS:
            errs.append("experiment.datasets 含不支持的数据集 %r" % k)

    # 显式给出的产物路径必须存在（None 合法 = unavailable，不允许假装有）
    _paths = [((cfg.get("model") or {}).get("checkpoint"), "model.checkpoint"),
              ((cfg.get("calibration") or {}).get("path"), "calibration.path"),
              ((cfg.get("kg") or {}).get("offline_ga2ad_root"), "kg.offline_ga2ad_root")]
    for path, label in _paths:
        if path:
            if not os.path.exists(_repo_path(path) or ""):
                errs.append("%s 指向的文件/目录不存在：%s" % (label, path))

    # 未知分支不允许被静默关掉或置零
    if rmv == RISK_MODEL_V2:
        if not (cfg.get("model") or {}).get("use_unknown_branch", False):
            errs.append("action_conditioned_v2 要求 model.use_unknown_branch=true（p_u 不得删除）")
        if (cfg.get("solver") or {}).get("r_u_model") != "conservative_bound":
            errs.append("action_conditioned_v2 的 solver.r_u_model 只允许 conservative_bound")
        if (cfg.get("kg") or {}).get("epsilon_tighten_only") is not True:
            errs.append("action_conditioned_v2 要求 kg.epsilon_tighten_only=true")
    return errs


def config_hash(cfg: Dict[str, Any]) -> str:
    """稳定哈希：把"这次跑的是哪份配置"写进产物。"""
    blob = json.dumps(cfg, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def save_config(cfg: Dict[str, Any], path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, ensure_ascii=False, indent=2)
    return path


def phase_params_for(cfg: Dict[str, Any], base: Optional[Dict[str, Any]] = None
                     ) -> Dict[str, Any]:
    """把统一配置映射成 `phase_zones` 的 params（Stage 0：只映射，不改判据）。

    这是"legacy 兼容开关"的唯一切换点：
      * `legacy_pairwise_v1` → `legacy_mode=True`（旧相态链路，无 p_hit0/p_c/κ）
      * `action_conditioned_v2` → `legacy_mode=False`（旧 v2 概率路径，作为新链路的临时基座）
    Stage 4 起 v2 会换成新的动作条件求解器；在此之前这里只负责"别把两条链路混起来"。
    """
    p = dict(base or {})
    legacy = cfg.get("risk_model_version") == RISK_MODEL_LEGACY
    p["legacy_mode"] = bool(legacy)
    p.setdefault("residual_risk_eps", float((cfg.get("solver") or {}).get("epsilon", 0.05)))
    if not legacy:
        # 行为证据后验是独立估计器，默认关；开关归 `model`/`solver` 后续阶段决定
        p.setdefault("use_mode_posterior", False)
    return p


def resolved_paths(cfg: Dict[str, Any]) -> Dict[str, str]:
    """把配置里的相对路径解析成仓库内绝对路径（不检查存在性）。"""
    out = {}
    for k, v in ((cfg.get("data") or {}).get("roots") or {}).items():
        out["data.roots." + k] = _repo_path(v) or ""
    for k, v in (("model.checkpoint", (cfg.get("model") or {}).get("checkpoint")),
                 ("calibration.path", (cfg.get("calibration") or {}).get("path")),
                 ("experiment.out_dir", (cfg.get("experiment") or {}).get("out_dir"))):
        if v:
            out[k] = _repo_path(v) or ""
    return out
