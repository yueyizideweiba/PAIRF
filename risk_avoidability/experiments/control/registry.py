# -*- coding: utf-8 -*-
"""控制器注册表（Stage 6）：显式 version/controller 选择，旧控制器保持旧行为。"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

REGISTRY_VERSION = "controller-registry/1.0.0"

CONTROLLERS: Dict[str, Dict[str, Any]] = {
    "legacy_apply_evasion": {
        "version": "legacy/1.0.0", "kind": "legacy",
        "title": "旧 apply_evasion（开环规避，行为不变）",
        "requires_checkpoint": False, "default": True,
    },
    "legacy_kg_closed_loop": {
        "version": "legacy/1.0.0", "kind": "legacy",
        "title": "旧 KG closed_loop_controller（行为不变）",
        "requires_checkpoint": False, "default": False,
    },
    "multimodal_mpc_v1": {
        "version": "multimodal-mpc/1.0.0", "kind": "new",
        "title": "多模态闭环 MPC（预测→求解→首步执行→重规划）",
        "requires_checkpoint": True, "default": False,
    },
}


def resolve(name: Optional[str]) -> str:
    if not name:
        return "legacy_apply_evasion"
    if name in ("ac", "action_conditioned"):
        return "multimodal_mpc_v1"
    if name not in CONTROLLERS:
        raise ValueError("未知 controller=%r；可选：%s" % (name, sorted(CONTROLLERS)))
    return name


def info(name: Optional[str] = None) -> Dict[str, Any]:
    if name is None:
        return {"schema_version": REGISTRY_VERSION, "controllers": CONTROLLERS,
                "default": "legacy_apply_evasion"}
    key = resolve(name)
    return {"schema_version": REGISTRY_VERSION, "name": key, **CONTROLLERS[key]}


def list_names() -> List[str]:
    return sorted(CONTROLLERS)
