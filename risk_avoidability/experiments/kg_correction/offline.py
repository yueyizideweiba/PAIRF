# -*- coding: utf-8 -*-
"""离线负样本（GA2AD 类）数据集（Stage 5）：只用于训练/校准，不得注入在线 KG。"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

OFFLINE_SCHEMA = "offline-negatives/1.0.0"


class OfflineInjectionError(ValueError):
    """试图把离线样本当作在线已发生事实。"""


def load(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        rec = json.load(fh)
    validate(rec)
    return rec


def validate(rec: Dict[str, Any]) -> None:
    if not rec.get("offline"):
        raise ValueError("离线数据集必须带 offline=true")
    if rec.get("split") not in ("train", "val", "test"):
        raise ValueError("离线数据集必须带 train/val/test 划分")
    if not rec.get("source"):
        raise ValueError("离线数据集必须带 source（来源）")
    for s in rec.get("samples", []):
        if not s.get("id"):
            raise ValueError("离线样本必须带 id")


def assert_online_usable(rec: Dict[str, Any]) -> None:
    if rec.get("offline"):
        raise OfflineInjectionError("离线负样本不能作为在线 KG 已发生事实")


def to_calibration_records(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """把离线样本转成校准记录（带 offline 标记与 split）。"""
    validate(rec)
    out = []
    for s in rec.get("samples", []):
        out.append({"sample_id": s["id"], "offline": True,
                    "split": rec["split"], "source": rec["source"],
                    "mode_probs": s.get("mode_probs"),
                    "p_unknown": s.get("p_unknown"),
                    "realized": s.get("realized")})
    return out


def build_dataset(records: List[Dict[str, Any]], source: str, split: str,
                  meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """把逐样本记录组装成可校验的离线数据集（写盘前统一走 validate）。"""
    rec = {"schema_version": OFFLINE_SCHEMA, "offline": True,
           "source": str(source), "split": str(split),
           "samples": list(records), "meta": dict(meta or {})}
    validate(rec)
    return rec


def from_experiment_rows(rows: List[Dict[str, Any]], source: str, split: str,
                         min_p_hit: float = 0.0) -> Dict[str, Any]:
    """实验产物（window json）→ 离线样本。

    * 正样本：`risk_label=risk` 且 `collision=true`（真实发生接触）；
    * 负样本：`risk_label=no_risk`（同窗口未发生接触）；
    * `realized.modes` 用预测模态概率占位，真正的 per-mode 命中由
      `mode_hit_fde_m`（若有 GT 轨迹时）给出，没有就标 None，不编造。
    """
    samples = []
    for r in rows or []:
        if r.get("status") != "ok":
            continue
        risk = r.get("risk") or {}
        if risk.get("p_hit0") is None:
            continue
        if float(risk.get("p_hit0") or 0.0) < float(min_p_hit):
            continue
        modes = ((r.get("bev") or {}).get("modes") or [])
        label = r.get("risk_label")
        if label not in ("risk", "no_risk"):
            continue
        samples.append({
            "id": "%s::%s" % (r.get("window_id"), r.get("method")),
            "dataset": r.get("dataset"), "recording_id": r.get("recording_id"),
            "frame": r.get("frame"), "method": r.get("method"),
            "phase": r.get("phase"), "label": label,
            "collision": bool(r.get("collision")),
            "p_hit0": float(risk.get("p_hit0") or 0.0),
            "a_c": risk.get("a_c"), "a_e": risk.get("a_e"),
            "mode_probs": [float(m.get("prob") or 0.0) for m in modes],
            "p_unknown": ((r.get("bev") or {}).get("p_unknown")),
            "action_kind": (risk.get("action") or {}).get("kind"),
            "epsilon": risk.get("epsilon"),
            "realized": {"collision": bool(r.get("collision")),
                         "phase": r.get("phase")}})
    return build_dataset(samples, source=source, split=split,
                         meta={"builder": "from_experiment_rows",
                               "n": len(samples)})


def summarize(rec: Dict[str, Any]) -> Dict[str, Any]:
    """数据体检：样本量/正负比/未知质量分布（训练前先看这个）。"""
    validate(rec)
    s = rec.get("samples") or []
    pos = sum(1 for x in s if x.get("collision"))
    pu = [float(x["p_unknown"]) for x in s
          if x.get("p_unknown") is not None]
    return {"schema_version": OFFLINE_SCHEMA, "source": rec.get("source"),
            "split": rec.get("split"), "n": len(s), "n_positive": pos,
            "n_negative": int(len(s) - pos),
            "positive_rate": (round(pos / len(s), 4) if s else None),
            "p_unknown_mean": (round(sum(pu) / len(pu), 4) if pu else None),
            "action_kinds": sorted({str(x.get("action_kind")) for x in s})}
