# -*- coding: utf-8 -*-
"""ASM（Stage 6）：频繁紧急制动 / 附着利用率 / 横纵向余量 / 近极限事件的统计与降级。

只改变**后续**速度目标与期望跟车距离；不篡改已经计算的相态。
触发/恢复带滞回：窗口内达到阈值触发，连续 `recover_clean` 帧干净后恢复。
"""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Dict, Optional

ASM_VERSION = "asm/1.0.0"

DEFAULT_ASM = {
    "window": 10,
    "trigger_emergency": 3,      # 窗口内 AEB/紧急制动次数
    "friction_p95_max": 0.85,    # 附着利用率 p95
    "near_limit_max": 5,         # 近极限事件数
    "gap_min_m": 2.0,
    "recover_clean": 10,
    "slow_down_factor": 0.8,
    "gap_increase_m": 0.5,
}


def _p95(vals):
    if not vals:
        return 0.0
    s = sorted(vals)
    k = min(len(s) - 1, int(math.ceil(0.95 * len(s))) - 1)
    return float(s[k])


class ASM:
    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        self.cfg = dict(DEFAULT_ASM)
        self.cfg.update(cfg or {})
        self.win = deque(maxlen=int(self.cfg["window"]))
        self.active = False
        self.clean = 0
        self.last_targets = {"speed_target": None, "gap_target": None}
        self.events = []

    def update(self, record: Dict[str, Any]) -> Dict[str, Any]:
        aeb = bool(record.get("aeb"))
        util = float(record.get("friction_utilization") or 0.0)
        gap = record.get("min_gap_m")
        near = util >= 0.9 or (gap is not None and float(gap) < float(self.cfg["gap_min_m"]))
        self.win.append({"aeb": aeb, "friction": util, "gap": gap, "near": near})
        n = len(self.win)
        emergency = sum(1 for x in self.win if x["aeb"])
        p95 = _p95([x["friction"] for x in self.win])
        near_ct = sum(1 for x in self.win if x["near"])
        reasons = []
        if not self.active and n >= 3:
            if emergency >= int(self.cfg["trigger_emergency"]):
                reasons.append("frequent_emergency_brake=%d/%d" % (emergency, n))
            if p95 >= float(self.cfg["friction_p95_max"]):
                reasons.append("friction_p95=%.2f" % p95)
            if near_ct >= int(self.cfg["near_limit_max"]):
                reasons.append("near_limit_events=%d" % near_ct)
        if reasons:
            self.active = True
            self.clean = 0
            speed = record.get("state_before", {}).get("speed")
            self.last_targets = {
                "speed_target": (None if speed is None
                                 else round(float(speed) * float(self.cfg["slow_down_factor"]), 3)),
                "gap_target": float(self.cfg["gap_min_m"]) + float(self.cfg["gap_increase_m"])}
            ev = {"event": "trigger", "frame": record.get("frame"), "reasons": reasons,
                  "targets": dict(self.last_targets)}
            self.events.append(ev)
        elif self.active:
            clean_now = not aeb and util < 0.6 and not near
            self.clean = self.clean + 1 if clean_now else 0
            if self.clean >= int(self.cfg["recover_clean"]):
                self.active = False
                self.clean = 0
                self.win.clear()          # 恢复后清窗口，避免旧紧急制动记录再次触发
                self.last_targets = {"speed_target": None, "gap_target": None}
                self.events.append({"event": "recover", "frame": record.get("frame"),
                                    "reasons": ["clean_window=%d" % self.clean]})
        return {"schema_version": ASM_VERSION, "active": bool(self.active),
                "action": ("slow_down+increase_gap" if self.active else "none"),
                "targets": dict(self.last_targets),
                "stats": {"window_n": n, "emergency_count": emergency,
                          "friction_p95": round(p95, 4), "near_limit_count": near_ct},
                "clean_frames": self.clean,
                "note": "ASM 只改后续目标/裕度，不改已计算的相态"}
