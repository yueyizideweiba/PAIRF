# -*- coding: utf-8 -*-
"""安全序列化（Stage 4）：nan/inf → null，但 **null 必须带状态原因**。

规则
----
* 有限值原样保留；
* `nan/inf` 转成 `None`，并在 `nulls` 列表里记一条 `{path, value, reason}`；
* 状态字段（`status`）解释为什么没有数：`censored / unavailable / no_event / ...`；
* 不把 `nan` 写成 0，也不静默丢弃字段。
"""
from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple

SERIALIZE_VERSION = "safe-json/1.0.0"


def _walk(obj: Any, path: str, nulls: List[Dict[str, Any]], reason: str) -> Any:
    if isinstance(obj, dict):
        return {str(k): _walk(v, "%s.%s" % (path, k) if path else str(k), nulls, reason)
                for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_walk(v, "%s[%d]" % (path, i), nulls, reason) for i, v in enumerate(obj)]
    if isinstance(obj, bool) or obj is None:
        return obj
    if isinstance(obj, (int,)):
        return int(obj)
    if isinstance(obj, float):
        if math.isnan(obj):
            nulls.append({"path": path, "value": "nan", "reason": reason or "not_a_number"})
            return None
        if math.isinf(obj):
            nulls.append({"path": path, "value": "inf", "reason": reason or "infinite_value"})
            return None
        return float(obj)
    return obj


def sanitize(obj: Any, default_reason: str = "") -> Tuple[Any, List[Dict[str, Any]]]:
    nulls: List[Dict[str, Any]] = []
    return _walk(obj, "", nulls, default_reason), nulls


def serialize(obj: Any, schema_version: str = SERIALIZE_VERSION,
              default_reason: str = "value_unavailable") -> Dict[str, Any]:
    """返回 {schema_version, data, nulls}；调用方可直接 json.dump。"""
    data, nulls = sanitize(obj, default_reason=default_reason)
    return {"schema_version": schema_version, "data": data, "nulls": nulls}


def dumps(obj: Any, schema_version: str = SERIALIZE_VERSION,
          default_reason: str = "value_unavailable") -> str:
    return json.dumps(serialize(obj, schema_version, default_reason),
                      ensure_ascii=False, allow_nan=False)
