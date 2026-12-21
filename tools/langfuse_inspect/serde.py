# -*- coding: utf-8 -*-
"""Langfuse API 对象 → JSON 可序列化结构。"""

from __future__ import annotations

import datetime as dt
import json
from enum import Enum
from typing import Any, Optional


def _preview(value: Any, limit: int = 400) -> Any:
    if value is None:
        return None
    if isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, (list, dict)):
        text = json.dumps(value, ensure_ascii=False, default=str)
    else:
        text = str(value)
    text = text.replace("\n", " ").strip()
    if len(text) <= limit:
        return value if isinstance(value, (list, dict)) else text
    return text[: limit - 3] + "..."


def to_jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, (dt.datetime, dt.date)):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if hasattr(obj, "model_dump"):
        return to_jsonable(obj.model_dump(by_alias=True))
    if hasattr(obj, "dict"):
        return to_jsonable(obj.dict(by_alias=True))
    return str(obj)


def observation_summary(obs: Any, *, io_limit: int = 500) -> dict[str, Any]:
    raw = to_jsonable(obs)
    if not isinstance(raw, dict):
        return {"raw": raw}
    for key in ("input", "output", "metadata"):
        if key in raw and raw[key] is not None:
            raw[f"{key}_preview"] = _preview(raw[key], io_limit)
    return raw


def score_summary(score: Any) -> dict[str, Any]:
    raw = to_jsonable(score)
    if not isinstance(raw, dict):
        return {"raw": raw}
    comment = raw.get("comment") or ""
    if comment:
        raw["comment_preview"] = _preview(comment, 240)
    return raw
