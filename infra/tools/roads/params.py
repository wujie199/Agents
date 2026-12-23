"""Parameter coercion helpers shared by road templates."""
from __future__ import annotations

from typing import Any, Iterable, Mapping

_TRUE = {"1", "true", "yes", "y", "on", "是"}
_FALSE = {"0", "false", "no", "n", "off", "否", ""}


def number(
    params: Mapping[str, Any],
    key: str,
    default: float,
    *,
    lo: float | None = None,
    hi: float | None = None,
) -> float:
    raw = params.get(key, default)
    if raw is None:
        raw = default
    if isinstance(raw, bool):
        raise ValueError(f"参数 {key} 应为数字，收到布尔值 {raw!r}")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"参数 {key} 应为数字，收到 {raw!r}") from None
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError(f"参数 {key} 应为有限数字，收到 {raw!r}")
    if lo is not None and value < lo:
        raise ValueError(f"参数 {key} 不能小于 {lo:g}，收到 {value:g}")
    if hi is not None and value > hi:
        raise ValueError(f"参数 {key} 不能大于 {hi:g}，收到 {value:g}")
    return value


def integer(
    params: Mapping[str, Any],
    key: str,
    default: int,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    value = number(params, key, float(default), lo=None if lo is None else float(lo), hi=None if hi is None else float(hi))
    rounded = int(round(value))
    if abs(rounded - value) > 1e-6:
        raise ValueError(f"参数 {key} 应为整数，收到 {value:g}")
    return rounded


def flag(params: Mapping[str, Any], key: str, default: bool = False) -> bool:
    raw = params.get(key, default)
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw)
    if isinstance(raw, str):
        token = raw.strip().lower()
        if token in _TRUE:
            return True
        if token in _FALSE:
            return False
    raise ValueError(f"参数 {key} 应为布尔值，收到 {raw!r}")


def choice(
    params: Mapping[str, Any],
    key: str,
    default: str,
    options: Iterable[str],
) -> str:
    allowed = tuple(str(o) for o in options)
    raw = params.get(key, default)
    if raw is None:
        return default
    value = str(raw).strip().lower()
    if value not in allowed:
        raise ValueError(f"参数 {key} 仅支持 {' / '.join(allowed)}，收到 {raw!r}")
    return value


def text(params: Mapping[str, Any], key: str, default: str = "") -> str:
    raw = params.get(key, default)
    if raw is None:
        return default
    return str(raw)


def unknown_keys(params: Mapping[str, Any], allowed: Iterable[str]) -> list[str]:
    allowed_set = set(allowed)
    return sorted(str(k) for k in params if k not in allowed_set)
