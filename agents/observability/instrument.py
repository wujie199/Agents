# -*- coding: utf-8 -*-
"""Span 上下文管理器与指标辅助。"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, Optional

from contracts.composition.run_context import RunContext
from contracts.ports.observability import Layer


def _obs(ctx: Optional[RunContext]) -> Any:
    if ctx is None:
        return None
    return ctx.observability


def _trace_id(ctx: Optional[RunContext]) -> str:
    if ctx is None:
        return ""
    req = getattr(ctx, "request", None)
    if req is None:
        return ""
    return str(getattr(req, "trace_id", "") or "")


def _identity_attrs(ctx: Optional[RunContext]) -> Dict[str, Any]:
    if ctx is None:
        return {}
    req = getattr(ctx, "request", None)
    if req is None:
        return {}
    out: Dict[str, Any] = {}
    for key in ("tenant_id", "user_id", "session_id"):
        val = getattr(req, key, None)
        if val:
            out[key] = str(val)
    return out


@asynccontextmanager
async def span_ctx(
    ctx: Optional[RunContext],
    name: str,
    layer: Layer,
    attributes: Optional[Dict[str, Any]] = None,
) -> AsyncIterator[Dict[str, Any]]:
    """创建 observability span；无 obs 时 no-op。支持 attrs['_lf_input'/'_lf_output']。"""
    attrs: Dict[str, Any] = dict(attributes or {})
    attrs.update(_identity_attrs(ctx))
    obs = _obs(ctx)
    span = None
    lf_span = None
    if obs is not None and hasattr(obs, "start_span"):
        span = obs.start_span(
            _trace_id(ctx),
            name,
            layer,
            attributes=attrs,
        )
    from infra.infrastructure.observability.langfuse_trace import (
        langfuse_span_begin,
        langfuse_span_end,
        summarize_for_langfuse,
    )

    as_type = "tool" if "tool" in name or name.endswith("invoke_tool") else "span"
    lf_input = attrs.pop("_lf_input", None)
    if lf_input is not None:
        lf_input = summarize_for_langfuse(lf_input)
    lf_span = langfuse_span_begin(
        name,
        as_type=as_type,
        input=lf_input,
        metadata={k: v for k, v in attrs.items() if not str(k).startswith("_lf_")},
    )
    t0 = time.perf_counter()
    try:
        yield attrs
    finally:
        attrs.setdefault("duration_ms", round((time.perf_counter() - t0) * 1000, 2))
        lf_output = attrs.pop("_lf_output", None)
        if lf_output is not None:
            lf_output = summarize_for_langfuse(lf_output)
        meta = {k: v for k, v in attrs.items() if not str(k).startswith("_lf_")}
        if span is not None and obs is not None and hasattr(obs, "end_span"):
            obs.end_span(span, attributes=meta)
        langfuse_span_end(lf_span, output=lf_output, metadata=meta)


def record_span_metric(
    ctx: Optional[RunContext],
    name: str,
    value: float,
    tags: Optional[Dict[str, Any]] = None,
) -> None:
    obs = _obs(ctx)
    if obs is None or not hasattr(obs, "record_metric"):
        return
    obs.record_metric(name, value, tags or {})
