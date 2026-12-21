# -*- coding: utf-8 -*-
"""TracingMiddleware：trace_id + span 注入，跨节点链路追踪。"""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, Optional

from contracts.composition.run_context import RunContext
from contracts.ports.observability import Layer


class TracingMiddleware:
    """注入 trace_id 和 span 信息，对接 ObservabilityPort。"""

    def __init__(self, *, trace_id_header: str = "trace_id") -> None:
        self._trace_id_header = trace_id_header

    @property
    def name(self) -> str:
        return "tracing"

    async def on_enter(
        self,
        node_name: str,
        state: Any,
        config: Any,
    ) -> Dict[str, Any]:
        configurable = (config or {}).get("configurable") or {}
        trace_id = configurable.get("trace_id") or str(uuid.uuid4())[:16]
        span_attributes = dict(configurable.get("_span_attributes") or {})
        span_attributes.setdefault("node", node_name)

        run_ctx: RunContext | None = configurable.get("run_ctx")
        obs = getattr(run_ctx, "observability", None) if run_ctx else None
        parent_span_id = configurable.get("_active_span_id")

        span = None
        span_id = f"{node_name}:{uuid.uuid4().hex[:8]}"
        if obs is not None and hasattr(obs, "start_span"):
            span = obs.start_span(
                trace_id=trace_id,
                name=f"graph.{node_name}",
                layer=Layer.WORKFLOW,
                parent_span_id=parent_span_id,
                attributes=span_attributes,
            )
            span_id = span.span_id
            if isinstance(config, dict):
                config["configurable"]["_active_span_id"] = span_id

        from infra.infrastructure.observability.langfuse_trace import (
            langfuse_span_begin,
            preview_text,
            summarize_for_langfuse,
        )

        user_input = ""
        if isinstance(state, dict):
            user_input = str(state.get("user_input") or "").strip()
        lf_input = {
            "node": node_name,
            "user_input": preview_text(user_input, max_chars=300) if user_input else None,
        }
        lf_span = langfuse_span_begin(
            f"graph.{node_name}",
            as_type="span",
            input=lf_input,
            metadata=span_attributes,
        )

        return {
            "trace_id": trace_id,
            "span_id": span_id,
            "_obs_span": span,
            "_langfuse_span": lf_span,
            "_span_start": time.perf_counter(),
            "_lf_input_preview": lf_input,
        }

    async def on_exit(
        self,
        node_name: str,
        state: Any,
        config: Any,
        result: Any,
        *,
        error: Optional[Exception] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        ctx = extra or {}
        start = ctx.get("_span_start")
        if start is not None:
            duration_ms = (time.perf_counter() - start) * 1000
            ctx["duration_ms"] = round(duration_ms, 2)

        span = ctx.get("_obs_span")
        configurable = (config or {}).get("configurable") or {}
        run_ctx: RunContext | None = configurable.get("run_ctx")
        obs = getattr(run_ctx, "observability", None) if run_ctx else None

        exit_attrs: Dict[str, Any] = {"duration_ms": ctx.get("duration_ms", 0)}
        if error is not None:
            exit_attrs["error"] = str(error)

        if span is not None and obs is not None and hasattr(obs, "end_span"):
            obs.end_span(span, attributes=exit_attrs)

        from infra.infrastructure.observability.langfuse_trace import (
            langfuse_span_end,
            preview_text,
            summarize_for_langfuse,
        )

        lf_span = ctx.get("_langfuse_span")
        lf_meta = {"duration_ms": ctx.get("duration_ms", 0), "node": node_name}
        if error is not None:
            lf_meta["error"] = str(error)[:500]

        run_extra = getattr(run_ctx, "extra", None) if run_ctx else None
        if isinstance(run_extra, dict):
            if node_name == "prepare":
                for key in (
                    "retrieval_intent",
                    "rag_grade",
                    "web_search_hit",
                    "web_search_prefetch",
                    "generation_mode",
                ):
                    if run_extra.get(key) is not None:
                        lf_meta[key] = run_extra[key]
            elif node_name == "agent":
                agent_path = run_extra.get("_agent_path")
                if agent_path:
                    lf_meta["agent_path"] = agent_path

        lf_output: Any = None
        if isinstance(result, dict):
            lf_output = {
                "keys": list(result.keys())[:20],
            }
            if "messages" in result:
                msgs = result.get("messages") or []
                lf_output["message_count"] = len(msgs) if hasattr(msgs, "__len__") else None
            for key in ("assistant_text", "user_input", "generation_mode", "retrieval_intent"):
                if key in result and result[key] is not None:
                    lf_output[key] = preview_text(result[key], max_chars=300)
            for key in (
                "evidence_count",
                "rag_empty",
                "l0_applied",
                "memory_path",
                "retrieval_intent",
            ):
                if key in result and result[key] is not None:
                    lf_output[key] = result[key]
            # LangGraph 常把 AIMessage 放在 messages 末尾
            try:
                from langchain_core.messages import AIMessage

                for msg in reversed(list(result.get("messages") or [])):
                    if isinstance(msg, AIMessage):
                        lf_output["assistant_preview"] = preview_text(
                            getattr(msg, "content", ""), max_chars=300
                        )
                        break
            except Exception:
                pass
        elif result is not None:
            lf_output = summarize_for_langfuse(result)

        langfuse_span_end(
            lf_span,
            output=lf_output,
            metadata=lf_meta,
            level="ERROR" if error is not None else None,
            status_message=str(error)[:500] if error is not None else None,
        )
