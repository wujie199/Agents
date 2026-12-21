# -*- coding: utf-8 -*-
"""Langfuse LLM generation 追踪（Langfuse Python SDK v4，fail-open）。"""

from __future__ import annotations

import logging
import re
from contextvars import ContextVar
from typing import Any, Dict, List, Optional
import os

from infra.infrastructure.observability.langfuse_config import (
    bootstrap_langfuse_env,
    langfuse_credentials_configured,
)

_log = logging.getLogger(__name__)

_LANGFUSE_TRACE_ID_RE = re.compile(r"^[0-9a-f]{32}$")

_request_ctx: ContextVar[Dict[str, Any]] = ContextVar("langfuse_request_ctx", default={})

_LANGFUSE_CLIENT: Any = None
_LANGFUSE_UNAVAILABLE = False


def is_valid_langfuse_trace_id(trace_id: Optional[str]) -> bool:
    """Langfuse SDK 要求 trace_id 为 32 位小写十六进制。"""
    return bool(_LANGFUSE_TRACE_ID_RE.match(str(trace_id or "").strip()))


def langfuse_llm_enabled() -> bool:
    return langfuse_credentials_configured() and not _LANGFUSE_UNAVAILABLE


def bind_langfuse_request_context(**kwargs: Any) -> None:
    """绑定当前请求的 user/session/trace，供 LLM generation 关联。"""
    current = dict(_request_ctx.get({}))
    for key, value in kwargs.items():
        if value is not None and str(value).strip():
            current[key] = str(value)
    _request_ctx.set(current)


def clear_langfuse_request_context() -> None:
    _request_ctx.set({})


def get_langfuse_request_context() -> Dict[str, Any]:
    return dict(_request_ctx.get({}))


def _get_langfuse_client() -> Any:
    global _LANGFUSE_CLIENT, _LANGFUSE_UNAVAILABLE
    if _LANGFUSE_UNAVAILABLE:
        return None
    if _LANGFUSE_CLIENT is not None:
        return _LANGFUSE_CLIENT
    if not langfuse_credentials_configured():
        return None
    bootstrap_langfuse_env()
    try:
        from langfuse import get_client

        _LANGFUSE_CLIENT = get_client()
        return _LANGFUSE_CLIENT
    except ImportError:
        _log.info("langfuse 未安装，跳过 LLM generation 追踪（pip install langfuse）")
        _LANGFUSE_UNAVAILABLE = True
    except Exception as exc:
        _log.warning("Langfuse SDK 初始化失败（fail-open）: %s", exc)
        _LANGFUSE_UNAVAILABLE = True
    return None


def _extract_output_text(response: Any) -> str:
    if hasattr(response, "choices") and response.choices:
        msg = response.choices[0].message
        return str(getattr(msg, "content", None) or "")
    if hasattr(response, "content"):
        return str(response.content or "")
    if isinstance(response, str):
        return response
    return str(response or "")


def _extract_model_from_response(response: Any) -> Optional[str]:
    raw = getattr(response, "model", None)
    if raw:
        return str(raw)
    if isinstance(response, dict):
        model = response.get("model")
        if model:
            return str(model)
    return None


def _extract_usage_details(response: Any) -> Optional[Dict[str, int]]:
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")
    if usage is None:
        return None

    def _pick(*names: str) -> Optional[int]:
        for name in names:
            raw = getattr(usage, name, None) if not isinstance(usage, dict) else usage.get(name)
            if raw is not None:
                try:
                    return int(raw)
                except (TypeError, ValueError):
                    continue
        return None

    prompt = _pick("prompt_tokens", "input_tokens", "input")
    completion = _pick("completion_tokens", "output_tokens", "output")
    total = _pick("total_tokens", "total")
    if prompt is None and completion is None and total is None:
        return None
    out: Dict[str, int] = {}
    if prompt is not None:
        out["input"] = prompt
    if completion is not None:
        out["output"] = completion
    if total is not None:
        out["total"] = total
    elif prompt is not None and completion is not None:
        out["total"] = prompt + completion
    return out


class LangfuseGenerationHandle:
    """一次 LLM 调用的 Langfuse observation 句柄（SDK v4）。"""

    __slots__ = ("generation", "_propagate_cm", "_obs_cm", "metadata", "model_name")

    def __init__(
        self,
        generation: Any,
        propagate_cm: Any,
        obs_cm: Any,
        *,
        metadata: Dict[str, Any],
        model_name: str,
    ) -> None:
        self.generation = generation
        self._propagate_cm = propagate_cm
        self._obs_cm = obs_cm
        self.metadata = metadata
        self.model_name = model_name


def _build_generation_metadata(
    *,
    role: str,
    profile_name: str,
    ctx: Dict[str, Any],
    **kwargs: Any,
) -> Dict[str, Any]:
    metadata: Dict[str, Any] = {
        "role": role,
        "profile": profile_name,
        "has_tools": bool(kwargs.get("tools")),
    }
    if ctx.get("tenant_id"):
        metadata["tenant_id"] = ctx["tenant_id"]
    app_trace_id = ctx.get("trace_id")
    if app_trace_id:
        metadata["app_trace_id"] = app_trace_id
    return metadata


def trace_llm_call_begin(
    *,
    role: str,
    profile_name: str,
    model_name: str,
    messages: List[dict],
    **kwargs: Any,
) -> Optional[LangfuseGenerationHandle]:
    client = _get_langfuse_client()
    if client is None:
        return None

    ctx = get_langfuse_request_context()
    metadata = _build_generation_metadata(
        role=role,
        profile_name=profile_name,
        ctx=ctx,
        **kwargs,
    )
    resolved_model = (model_name or "").strip() or profile_name

    obs_cm = None
    try:
        from langfuse.types import TraceContext

        trace_context = None
        trace_id = ctx.get("trace_id")
        if trace_id and is_valid_langfuse_trace_id(trace_id):
            trace_context = TraceContext(trace_id=str(trace_id).strip())

        client = _get_langfuse_client()
        if client is None:
            return None

        obs_cm = client.start_as_current_observation(
            trace_context=trace_context,
            as_type="generation",
            name=f"{role}:{profile_name}",
            model=resolved_model,
            input=messages,
            metadata=metadata,
        )
        generation = obs_cm.__enter__()
        return LangfuseGenerationHandle(
            generation=generation,
            propagate_cm=None,
            obs_cm=obs_cm,
            metadata=metadata,
            model_name=resolved_model,
        )
    except Exception as exc:
        _log.warning("Langfuse SDK trace_llm_call_begin 失败（fail-open）: %s", exc)
        if obs_cm is not None:
            try:
                obs_cm.__exit__(None, None, None)
            except Exception:
                pass
        return None


def _close_langfuse_handle(handle: Optional[LangfuseGenerationHandle]) -> None:
    if handle is None:
        return
    if handle._obs_cm is not None:
        try:
            handle._obs_cm.__exit__(None, None, None)
        except Exception as exc:
            _log.debug("Langfuse obs_cm exit fail-open: %s", exc)
    if handle._propagate_cm is not None:
        try:
            handle._propagate_cm.__exit__(None, None, None)
        except Exception as exc:
            _log.debug("Langfuse propagate_cm exit fail-open: %s", exc)


def trace_llm_call_end(
    handle: Optional[LangfuseGenerationHandle],
    response: Any,
    *,
    elapsed_ms: Optional[float] = None,
) -> None:
    if handle is None or handle.generation is None:
        _close_langfuse_handle(handle)
        return
    try:
        update_kwargs: Dict[str, Any] = {
            "output": _extract_output_text(response),
        }
        usage = _extract_usage_details(response)
        if usage:
            update_kwargs["usage_details"] = usage
        resp_model = _extract_model_from_response(response)
        if resp_model:
            update_kwargs["model"] = resp_model
        elif handle.model_name:
            update_kwargs["model"] = handle.model_name

        end_metadata = dict(handle.metadata)
        if elapsed_ms is not None:
            end_metadata["elapsed_ms"] = elapsed_ms
        end_metadata["stream"] = False
        if end_metadata:
            update_kwargs["metadata"] = end_metadata

        handle.generation.update(**update_kwargs)
    except Exception as exc:
        _log.warning("Langfuse SDK trace_llm_call_end 失败（fail-open）: %s", exc)
    finally:
        _close_langfuse_handle(handle)
        _flush_langfuse()


def trace_llm_stream_end(
    handle: Optional[LangfuseGenerationHandle],
    *,
    output: str,
    reasoning: str = "",
    elapsed_ms: Optional[float] = None,
    model_name: Optional[str] = None,
) -> None:
    """流式 LLM 结束后上报 generation（Web 主路径走 astream）。"""
    if handle is None or handle.generation is None:
        _close_langfuse_handle(handle)
        return
    try:
        update_kwargs: Dict[str, Any] = {"output": output or ""}
        resolved_model = (model_name or handle.model_name or "").strip()
        if resolved_model:
            update_kwargs["model"] = resolved_model
        end_metadata = dict(handle.metadata)
        end_metadata["stream"] = True
        if reasoning:
            end_metadata["reasoning_chars"] = len(reasoning)
        if elapsed_ms is not None:
            end_metadata["elapsed_ms"] = elapsed_ms
        update_kwargs["metadata"] = end_metadata
        handle.generation.update(**update_kwargs)
    except Exception as exc:
        _log.warning("Langfuse SDK trace_llm_stream_end 失败（fail-open）: %s", exc)
    finally:
        _close_langfuse_handle(handle)
        _flush_langfuse()


def trace_llm_call_error(
    handle: Optional[LangfuseGenerationHandle],
    error: Exception,
) -> None:
    if handle is None or handle.generation is None:
        _close_langfuse_handle(handle)
        return
    try:
        handle.generation.update(
            level="ERROR",
            status_message=str(error)[:500],
            model=handle.model_name or None,
        )
    except Exception as exc:
        _log.warning("Langfuse SDK trace_llm_call_error 失败（fail-open）: %s", exc)
    finally:
        _close_langfuse_handle(handle)
        _flush_langfuse()


def _flush_langfuse() -> None:
    client = _get_langfuse_client()
    if client is None:
        return
    flush_fn = getattr(client, "flush", None)
    if callable(flush_fn):
        try:
            flush_fn()
        except Exception as exc:
            _log.debug("Langfuse flush fail-open: %s", exc)


def langfuse_diagnostics() -> str:
    """启动时打印 Langfuse SDK 是否可用（便于排查 Model 未上报）。"""
    if not langfuse_credentials_configured():
        return "Langfuse SDK: 未配置 LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY"
    if _LANGFUSE_UNAVAILABLE:
        return "Langfuse SDK: 不可用（初始化失败或未安装 langfuse 包）"
    client = _get_langfuse_client()
    if client is None:
        return "Langfuse SDK: 客户端未创建"
    host = (
        os.environ.get("LANGFUSE_HOST")
        or os.environ.get("LANGFUSE_BASE_URL")
        or "https://cloud.langfuse.com"
    )
    return f"Langfuse SDK: 已启用 host={host}（LLM generation 由 ModelWrapper 统一上报）"
