# -*- coding: utf-8 -*-
"""Langfuse 全链路 trace/span 桥接（SDK v4，fail-open）。

设计要点（规避 Gradio/asyncio Context 丢失）：
- 整轮只绑定 ContextVar 元数据 + 显式 TraceContext(trace_id)
- 不长期占用 propagate_attributes / OTel token（跨 task __exit__ 会炸）
- span end 时吞掉 detach Token 的 ValueError
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from typing import Any, AsyncIterator, Dict, Iterator, Optional

from infra.infrastructure.observability.langfuse_llm import (
    bind_langfuse_request_context,
    clear_langfuse_request_context,
    get_langfuse_request_context,
    is_valid_langfuse_trace_id,
    langfuse_llm_enabled,
    _flush_langfuse,
    _get_langfuse_client,
)

_log = logging.getLogger(__name__)

_DEBUG_TURN_LOG = "/Users/wujie/python/Agents/.cursor/debug-2c1b27.log"


def _debug_turn_log(
    hypothesis_id: str,
    location: str,
    message: str,
    data: Optional[Dict[str, Any]] = None,
) -> None:
    # #region agent log
    try:
        import json

        payload = {
            "sessionId": "2c1b27",
            "hypothesisId": hypothesis_id,
            "location": location,
            "message": message,
            "data": data or {},
            "timestamp": int(time.time() * 1000),
        }
        with open(_DEBUG_TURN_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception:
        pass
    # #endregion

_TURN_TAG_KEYS = frozenset(
    {"engine", "enable_rag", "stream_mode", "retrieval_intent"}
)

_TURN_BIND_KEYS = frozenset(
    {"trace_id", "user_id", "session_id", "tenant_id", "app_trace_id", *_TURN_TAG_KEYS}
)


def _rebind_turn_context_for_end(
    *,
    trace_id: Optional[str] = None,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
    tenant_id: Optional[str] = None,
    **turn_tags: Any,
) -> Optional[str]:
    """跨 asyncio task 后 ContextVar 可能丢失；用 request 上的 trace_id 重新绑定。"""
    resolved: Optional[str] = None
    if trace_id and is_valid_langfuse_trace_id(str(trace_id).strip()):
        resolved = str(trace_id).strip()
    else:
        raw = ensure_langfuse_trace_id(str(trace_id) if trace_id else None)
        if is_valid_langfuse_trace_id(raw):
            resolved = raw
    if not resolved:
        ctx_tid = get_langfuse_request_context().get("trace_id")
        if is_valid_langfuse_trace_id(ctx_tid):
            resolved = str(ctx_tid).strip()
    if not resolved:
        return None
    bind_kwargs: Dict[str, Any] = {"trace_id": resolved}
    if user_id:
        bind_kwargs["user_id"] = str(user_id)
    if session_id:
        bind_kwargs["session_id"] = str(session_id)
    if tenant_id:
        bind_kwargs["tenant_id"] = str(tenant_id)
    for key in _TURN_TAG_KEYS:
        if key in turn_tags and turn_tags[key] is not None:
            val = turn_tags[key]
            if isinstance(val, bool):
                bind_kwargs[key] = "true" if val else "false"
            else:
                bind_kwargs[key] = str(val)
    bind_langfuse_request_context(**bind_kwargs)
    return resolved


class LangfuseSpanHandle:
    __slots__ = ("observation", "_obs_cm", "name")

    def __init__(self, observation: Any, obs_cm: Any, *, name: str) -> None:
        self.observation = observation
        self._obs_cm = obs_cm
        self.name = name


def ensure_langfuse_trace_id(raw: Optional[str] = None) -> str:
    """Langfuse 要求 32 位小写 hex；非法时生成新 id。"""
    if is_valid_langfuse_trace_id(raw):
        return str(raw).strip()
    return uuid.uuid4().hex


def _normalize_turn_bind_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(kwargs)
    raw_tid = out.get("trace_id")
    out["trace_id"] = ensure_langfuse_trace_id(
        str(raw_tid) if raw_tid is not None else None
    )
    if raw_tid and not is_valid_langfuse_trace_id(str(raw_tid)):
        out["app_trace_id"] = str(raw_tid)
    for key in _TURN_TAG_KEYS:
        if key not in out or out[key] is None:
            continue
        val = out[key]
        if isinstance(val, bool):
            out[key] = "true" if val else "false"
        else:
            out[key] = str(val)
    return out


def _build_turn_metadata(
    ctx: Dict[str, Any],
    *,
    phase: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    turn_meta: Dict[str, Any] = {"phase": phase}
    for key in ("tenant_id", "trace_id", "app_trace_id", *_TURN_TAG_KEYS):
        if ctx.get(key):
            turn_meta[key] = ctx[key]
    for key, value in (extra or {}).items():
        if value is not None:
            if isinstance(value, bool):
                turn_meta[key] = value
            elif isinstance(value, (int, float)):
                turn_meta[key] = value
            else:
                turn_meta[key] = str(value)
    return turn_meta


def begin_langfuse_turn(**kwargs: Any) -> bool:
    """整轮 trace 元数据绑定（不在 begin 打开 chat.turn span，避免跨 task 丢失句柄）。"""
    raw = dict(kwargs)
    user_input = raw.pop("user_input", None)
    bind_kwargs = _normalize_turn_bind_kwargs(raw)
    bind_langfuse_request_context(**bind_kwargs)
    enabled = langfuse_llm_enabled()
    # #region agent log
    _debug_turn_log(
        "H1-H2",
        "langfuse_trace.begin_langfuse_turn:entry",
        "begin turn",
        {
            "enabled": enabled,
            "user_input_len": len(str(user_input or "")),
            "trace_id": str(bind_kwargs.get("trace_id") or "")[:8],
        },
    )
    # #endregion
    return enabled


def _emit_chat_turn_span(
    *,
    span_input: Any,
    span_output: Any,
    turn_meta: Dict[str, Any],
) -> None:
    """兜底：begin 未打开 span 时，一次性写入 chat.turn I/O（不用 propagate_attributes）。"""
    try:
        root = langfuse_span_begin(
            "chat.turn",
            as_type="span",
            input=span_input,
            metadata={k: v for k, v in turn_meta.items() if k != "phase"},
        )
        langfuse_span_end(
            root,
            output=span_output,
            metadata=turn_meta,
        )
        # #region agent log
        _debug_turn_log(
            "H3",
            "langfuse_trace._emit_chat_turn_span:ok",
            "fallback span emitted",
            {"root_ok": root is not None},
        )
        # #endregion
    except Exception as exc:
        _log.warning("Langfuse chat.turn span 失败（fail-open）: %s", exc)
        # #region agent log
        _debug_turn_log(
            "H3",
            "langfuse_trace._emit_chat_turn_span:exception",
            str(exc)[:200],
            {"root_ok": False},
        )
        # #endregion


def end_langfuse_turn(
    *,
    user_input: Optional[str] = None,
    assistant_text: Optional[str] = None,
    trace_id: Optional[str] = None,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
    tenant_id: Optional[str] = None,
    **metadata: Any,
) -> None:
    """结束整轮 trace：用显式 trace_id 重新绑定 context，一次性写入 chat.turn I/O。"""
    ctx_before = get_langfuse_request_context()
    turn_tags = {k: metadata[k] for k in _TURN_TAG_KEYS if k in metadata}
    # #region agent log
    _debug_turn_log(
        "H4",
        "langfuse_trace.end_langfuse_turn:entry",
        "end turn called",
        {
            "user_input_len": len(str(user_input or "")),
            "assistant_len": len(str(assistant_text or "")),
            "meta_keys": list(metadata.keys())[:8],
            "explicit_trace_id": str(trace_id or "")[:8],
            "ctx_trace_id_before": str(ctx_before.get("trace_id") or "")[:8],
        },
    )
    # #endregion
    try:
        enabled = langfuse_llm_enabled()
        has_payload = bool(user_input or assistant_text or metadata)
        if not enabled:
            # #region agent log
            _debug_turn_log("H1", "langfuse_trace.end_langfuse_turn:skip", "langfuse disabled", {})
            # #endregion
            return
        if not has_payload:
            # #region agent log
            _debug_turn_log("H5", "langfuse_trace.end_langfuse_turn:skip", "empty payload", {})
            # #endregion
            return

        resolved_tid = _rebind_turn_context_for_end(
            trace_id=trace_id,
            user_id=user_id,
            session_id=session_id,
            tenant_id=tenant_id,
            **turn_tags,
        )
        if not resolved_tid:
            # #region agent log
            _debug_turn_log(
                "H5",
                "langfuse_trace.end_langfuse_turn:skip",
                "invalid trace_id at end",
                {
                    "explicit_trace_id": str(trace_id or "")[:16],
                    "ctx_trace_id": str(ctx_before.get("trace_id") or "")[:16],
                },
            )
            # #endregion
            return

        ctx = get_langfuse_request_context()
        turn_meta = _build_turn_metadata(ctx, phase="complete", extra=metadata)
        span_input = (
            {"user_input": preview_text(user_input, max_chars=2000)}
            if user_input
            else None
        )
        span_output = (
            preview_text(assistant_text, max_chars=2000)
            if assistant_text
            else None
        )
        _emit_chat_turn_span(
            span_input=span_input,
            span_output=span_output,
            turn_meta=turn_meta,
        )
        # #region agent log
        _debug_turn_log(
            "H6",
            "langfuse_trace.end_langfuse_turn:done",
            "chat.turn end completed",
            {
                "path": "end_emit",
                "trace_id": str(resolved_tid)[:8],
                "output_len": len(str(span_output or "")),
            },
        )
        # #endregion
    except Exception as exc:
        _log.warning("Langfuse end_langfuse_turn 失败（fail-open）: %s", exc)
        # #region agent log
        _debug_turn_log(
            "H3",
            "langfuse_trace.end_langfuse_turn:exception",
            str(exc)[:200],
            {},
        )
        # #endregion
    finally:
        clear_langfuse_request_context()
        _flush_langfuse()


def _safe_obs_exit(obs_cm: Any, *, name: str) -> None:
    if obs_cm is None:
        return
    try:
        obs_cm.__exit__(None, None, None)
    except ValueError as exc:
        # OTel: Token was created in a different Context
        _log.debug("Langfuse span detach skip (%s): %s", name, exc)
    except Exception as exc:
        _log.debug("Langfuse span cm exit fail-open (%s): %s", name, exc)


def langfuse_span_begin(
    name: str,
    *,
    as_type: str = "span",
    input: Any = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Optional[LangfuseSpanHandle]:
    client = _get_langfuse_client()
    if client is None:
        if name == "chat.turn":
            # #region agent log
            _debug_turn_log(
                "H3",
                "langfuse_trace.langfuse_span_begin:no_client",
                "langfuse client is None",
                {"name": name},
            )
            # #endregion
        return None
    try:
        trace_context = None
        ctx = get_langfuse_request_context()
        trace_id = ctx.get("trace_id")
        if trace_id and is_valid_langfuse_trace_id(trace_id):
            from langfuse.types import TraceContext

            trace_context = TraceContext(trace_id=str(trace_id).strip())

        meta = dict(metadata or {})
        for key in ("user_id", "session_id", "tenant_id", "app_trace_id"):
            if ctx.get(key) and key not in meta:
                meta[key] = ctx[key]

        # 优先非 current 观察（避免跨 task 的 OTel token）；否则退回 as_current
        start_obs = getattr(client, "start_observation", None)
        if callable(start_obs):
            observation = start_obs(
                as_type=as_type,
                name=name,
                input=input,
                metadata=meta,
                trace_context=trace_context,
            )
            return LangfuseSpanHandle(observation, None, name=name)

        obs_cm = client.start_as_current_observation(
            trace_context=trace_context,
            as_type=as_type,
            name=name,
            input=input,
            metadata=meta,
        )
        observation = obs_cm.__enter__()
        return LangfuseSpanHandle(observation, obs_cm, name=name)
    except Exception as exc:
        _log.debug("Langfuse span begin fail-open (%s): %s", name, exc)
        return None


def langfuse_span_end(
    handle: Optional[LangfuseSpanHandle],
    *,
    output: Any = None,
    metadata: Optional[Dict[str, Any]] = None,
    level: Optional[str] = None,
    status_message: Optional[str] = None,
) -> None:
    if handle is None or handle.observation is None:
        return
    try:
        update_kwargs: Dict[str, Any] = {}
        if output is not None:
            update_kwargs["output"] = output
        if metadata:
            update_kwargs["metadata"] = metadata
        if level:
            update_kwargs["level"] = level
        if status_message:
            update_kwargs["status_message"] = status_message
        if not update_kwargs:
            return
        end_fn = getattr(handle.observation, "end", None)
        update_fn = getattr(handle.observation, "update", None)
        if handle._obs_cm is None and callable(end_fn):
            # start_observation 路径：优先 end(output=...) 一次写入，避免 update 未落盘
            try:
                end_fn(**update_kwargs)
                return
            except TypeError:
                pass
        if callable(update_fn):
            update_fn(**update_kwargs)
        if callable(end_fn) and handle._obs_cm is None:
            try:
                end_fn()
            except TypeError:
                end_fn(**{k: v for k, v in update_kwargs.items() if k in ("output",)})
    except Exception as exc:
        _log.debug("Langfuse span end update fail-open (%s): %s", handle.name, exc)
    finally:
        _safe_obs_exit(handle._obs_cm, name=handle.name)


def _stage_as_type(name: str) -> str:
    lower = (name or "").lower()
    if "tool" in lower or lower.endswith(".invoke_tool"):
        return "tool"
    return "span"


_MAX_TEXT = 500
_MAX_LIST = 8


def preview_text(value: Any, *, max_chars: int = _MAX_TEXT) -> str:
    text = str(value or "").strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1] + "…"


def _summarize_value(value: Any, *, max_chars: int = _MAX_TEXT) -> Any:
    """递归摘要 dict/list 叶子，避免 list 被压成 list[N] 字符串。"""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return preview_text(value, max_chars=min(200, max_chars))
    if isinstance(value, dict):
        return summarize_for_langfuse(value, max_chars=max_chars)
    if isinstance(value, (list, tuple)):
        items = list(value)[:_MAX_LIST]
        out = [_summarize_value(x, max_chars=min(160, max_chars)) for x in items]
        if len(value) > _MAX_LIST:
            out.append({"_more": len(value) - _MAX_LIST})
        return out
    return preview_text(value, max_chars=min(120, max_chars))


def summarize_for_langfuse(value: Any, *, max_chars: int = _MAX_TEXT) -> Any:
    """把任意返回值压成适合 Langfuse Input/Output 的小结构（截断、脱敏友好）。"""
    if value is None:
        return None
    if isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return preview_text(value, max_chars=max_chars)
    if (type(value).__module__ or "").startswith("unittest.mock"):
        return preview_text(repr(value), max_chars=max_chars)
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for i, (k, v) in enumerate(value.items()):
            if i >= 24:
                out["_truncated"] = True
                break
            key = str(k)[:64]
            out[key] = _summarize_value(v, max_chars=max_chars)
        return out
    if isinstance(value, (list, tuple)):
        items = list(value)[:_MAX_LIST]
        summarized = [_summarize_value(x, max_chars=min(160, max_chars)) for x in items]
        if len(value) > _MAX_LIST:
            summarized.append({"_more": len(value) - _MAX_LIST})
        return summarized
    # EvidenceBundle / 对象 duck-type。MagicMock 任意属性都有值，必须要求 list。
    evidences = getattr(value, "evidences", None)
    if isinstance(evidences, (list, tuple)):
        evs = list(evidences or [])
        plan = getattr(value, "plan", None)
        if not isinstance(plan, dict):
            plan = {}
        degraded = getattr(value, "degraded_reason", None)
        degraded_text = None
        if degraded is not None:
            raw = getattr(degraded, "value", degraded)
            if isinstance(raw, str) and raw:
                degraded_text = raw
        empty_flag = getattr(value, "empty", not evs)
        return {
            "evidence_count": len(evs),
            "empty": bool(empty_flag) if isinstance(empty_flag, bool) else (not evs),
            "degraded_reason": degraded_text,
            "plan": summarize_for_langfuse(plan, max_chars=200),
            "top": [
                {
                    "id": getattr(ev, "id", None),
                    "score": getattr(ev, "score", None),
                    "preview": preview_text(getattr(ev, "content", "") or "", max_chars=120),
                }
                for ev in evs[:5]
            ],
        }
    if hasattr(value, "to_debug_dict") and callable(value.to_debug_dict):
        try:
            debug = value.to_debug_dict()
            if isinstance(debug, dict):
                return summarize_for_langfuse(debug, max_chars=max_chars)
        except Exception:
            pass
    return preview_text(value, max_chars=max_chars)


def summarize_web_prefetch(payload: Any) -> Any:
    """WEB.prefetch_search 结果摘要（避免整页 HTML 灌进 Langfuse）。"""
    if not isinstance(payload, dict):
        return summarize_for_langfuse(payload)
    results = payload.get("results") or []
    top: list[Dict[str, Any]] = []
    if isinstance(results, list):
        for item in results[:3]:
            if not isinstance(item, dict):
                continue
            top.append(
                {
                    "title": preview_text(item.get("title"), max_chars=80),
                    "url": preview_text(item.get("url"), max_chars=120),
                }
            )
    return {
        "ok": bool(payload.get("ok")),
        "result_count": len(results) if isinstance(results, list) else 0,
        "top": top,
        "error": preview_text(payload.get("error"), max_chars=120)
        if payload.get("error")
        else None,
    }


def set_stage_io(attrs: Dict[str, Any], *, input: Any = None, output: Any = None) -> None:
    """在 langfuse_stage yield 的 attrs 上设置 I/O（结束时自动上报）。"""
    if input is not None:
        attrs["_lf_input"] = summarize_for_langfuse(input)
    if output is not None:
        attrs["_lf_output"] = summarize_for_langfuse(output)


@asynccontextmanager
async def langfuse_stage(
    name: str,
    *,
    metadata: Optional[Dict[str, Any]] = None,
    as_type: Optional[str] = None,
    input: Any = None,
) -> AsyncIterator[Dict[str, Any]]:
    """异步阶段 span：支持 input=，并可通过 attrs['_lf_output'] 写 output。"""
    attrs: Dict[str, Any] = dict(metadata or {})
    lf_input = summarize_for_langfuse(input) if input is not None else None
    if lf_input is not None:
        attrs["_lf_input"] = lf_input
    handle = langfuse_span_begin(
        name,
        as_type=as_type or _stage_as_type(name),
        input=lf_input,
        metadata={k: v for k, v in attrs.items() if not str(k).startswith("_lf_")},
    )
    t0 = time.perf_counter()
    error: Optional[BaseException] = None
    try:
        yield attrs
    except BaseException as exc:
        error = exc
        raise
    finally:
        duration = round((time.perf_counter() - t0) * 1000, 2)
        attrs.setdefault("duration_ms", duration)
        lf_output = attrs.pop("_lf_output", None)
        attrs.pop("_lf_input", None)
        meta = {k: v for k, v in attrs.items() if not str(k).startswith("_")}
        langfuse_span_end(
            handle,
            output=lf_output,
            metadata=meta,
            level="ERROR" if error is not None else None,
            status_message=str(error)[:500] if error is not None else None,
        )


@contextmanager
def langfuse_stage_sync(
    name: str,
    *,
    metadata: Optional[Dict[str, Any]] = None,
    as_type: Optional[str] = None,
    input: Any = None,
) -> Iterator[Dict[str, Any]]:
    """同步阶段 span：支持 input= / attrs['_lf_output']。"""
    attrs: Dict[str, Any] = dict(metadata or {})
    lf_input = summarize_for_langfuse(input) if input is not None else None
    if lf_input is not None:
        attrs["_lf_input"] = lf_input
    handle = langfuse_span_begin(
        name,
        as_type=as_type or _stage_as_type(name),
        input=lf_input,
        metadata={k: v for k, v in attrs.items() if not str(k).startswith("_lf_")},
    )
    t0 = time.perf_counter()
    error: Optional[BaseException] = None
    try:
        yield attrs
    except BaseException as exc:
        error = exc
        raise
    finally:
        attrs.setdefault("duration_ms", round((time.perf_counter() - t0) * 1000, 2))
        lf_output = attrs.pop("_lf_output", None)
        attrs.pop("_lf_input", None)
        meta = {k: v for k, v in attrs.items() if not str(k).startswith("_")}
        langfuse_span_end(
            handle,
            output=lf_output,
            metadata=meta,
            level="ERROR" if error is not None else None,
            status_message=str(error)[:500] if error is not None else None,
        )
