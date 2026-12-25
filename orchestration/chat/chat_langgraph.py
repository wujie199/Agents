# -*- coding: utf-8 -*-
"""LangGraph 对话入口（无工具 Agent 模式）。"""

from __future__ import annotations

import asyncio
import json
import time
import logging
from dataclasses import dataclass
from typing import Any, AsyncIterator, Optional

_think_dbg = logging.getLogger("thinking_debug")

from contracts.composition.run_context import RunContext

from memory.application.l0_context import maybe_compress_turn_context
from memory.application.memory_graph_state import (
    l0_compress_triggered,
    merge_memory_summary_with_state,
    read_graph_memory_snapshot,
    update_graph_memory_snapshot,
)
from orchestration.chat.chat_config import ChatAgentConfig, load_chat_config
from orchestration.chat.chat_nodes import fetch_turn_history, persist_user_and_assistant
from orchestration.chat.chat_turn import ChatTurnResult, retrieval_plan_from_ctx
from agents.roles.retrieval_router import should_use_direct_llm_for_intent
from agents.roles.react_turn import stream_direct_llm
from agents.prompts.text_sanitize import strip_model_reasoning
from agents.prompts.llm_stream import stream_llm_chunks
from orchestration.runtime.adapters.langgraph.model_bridge import messages_to_llm_dicts
from agents.observability.react_events import drain_ui_status_queue
from orchestration.runtime.adapters.langgraph.checkpointer import (
    resolve_chat_checkpointer,
    resolve_chat_checkpointer_async,
)
from orchestration.runtime.adapters.langgraph.engine import LangGraphRuntime
from orchestration.workflows.chat.graph_def import build_chat_langgraph_workflow


def _extract_draw_road_drawing(tool_output: Any) -> Optional[dict[str, Any]]:
    """从 draw_road 工具输出中提取 {svg, summary, road_type}。"""
    payload: Any = tool_output
    if hasattr(tool_output, "content"):
        payload = getattr(tool_output, "content")
    if isinstance(payload, (list, tuple)) and payload:
        first = payload[0]
        if isinstance(first, dict) and "text" in first:
            payload = first.get("text")
        else:
            payload = first
    if isinstance(payload, str):
        text = payload.strip()
        if not text.startswith("{"):
            return None
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return None
    if not isinstance(payload, dict):
        return None
    svg = payload.get("svg")
    if not isinstance(svg, str) or "<svg" not in svg.lower():
        return None
    if payload.get("ok") is False:
        return None
    return {
        "road_type": str(payload.get("road_type") or ""),
        "svg": svg,
        "summary": str(payload.get("summary") or ""),
    }


@dataclass
class ChatLangGraphSession:
    """一次 REPL 会话持有的已编译图。"""

    compiled: Any
    runtime: LangGraphRuntime
    chat_cfg: ChatAgentConfig


def create_chat_langgraph_session(
    ctx: RunContext,
    *,
    chat_cfg: Optional[ChatAgentConfig] = None,
    checkpointer: Any = None,
) -> ChatLangGraphSession:
    cfg = chat_cfg or load_chat_config()
    cp = checkpointer if checkpointer is not None else resolve_chat_checkpointer(ctx)
    runtime = LangGraphRuntime(checkpointer=cp)
    workflow = build_chat_langgraph_workflow(ctx, cfg)
    compiled = runtime.compile(workflow)
    return ChatLangGraphSession(
        compiled=compiled, runtime=runtime, chat_cfg=cfg
    )


async def create_chat_langgraph_session_async(
    ctx: RunContext,
    *,
    chat_cfg: Optional[ChatAgentConfig] = None,
    checkpointer: Any = None,
) -> ChatLangGraphSession:
    """企业 PG：异步初始化 AsyncPostgresSaver 后编译图。"""
    cfg = chat_cfg or load_chat_config()
    cp = checkpointer
    if cp is None:
        cp = await resolve_chat_checkpointer_async(ctx)
    return create_chat_langgraph_session(ctx, chat_cfg=cfg, checkpointer=cp)


async def run_chat_turn_langgraph(
    session: ChatLangGraphSession,
    ctx: RunContext,
    user_message: str,
    *,
    enable_rag: Optional[bool] = None,
) -> ChatTurnResult:
    """执行一轮 LangGraph 对话（prepare → agent → compress → persist）。"""
    from memory.application.memory_runtime_debug import perf_mark

    use_rag = True
    _turn_t0 = time.perf_counter()
    final = await session.runtime.ainvoke(
        session.compiled,
        {"user_input": user_message.strip()},
        ctx,
        enable_rag=use_rag,
        chat_cfg=session.chat_cfg,
    )
    perf_mark(
        ctx,
        "GRAPH.langgraph_ainvoke",
        (time.perf_counter() - _turn_t0) * 1000,
        enable_rag=use_rag,
    )
    memory = ctx.require_memory()
    history = await fetch_turn_history(
        memory,
        ctx.request,
        max_turns=session.chat_cfg.max_history_turns,
        turn_buffer=ctx.turn_buffer,
    )
    from orchestration.chat.chat_observe import apply_turn_observation, observe_chat_turn

    result = ChatTurnResult(
        assistant_text=final.get("assistant_text") or "",
        evidence_count=int(final.get("evidence_count") or 0),
        rag_empty=bool(final.get("rag_empty", True)),
        history_turns=len(history),
        evidences_summary=final.get("evidences_summary") or [],
        memory_summary=merge_memory_summary_with_state(
            final.get("memory_summary"), final
        ),
        retrieval_intent=str(final.get("retrieval_intent") or ""),
        rag_grade=str(
            final.get("rag_grade")
            or (
                (final.get("memory_summary") or {}).get("rag_grade")
                if isinstance(final.get("memory_summary"), dict)
                else ""
            )
            or (ctx.extra or {}).get("rag_grade")
            or ""
        ),
        retrieval_plan=retrieval_plan_from_ctx(ctx),
        memory_path=str(final.get("memory_path") or ""),
        l0_applied=bool(final.get("l0_applied")),
        pending_remember=final.get("pending_remember"),
    )
    return apply_turn_observation(result, observe_chat_turn(ctx, final=final))


async def _stream_direct_after_prepare(
    session: ChatLangGraphSession,
    ctx: RunContext,
    *,
    lc_messages: list,
    user_input: str,
    evidence_count: int,
    rag_empty: bool,
    evidences_summary: list | None = None,
    memory_summary: dict | None = None,
    memory_snapshot_hash: str = "",
) -> AsyncIterator[str]:
    """prepare 完成后直连 LLM 流式 + persist。"""
    async for payload in _stream_direct_after_prepare_body(
        session,
        ctx,
        lc_messages=lc_messages,
        user_input=user_input,
        evidence_count=evidence_count,
        rag_empty=rag_empty,
        evidences_summary=evidences_summary,
        memory_summary=memory_summary,
        memory_snapshot_hash=memory_snapshot_hash,
    ):
        yield payload


async def _stream_direct_after_prepare_body(
    session: ChatLangGraphSession,
    ctx: RunContext,
    *,
    lc_messages: list,
    user_input: str,
    evidence_count: int,
    rag_empty: bool,
    evidences_summary: list | None = None,
    memory_summary: dict | None = None,
    memory_snapshot_hash: str = "",
) -> AsyncIterator[str]:
    yield json.dumps(
        {
            "type": "meta",
            "evidence_count": evidence_count,
            "rag_empty": rag_empty,
            "evidences_summary": evidences_summary or [],
            "memory_summary": merge_memory_summary_with_state(
                memory_summary,
                {
                    "retrieval_intent": str((ctx.extra or {}).get("retrieval_intent") or ""),
                    "memory_path": "path_b",
                    "pending_remember": (ctx.extra or {}).get("pending_remember"),
                    "l0_applied": False,
                },
            ),
            "stream": "direct_llm",
        },
        ensure_ascii=False,
    )
    # 先尝试走 stream_llm_chunks 以获取 reasoning
    from agents.roles.react_loop import _extract_llm_text

    use_chunk_stream = True
    parts: list[str] = []
    reasoning_parts: list[str] = []
    try:
        llm = ctx.get_model(session.chat_cfg.model_role or "main_llm")
        dict_msgs = messages_to_llm_dicts(lc_messages)
        async for content_delta, reasoning_delta in stream_llm_chunks(llm, dict_msgs):
            if reasoning_delta:
                reasoning_parts.append(reasoning_delta)
                yield json.dumps(
                    {"type": "thinking", "text": reasoning_delta},
                    ensure_ascii=False,
                )
            if content_delta:
                parts.append(content_delta)
                yield json.dumps(
                    {"type": "delta", "text": content_delta}, ensure_ascii=False
                )
    except Exception:
        # fallback: stream_direct_llm
        use_chunk_stream = False
        async for delta in stream_direct_llm(ctx, lc_messages, session.chat_cfg):
            parts.append(delta)
            yield json.dumps({"type": "delta", "text": delta}, ensure_ascii=False)

    assistant_text = strip_model_reasoning("".join(parts))
    dict_msgs = messages_to_llm_dicts(lc_messages)
    dict_msgs.append({"role": "assistant", "content": assistant_text})
    mem_hash = memory_snapshot_hash or str((memory_summary or {}).get("memory_snapshot_hash") or "")
    compress_before = int((getattr(ctx, "extra", None) or {}).get("_l0_compress_count") or 0)
    await maybe_compress_turn_context(
        ctx,
        dict_msgs,
        chat_cfg=session.chat_cfg,
        memory_snapshot_hash=mem_hash,
    )
    l0_applied = l0_compress_triggered(ctx, compress_before)
    update_graph_memory_snapshot(ctx, l0_applied=l0_applied)
    wm = read_graph_memory_snapshot(ctx)
    # ── P3: persist 与 history 读取并行化 ──
    _persist_task = asyncio.create_task(
        persist_user_and_assistant(
            ctx,
            user_message=user_input,
            assistant_text=assistant_text,
            chat_cfg=session.chat_cfg,
        )
    )
    await _persist_task
    memory = ctx.require_memory()
    history = await fetch_turn_history(
        memory,
        ctx.request,
        max_turns=session.chat_cfg.max_history_turns,
        turn_buffer=ctx.turn_buffer,
    )
    yield json.dumps(
        {
            "type": "done",
            "assistant_text": assistant_text,
            "session_id": ctx.request.session_id,
            "history_turns": len(history),
            "memory_summary": merge_memory_summary_with_state(memory_summary, wm),
            "l0_applied": l0_applied,
        },
        ensure_ascii=False,
    )


async def stream_chat_turn_langgraph_events(
    session: ChatLangGraphSession,
    ctx: RunContext,
    user_message: str,
    *,
    enable_rag: Optional[bool] = None,
) -> AsyncIterator[str]:
    """LangGraph SSE：prepare meta + LLM token + done。"""
    from memory.application.memory_runtime_debug import perf_begin, perf_mark, perf_finish_turn

    use_rag = True
    config = session.runtime.build_config(
        ctx, enable_rag=use_rag, chat_cfg=session.chat_cfg
    )
    input_state = {"user_input": user_message.strip()}
    meta_sent = False
    parts: list[str] = []
    final_state: dict[str, Any] = {}
    direct_handled = False
    if isinstance(getattr(ctx, "extra", None), dict):
        import uuid as _uuid

        ctx.extra["_active_turn_id"] = _uuid.uuid4().hex[:12]
        ctx.extra.pop("_turn_persisted_id", None)

    # ── LLM 流式细粒度计时 ──
    _llm_t0 = time.perf_counter()
    _llm_first_thinking: float | None = None
    _llm_first_delta: float | None = None
    _llm_token_count = 0
    _llm_thinking_chars = 0
    _reasoning_yielded_runs: set[str] = set()

    perf_begin(ctx, "stream_langgraph_events")
    try:
        async for event in session.compiled.astream_events(
            input_state, config, version="v2"
        ):
            kind = event.get("event")
            if kind == "on_chain_end" and event.get("name") == "prepare":
                data = event.get("data") or {}
                output = data.get("output") or {}
                intent = str((ctx.extra or {}).get("retrieval_intent") or "")
                rag_hit = bool((ctx.extra or {}).get("rag_evidence_hit"))
                if should_use_direct_llm_for_intent(
                    intent,
                    session.chat_cfg,
                    rag_evidence_hit=rag_hit,
                    force_direct=bool((ctx.extra or {}).get("force_direct_llm")),
                    task_kind=str((ctx.extra or {}).get("task_kind") or "simple"),
                ):
                    lc_messages = output.get("messages") or []
                    async for payload in _stream_direct_after_prepare(
                        session,
                        ctx,
                        lc_messages=lc_messages,
                        user_input=user_message.strip(),
                        evidence_count=int(output.get("evidence_count") or 0),
                        rag_empty=bool(output.get("rag_empty", True)),
                        evidences_summary=output.get("evidences_summary") or [],
                        memory_summary=output.get("memory_summary") or {},
                        memory_snapshot_hash=str(output.get("memory_snapshot_hash") or ""),
                    ):
                        yield payload
                    direct_handled = True
                    return
                if not meta_sent:
                    yield json.dumps(
                        {
                            "type": "meta",
                            "evidence_count": int(
                                output.get("evidence_count") or 0
                            ),
                            "rag_empty": bool(output.get("rag_empty", True)),
                            "evidences_summary": output.get("evidences_summary") or [],
                            "memory_summary": merge_memory_summary_with_state(
                                output.get("memory_summary"), output
                            ),
                            "stream": "langgraph",
                        },
                        ensure_ascii=False,
                    )
                    meta_sent = True
            if direct_handled:
                return
            # 嵌套 ReAct 写入的 UI 状态（工具起止），外层事件不一定冒泡
            for status_text in drain_ui_status_queue(ctx):
                yield json.dumps(
                    {"type": "status", "text": status_text},
                    ensure_ascii=False,
                )
            # 工具阶段状态（供 Gradio 显示，避免一直「正在推理」）
            if kind == "on_tool_start":
                tool_name = str(event.get("name") or "")
                if tool_name == "web_search":
                    yield json.dumps(
                        {"type": "status", "text": "🔍 正在联网搜索…"},
                        ensure_ascii=False,
                    )
                elif tool_name == "draw_road":
                    yield json.dumps(
                        {"type": "status", "text": "🛣️ 正在绘制道路平面图…"},
                        ensure_ascii=False,
                    )
                elif tool_name:
                    yield json.dumps(
                        {"type": "status", "text": f"🔧 正在调用工具 {tool_name}…"},
                        ensure_ascii=False,
                    )
            if kind == "on_tool_end":
                tool_name = str(event.get("name") or "")
                if tool_name == "draw_road":
                    drawing = _extract_draw_road_drawing(
                        (event.get("data") or {}).get("output")
                    )
                    if drawing:
                        yield json.dumps(
                            {"type": "drawing", **drawing},
                            ensure_ascii=False,
                        )
                    yield json.dumps(
                        {"type": "status", "text": "✅ 道路图绘制完成，正在整理回答…"},
                        ensure_ascii=False,
                    )
                elif tool_name == "web_search":
                    yield json.dumps(
                        {"type": "status", "text": "✅ 搜索完成，正在整理回答…"},
                        ensure_ascii=False,
                    )
                elif tool_name:
                    yield json.dumps(
                        {
                            "type": "status",
                            "text": f"✅ 工具 {tool_name} 完成，继续生成…",
                        },
                        ensure_ascii=False,
                    )
            if kind == "on_chat_model_stream":
                chunk = (event.get("data") or {}).get("chunk")
                content = getattr(chunk, "content", None) if chunk else None
                # 提取 reasoning_content（推理模型思考过程）
                additional_kwargs = (
                    getattr(chunk, "additional_kwargs", None) or {}
                    if chunk
                    else {}
                )
                reasoning = additional_kwargs.get("reasoning_content")
                if reasoning:
                    _run_id = event.get("run_id")
                    if _run_id:
                        _reasoning_yielded_runs.add(_run_id)
                    if _llm_first_thinking is None:
                        _llm_first_thinking = time.perf_counter()
                        _think_dbg.debug(
                            "[THINK-5 langgraph.stream] 首个 thinking 事件: run_id=%s reasoning=%r",
                            _run_id, str(reasoning)[:50],
                        )
                    _llm_thinking_chars += len(str(reasoning))
                    yield json.dumps(
                        {"type": "thinking", "text": str(reasoning)},
                        ensure_ascii=False,
                    )
                if content:
                    text = str(content)
                    if _llm_first_delta is None:
                        _llm_first_delta = time.perf_counter()
                    _llm_token_count += 1
                    parts.append(text)
                    yield json.dumps(
                        {"type": "delta", "text": text}, ensure_ascii=False
                    )
            # 兜底：当 on_chat_model_stream 未触发时，从 on_chat_model_end 提取 reasoning
            if kind == "on_chat_model_end":
                _run_id = event.get("run_id", "")
                if _run_id not in _reasoning_yielded_runs:
                    _end_output = (event.get("data") or {}).get("output")
                    _msg = None
                    if _end_output is not None:
                        if hasattr(_end_output, "generations") and _end_output.generations:
                            _msg = _end_output.generations[0].message
                        elif hasattr(_end_output, "content"):
                            _msg = _end_output
                    if _msg is not None:
                        _ak = getattr(_msg, "additional_kwargs", None) or {}
                        _reasoning = _ak.get("reasoning_content")
                        if _reasoning:
                            if _llm_first_thinking is None:
                                _llm_first_thinking = time.perf_counter()
                            _llm_thinking_chars += len(str(_reasoning))
                            _think_dbg.debug(
                                "[THINK-5 langgraph.end] 兜底 thinking: run_id=%s reasoning_chars=%d",
                                _run_id, len(str(_reasoning)),
                            )
                            yield json.dumps(
                                {"type": "thinking", "text": str(_reasoning)},
                                ensure_ascii=False,
                            )
                            _reasoning_yielded_runs.add(_run_id)
                        # 当无 on_chat_model_stream 事件时，也兜底输出 content
                        _content = getattr(_msg, "content", None)
                        if _content and not parts:
                            _text = str(_content)
                            if _llm_first_delta is None:
                                _llm_first_delta = time.perf_counter()
                            _llm_token_count += 1
                            parts.append(_text)
                            yield json.dumps(
                                {"type": "delta", "text": _text}, ensure_ascii=False
                            )
            if kind == "on_chain_end" and event.get("name") == "LangGraph":
                data = event.get("data") or {}
                final_state = data.get("output") or {}
    except Exception:
        final = await session.runtime.ainvoke(
            session.compiled,
            input_state,
            ctx,
            enable_rag=use_rag,
            chat_cfg=session.chat_cfg,
        )
        if not meta_sent:
            yield json.dumps(
                {
                    "type": "meta",
                    "evidence_count": int(final.get("evidence_count") or 0),
                    "rag_empty": bool(final.get("rag_empty", True)),
                    "evidences_summary": final.get("evidences_summary") or [],
                    "memory_summary": merge_memory_summary_with_state(
                        final.get("memory_summary"), final
                    ),
                    "stream": "batch",
                },
                ensure_ascii=False,
            )
        text = final.get("assistant_text") or ""
        if text and not parts:
            yield json.dumps({"type": "delta", "text": text}, ensure_ascii=False)
        final_state = final

    # ── LLM 流式计时汇总 ──
    _llm_wall_ms = (time.perf_counter() - _llm_t0) * 1000
    _ttft_ms = None
    if _llm_first_delta is not None:
        _ttft_ms = (_llm_first_delta - _llm_t0) * 1000
    elif _llm_first_thinking is not None:
        _ttft_ms = (_llm_first_thinking - _llm_t0) * 1000
    _tps = None
    if _llm_first_delta is not None and _llm_token_count > 0:
        _dur = time.perf_counter() - _llm_first_delta
        if _dur > 0:
            _tps = round(_llm_token_count / _dur, 1)

    perf_mark(
        ctx,
        "LLM.stream_wall",
        _llm_wall_ms,
        ttft_ms=round(_ttft_ms, 1) if _ttft_ms is not None else None,
        token_count=_llm_token_count,
        thinking_chars=_llm_thinking_chars,
        tokens_per_sec=_tps,
    )
    if _ttft_ms is not None:
        perf_mark(ctx, "LLM.ttft", _ttft_ms)
    perf_finish_turn(ctx, phase="stream_langgraph_events")

    assistant_text = (
        final_state.get("assistant_text") or "".join(parts)
    )
    memory = ctx.require_memory()
    history = await fetch_turn_history(
        memory,
        ctx.request,
        max_turns=session.chat_cfg.max_history_turns,
        turn_buffer=ctx.turn_buffer,
    )
    yield json.dumps(
        {
            "type": "done",
            "assistant_text": assistant_text,
            "session_id": ctx.request.session_id,
            "history_turns": len(history),
            "memory_summary": merge_memory_summary_with_state(
                final_state.get("memory_summary"), final_state
            ),
            "l0_applied": bool(final_state.get("l0_applied")),
        },
        ensure_ascii=False,
    )
