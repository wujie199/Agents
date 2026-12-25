# -*- coding: utf-8 -*-
"""单轮对话：记忆 L1/L2 + 可选 RAG + main_llm。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

from contracts.composition.run_context import RunContext

from memory.adapters.turn_buffer import TurnBuffer

from orchestration.chat.chat_config import ChatAgentConfig, load_chat_config
from orchestration.chat.chat_nodes import build_turn_messages, persist_user_and_assistant
from memory.application.l0_context import maybe_compress_turn_context, store_prompt_tokens_from_response
from memory.application.memory_graph_state import (
    l0_compress_triggered,
    merge_memory_summary_with_state,
    pending_memory_delta_from_ctx,
    resolve_memory_path,
    store_graph_memory_snapshot,
    working_memory_from_ctx,
)
from agents.observability.trace_context import resolve_trace_id
from agents.roles.react_loop import _extract_llm_text, _resolve_turn_buffer
from agents.roles.react_turn import (
    dict_messages_to_lc,
    invoke_direct_llm,
    invoke_react_agent,
)
from agents.roles.retrieval_router import should_use_direct_llm_for_intent


@dataclass
class ChatTurnResult:
    assistant_text: str
    evidence_count: int = 0
    rag_empty: bool = True
    history_turns: int = 0
    evidences_summary: list = None
    memory_summary: dict = None
    retrieval_intent: str = ""
    rag_grade: str = ""
    memory_path: str = ""
    l0_applied: bool = False
    pending_remember: str | None = None
    pending_memory_delta: list = None
    tools_used: list = None
    artifact_kinds: list = None
    drawing: bool = False
    web_search_hit: bool = False
    web_search_prefetch: bool = False
    tool_calls: list = None
    step_count: int = 0
    llm_steps: int = 0
    tool_steps: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model_role: str = ""
    agent_events: list = None
    retrieval_plan: dict = None


def retrieval_plan_from_ctx(ctx: RunContext) -> dict:
    extra = getattr(ctx, "extra", None) or {}
    plan = extra.get("retrieval_plan_audit") if isinstance(extra, dict) else None
    return dict(plan) if isinstance(plan, dict) else {}


async def run_chat_turn(
    ctx: RunContext,
    user_message: str,
    *,
    chat_cfg: Optional[ChatAgentConfig] = None,
    enable_rag: Optional[bool] = None,
    rag_plan: Optional[dict] = None,
    model_role: Optional[str] = None,
    persist: bool = True,
    turn_buffer: Optional[TurnBuffer] = None,
) -> ChatTurnResult:
    """
    执行一轮对话：L1 快照 + 可选 RAG + 历史 turns + LLM，写入 L2。
    """
    req = ctx.request
    trace_id = resolve_trace_id(
        fallback=req.trace_id if req.trace_id not in ("", "api") else None
    )
    if trace_id != req.trace_id:
        ctx.request = replace(req, trace_id=trace_id)

    memory = ctx.require_memory()
    cfg = chat_cfg or load_chat_config()
    use_rag = True
    role = model_role or cfg.model_role

    messages, ev_count, rag_empty, _mem_hash, evidences_summary, memory_summary = await build_turn_messages(
        ctx,
        user_message,
        cfg,
        enable_rag=use_rag,
        rag_plan=rag_plan,
    )

    intent = str((ctx.extra or {}).get("retrieval_intent") or "legacy")
    lc_messages = dict_messages_to_lc(messages)

    rag_hit = bool((ctx.extra or {}).get("rag_evidence_hit"))
    use_direct = should_use_direct_llm_for_intent(
        intent,
        cfg,
        rag_evidence_hit=rag_hit,
        force_direct=bool((ctx.extra or {}).get("force_direct_llm")),
        task_kind=str((ctx.extra or {}).get("task_kind") or "simple"),
    )
    if use_direct:
        assistant_text = await invoke_direct_llm(ctx, lc_messages, cfg)
    else:
        assistant_text = await invoke_react_agent(ctx, lc_messages, cfg)

    post_messages = [*messages, {"role": "assistant", "content": assistant_text}]
    compress_before = int((getattr(ctx, "extra", None) or {}).get("_l0_compress_count") or 0)
    await maybe_compress_turn_context(
        ctx,
        post_messages,
        chat_cfg=cfg,
        memory_snapshot_hash=_mem_hash,
    )
    l0_applied = l0_compress_triggered(ctx, compress_before)
    wm_state = working_memory_from_ctx(ctx)
    wm_state.setdefault("retrieval_intent", intent)
    wm_state["memory_path"] = resolve_memory_path(cfg)
    wm_state["l0_applied"] = l0_applied
    if not wm_state.get("pending_memory_delta"):
        wm_state["pending_memory_delta"] = pending_memory_delta_from_ctx(ctx)
    store_graph_memory_snapshot(ctx, wm_state)
    memory_summary_out = merge_memory_summary_with_state(memory_summary, wm_state)

    buf = _resolve_turn_buffer(ctx, turn_buffer)
    if persist:
        await persist_user_and_assistant(
            ctx,
            user_message=user_message,
            assistant_text=assistant_text,
            turn_buffer=buf,
            chat_cfg=cfg,
        )

    from memory.application.l4_context import get_memory_manager

    mgr = get_memory_manager(ctx)
    if mgr is not None:
        mgr.sync_all(user_message, assistant_text, post_messages, ctx.request)
        mgr.queue_prefetch(user_message, ctx.request)

    from orchestration.chat.chat_nodes import fetch_turn_history

    history = await fetch_turn_history(
        memory, ctx.request, max_turns=cfg.max_history_turns, turn_buffer=buf
    )
    from orchestration.chat.chat_observe import apply_turn_observation, observe_chat_turn

    result = ChatTurnResult(
        assistant_text=assistant_text,
        evidence_count=ev_count,
        rag_empty=rag_empty,
        history_turns=len(history),
        evidences_summary=evidences_summary or [],
        memory_summary=memory_summary_out or {},
        retrieval_intent=intent,
        rag_grade=str(
            (memory_summary_out or {}).get("rag_grade")
            or (ctx.extra or {}).get("rag_grade")
            or ""
        ),
        retrieval_plan=retrieval_plan_from_ctx(ctx),
        memory_path=wm_state["memory_path"],
        l0_applied=l0_applied,
        pending_remember=wm_state.get("pending_remember"),
        pending_memory_delta=list(wm_state.get("pending_memory_delta") or []),
    )
    return apply_turn_observation(result, observe_chat_turn(ctx, messages=post_messages))
