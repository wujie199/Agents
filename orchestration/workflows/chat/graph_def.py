# -*- coding: utf-8 -*-
"""
聊天 LangGraph：prepare → agent → compress（L0）→ persist（L2）。

主路径固定使用 L1/L2/L3/L4 记忆工具

状态 schema 见 memory.application.memory_graph_state.ChatGraphState。
"""

from __future__ import annotations

import time
import os
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES, RemoveMessage

from contracts.composition.run_context import RunContext

from orchestration.chat.chat_config import (
    ChatAgentConfig,
    load_chat_config,
    load_observability_config,
)
from orchestration.chat.chat_nodes import build_turn_messages, persist_user_and_assistant
from memory.application.l0_context import maybe_compress_turn_context
from memory.application.memory_graph_state import (
    ChatGraphState,
    build_prepare_state_patch,
    l0_compress_triggered,
    merge_memory_summary_with_state,
    rehydrate_working_memory_to_ctx,
    store_graph_memory_snapshot,
    sync_pending_deltas_from_hot,
    update_graph_memory_snapshot,
)
from agents.prompts.text_sanitize import strip_model_reasoning
from agents.roles.retrieval_router import should_use_direct_llm_for_intent
from agents.roles.react_turn import (
    dict_messages_to_lc,
    invoke_direct_llm,
    last_ai_text,
    make_react_agent,
)
from orchestration.runtime.adapters.langgraph.model_bridge import filter_messages_for_llm, _message_to_dict
from agents.observability.react_events import stream_react_agent_with_observability
from agents.middleware.compose import wrap_node, compose_middlewares
from agents.middleware.request_context import RequestContextMiddleware
from agents.middleware.tracing import TracingMiddleware
from agents.middleware.timing import TimingMiddleware
from agents.middleware.metrics import MetricsMiddleware
from agents.middleware.logging import LoggingMiddleware
from agents.middleware.policy import PolicyMiddleware
from agents.middleware.privacy import PrivacyMiddleware
from agents.middleware.error_classifier import ErrorClassifierMiddleware
from agents.middleware.audit import AuditMiddleware
from agents.middleware.conversation_audit import ConversationAuditMiddleware


async def _prepare_node(
    state: ChatGraphState, config: RunnableConfig
) -> dict[str, Any]:
    configurable = (config or {}).get("configurable") or {}
    ctx: RunContext = configurable["run_ctx"]
    _node_t0 = time.perf_counter()
    enable_rag = True
    chat_cfg: ChatAgentConfig = configurable.get("chat_cfg") or load_chat_config()
    rehydrate_working_memory_to_ctx(ctx, state)
    sync_pending_deltas_from_hot(ctx)
    user_input = (state.get("user_input") or "").strip()
    if not user_input:
        for msg in reversed(state.get("messages") or []):
            if isinstance(msg, HumanMessage):
                user_input = str(msg.content or "").strip()
                break

    dict_messages, ev_count, rag_empty, mem_hash, evidences_summary, memory_summary = await build_turn_messages(
        ctx,
        user_input,
        chat_cfg,
        enable_rag=enable_rag,
    )
    lc_messages = dict_messages_to_lc(dict_messages)
    from agents.debug.debug_trace import agent_debug

    from memory.application.memory_runtime_debug import perf_mark

    _node_ms = (time.perf_counter() - _node_t0) * 1000
    perf_mark(
        ctx,
        "GRAPH.prepare_node",
        _node_ms,
        evidence_count=ev_count,
        lc_message_count=len(lc_messages),
    )
    # #region agent log
    try:
        from utils.debug_session_log import agent_dbg

        _ex = getattr(ctx, "extra", None) or {}
        agent_dbg(
            "B",
            "orchestration/workflows/chat/graph_def.py:_prepare_node",
            "prepare_done",
            {
                "prepare_ms": round(_node_ms, 1),
                "intent": str(_ex.get("retrieval_intent") or ""),
                "evidence_count": ev_count,
                "rag_empty": rag_empty,
                "rag_grade": str(_ex.get("rag_grade") or ""),
                "web_prefetch": bool(_ex.get("web_search_prefetch")),
                "web_hit": bool(_ex.get("web_search_hit")),
                "force_direct": bool(_ex.get("force_direct_llm")),
            },
        )
    except Exception:
        pass
    # #endregion
    agent_debug(
        "GRAPH-PREPARE",
        "graph_def._prepare_node",
        "LangGraph prepare 节点完成",
        {
            "user_input": user_input[:120],
            "enable_rag": enable_rag,
            "evidence_count": ev_count,
            "rag_empty": rag_empty,
            "lc_message_count": len(lc_messages),
            "memory_tools": chat_cfg.enable_memory_tools,
            "duration_ms": round(_node_ms, 2),
        },
    )
    patch = build_prepare_state_patch(
        user_input=user_input,
        lc_messages=lc_messages,
        ev_count=ev_count,
        rag_empty=rag_empty,
        mem_hash=mem_hash,
        evidences_summary=evidences_summary or [],
        memory_summary=memory_summary or {},
        ctx=ctx,
        chat_cfg=chat_cfg,
    )
    store_graph_memory_snapshot(
        ctx,
        {
            "retrieval_intent": patch.get("retrieval_intent", ""),
            "memory_path": patch.get("memory_path", ""),
            "generation_mode": (memory_summary or {}).get("generation_mode")
            or (getattr(ctx, "extra", None) or {}).get("generation_mode")
            or "",
            "pending_remember": patch.get("pending_remember"),
            "pending_memory_delta": patch.get("pending_memory_delta") or [],
            "l0_applied": False,
        },
    )
    patch["memory_summary"] = merge_memory_summary_with_state(
        patch.get("memory_summary"), patch
    )
    agent_debug(
        "GRAPH-PREPARE",
        "graph_def._prepare_node:memory_path",
        "Hermes 记忆路径",
        {
            "memory_path": patch.get("memory_path"),
            "retrieval_intent": patch.get("retrieval_intent"),
            "pending_remember": bool(patch.get("pending_remember")),
        },
    )
    return patch


async def _compress_node(
    state: ChatGraphState, config: RunnableConfig
) -> dict[str, Any]:
    """L0：回合结束后评估 Zone 3 压缩（不写 L1）。"""
    configurable = (config or {}).get("configurable") or {}
    ctx: RunContext = configurable["run_ctx"]
    chat_cfg: ChatAgentConfig = configurable.get("chat_cfg") or load_chat_config()
    extra = getattr(ctx, "extra", None)
    before_count = int((extra or {}).get("_l0_compress_count") or 0) if isinstance(extra, dict) else 0

    dict_out = [
        d for d in (_message_to_dict(m) for m in (state.get("messages") or [])) if d
    ]
    mem_hash = state.get("memory_snapshot_hash") or ""
    await maybe_compress_turn_context(
        ctx,
        dict_out,
        chat_cfg=chat_cfg,
        memory_snapshot_hash=mem_hash,
    )
    triggered = l0_compress_triggered(ctx, before_count)
    update_graph_memory_snapshot(ctx, l0_applied=triggered)
    from memory.application.memory_runtime_debug import perf_mark, trace_layer_trigger

    trace_layer_trigger(
        ctx,
        "L0",
        "compress_node",
        triggered,
        "threshold_hit" if triggered else "skipped",
    )
    perf_mark(ctx, "GRAPH.compress_node", 0.0, l0_applied=triggered)
    return {"l0_applied": triggered}


async def _persist_node(
    state: ChatGraphState, config: RunnableConfig
) -> dict[str, Any]:
    configurable = (config or {}).get("configurable") or {}
    ctx: RunContext = configurable["run_ctx"]
    _node_t0 = time.perf_counter()
    chat_cfg: ChatAgentConfig = configurable.get("chat_cfg") or load_chat_config()
    user_input = state.get("user_input") or ""
    assistant_text = strip_model_reasoning(
        state.get("assistant_text") or last_ai_text(state.get("messages") or [])
    )

    if user_input and assistant_text:
        await persist_user_and_assistant(
            ctx,
            user_message=user_input,
            assistant_text=assistant_text,
            chat_cfg=chat_cfg,
        )
    from agents.debug.debug_trace import agent_debug

    from memory.application.memory_runtime_debug import perf_mark

    _node_ms = (time.perf_counter() - _node_t0) * 1000
    perf_mark(ctx, "GRAPH.persist_node", _node_ms)
    persisted = bool(user_input and assistant_text)
    agent_debug(
        "GRAPH-PERSIST",
        "graph_def._persist_node",
        "LangGraph persist 节点完成",
        {
            "user_chars": len(user_input or ""),
            "assistant_chars": len(assistant_text or ""),
            "persisted": persisted,
            "duration_ms": round(_node_ms, 2),
        },
    )
    return {"assistant_text": assistant_text}


def _make_sync_compat_wrapped(middlewares, node_fn, node_name):
    """用 middleware 包装节点函数，返回 LangGraph 兼容的异步函数。

    LangGraph 节点签名: async (state, config) -> dict
    wrap_node 返回: async (state, config) -> result
    两者兼容，直接包装即可。
    """
    # wrap_node 是 async 函数返回 wrapped，我们同步调用它来获取 wrapped
    # 但 wrap_node 本身是 async，所以需要 event_loop
    # 改用惰性包装：返回一个 async 函数，首次调用时执行 wrap
    _wrapped = None

    async def _lazy_wrapped(state, config):
        nonlocal _wrapped
        if _wrapped is None:
            _wrapped = await wrap_node(middlewares, node_fn, node_name)
        return await _wrapped(state, config)

    return _lazy_wrapped


def build_chat_langgraph_workflow(
    ctx: RunContext,
    chat_cfg: ChatAgentConfig | None = None,
) -> StateGraph:
    """构建未编译的 StateGraph（外层：prepare → agent → persist）。"""
    cfg = chat_cfg or load_chat_config()
    obs_cfg = load_observability_config()
    react_agent = make_react_agent(ctx, cfg)

    # ── 构建 Middleware 链 ──
    node_thresholds = {
        k: float(v) for k, v in obs_cfg.slow_threshold_ms.items()
    }
    # Audit 放在 Tracing 之前，使 on_exit 时 Tracing 先写入 duration_ms 再审计落盘
    middlewares = compose_middlewares(
        RequestContextMiddleware(trace_header=obs_cfg.trace_header),
        AuditMiddleware(
            persist=obs_cfg.audit_persist,
            audit_log_dir=obs_cfg.audit_log_dir,
        ),
        ConversationAuditMiddleware(
            persist=obs_cfg.audit_persist,
            audit_log_dir=obs_cfg.audit_log_dir,
            audit_content=obs_cfg.audit_content,
            audit_include_retrieval=obs_cfg.audit_include_retrieval,
            audit_include_tools=obs_cfg.audit_include_tools,
            audit_max_content_chars=obs_cfg.audit_max_content_chars,
        ),
        TracingMiddleware(),
        TimingMiddleware(
            slow_threshold_ms=3000,
            node_thresholds=node_thresholds,
        ),
        MetricsMiddleware(node_thresholds=node_thresholds),
        PolicyMiddleware(
            max_qps_per_tenant=obs_cfg.max_qps_per_tenant,
            rate_limit_backend=obs_cfg.rate_limit_backend,
            redis_url=os.environ.get("REDIS_URL"),
        ),
        LoggingMiddleware(),
        PrivacyMiddleware(),
        ErrorClassifierMiddleware(),
    )

    async def _agent_node(
        state: ChatGraphState, config: RunnableConfig
    ) -> dict[str, Any]:
        from memory.application.memory_runtime_debug import perf_mark

        _agent_cfg = (config or {}).get("configurable") or {}
        _agent_ctx = _agent_cfg.get("run_ctx")
        _agent_messages = filter_messages_for_llm(state.get("messages") or [])
        intent = ""
        rag_hit = False
        force_direct = False
        if _agent_ctx is not None and isinstance(
            getattr(_agent_ctx, "extra", None), dict
        ):
            intent = str(_agent_ctx.extra.get("retrieval_intent") or "")
            rag_hit = bool(_agent_ctx.extra.get("rag_evidence_hit"))
            force_direct = bool(_agent_ctx.extra.get("force_direct_llm"))
        task_kind = "simple"
        if _agent_ctx is not None and isinstance(
            getattr(_agent_ctx, "extra", None), dict
        ):
            task_kind = str(_agent_ctx.extra.get("task_kind") or "simple")
        use_direct = should_use_direct_llm_for_intent(
            intent,
            cfg,
            rag_evidence_hit=rag_hit,
            force_direct=force_direct,
            task_kind=task_kind,
        )
        if _agent_ctx is not None and isinstance(getattr(_agent_ctx, "extra", None), dict):
            _agent_ctx.extra["_agent_path"] = "direct_llm" if use_direct else "react"
        # #region agent log
        try:
            from utils.debug_session_log import agent_dbg

            agent_dbg(
                "D",
                "orchestration/workflows/chat/graph_def.py:_agent_node",
                "agent_start",
                {
                    "intent": intent,
                    "use_direct": use_direct,
                    "force_direct": force_direct,
                    "rag_hit": rag_hit,
                    "msg_count": len(_agent_messages),
                },
            )
        except Exception:
            pass
        # #endregion
        _agent_t0 = time.perf_counter()
        if use_direct:
            assistant_text = strip_model_reasoning(
                await invoke_direct_llm(_agent_ctx, _agent_messages, cfg)
            )
            out_messages = list(_agent_messages)
            if assistant_text:
                from langchain_core.messages import AIMessage

                out_messages = [*out_messages, AIMessage(content=assistant_text)]
        else:
            # astream_events(v2) 记录 tool/LLM 指标，并保留 reasoning 流式能力
            out_messages = await stream_react_agent_with_observability(
                react_agent,
                _agent_messages,
                config,
                _agent_ctx,
            )
            assistant_text = strip_model_reasoning(last_ai_text(out_messages))
            if _agent_ctx is not None and isinstance(getattr(_agent_ctx, "extra", None), dict):
                from orchestration.chat.chat_observe import observe_chat_turn

                observed = observe_chat_turn(_agent_ctx, messages=out_messages)
                _agent_ctx.extra["tools_used"] = list(observed.get("tools_used") or [])
                _agent_ctx.extra["artifact_kinds"] = list(observed.get("artifact_kinds") or [])
                _agent_ctx.extra["drawing"] = bool(observed.get("drawing"))
                _agent_ctx.extra["tool_calls"] = list(observed.get("tool_calls") or [])
        _agent_ms = (time.perf_counter() - _agent_t0) * 1000
        # #region agent log
        try:
            from utils.debug_session_log import agent_dbg

            agent_dbg(
                "D",
                "orchestration/workflows/chat/graph_def.py:_agent_node",
                "agent_done",
                {
                    "agent_ms": round(_agent_ms, 1),
                    "use_direct": use_direct,
                    "assistant_chars": len(assistant_text or ""),
                },
            )
        except Exception:
            pass
        # #endregion
        perf_mark(
            _agent_ctx,
            "GRAPH.agent_llm",
            _agent_ms,
            message_count=len(_agent_messages),
            direct_llm=use_direct,
            intent=intent,
        )
        return {
            "messages": [
                RemoveMessage(id=REMOVE_ALL_MESSAGES),
                *out_messages,
            ],
            "assistant_text": assistant_text,
        }

    graph = StateGraph(ChatGraphState)
    # 用 middleware 包装关键节点
    _wrapped_prepare = _make_sync_compat_wrapped(middlewares, _prepare_node, "prepare")
    _wrapped_agent = _make_sync_compat_wrapped(middlewares, _agent_node, "agent")
    _wrapped_compress = _make_sync_compat_wrapped(middlewares, _compress_node, "compress")
    _wrapped_persist = _make_sync_compat_wrapped(middlewares, _persist_node, "persist")
    graph.add_node("prepare", _wrapped_prepare)
    graph.add_node("agent", _wrapped_agent)
    graph.add_node("compress", _wrapped_compress)
    graph.add_node("persist", _wrapped_persist)
    graph.add_edge(START, "prepare")
    graph.add_edge("prepare", "agent")
    graph.add_edge("agent", "compress")
    graph.add_edge("compress", "persist")
    graph.add_edge("persist", END)
    return graph
