# -*- coding: utf-8 -*-
"""对话图节点：记忆 L1/L2 + RAG 准备与 L2 持久化（供 LangGraph / chat_turn 共用）。"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import Any, List, Optional

from contracts.composition.run_context import RunContext
from contracts.domain.evidence import DegradedReason, EvidenceBundle
from contracts.ports.memory import TurnRecord

from agents.prompts.text_sanitize import (
    sanitize_memory_text_for_chat,
    sanitize_turn_content,
    strip_model_reasoning,
)
from orchestration.chat.chat_config import ChatAgentConfig
from agents.context_builder import prepare_session_context
from agents.roles.retrieval_router import (
    build_retrieval_plan_async,
    should_prefetch_web_search,
    should_use_direct_llm_for_intent,
)
from agents.debug.debug_trace import agent_debug, summarize_messages
from memory.application.memory_runtime_debug import (
    clear_layer_triggers,
    log_layer_trigger_summary,
    perf_await,
    perf_mark,
    perf_sync,
    trace_layer_trigger,
)
from agents.context_builder import (
    is_name_intro_query,
    is_name_recall_query,
    is_recall_stored_fact_query,
)
from memory.application.name_remember import auto_remember_name_intro
from memory.application.l0_context import apply_l0_to_turn_messages, maybe_precheck_l0_context
from memory.application.l4_context import apply_l4_prefetch_to_messages
from agents.roles.evidence_fusion import fuse_evidence
from agents.roles.rag_relevance import (
    assess_rag_grade,
    should_run_web_for_grade,
)
from agents.prompts.prompt_builder import (
    CLARIFY_HINT,
    EVIDENCE_GROUNDING_RULES,
    MULTI_SOURCE_GROUNDING_RULES,
    PROFILE_NAME_HINT,
    RAG_MISS_ANSWER_HINT,
    RAG_MISS_WEB_ONLY_HINT,
    RECALL_STORED_FACT_HINT,
    SKILL_TOOL_HINT,
    WEB_PREFETCH_ANSWER_HINT,
    build_chat_messages,
    filter_evidence_bundle,
    format_evidence_bundle,
    format_rag_miss_notice,
    format_web_search_evidence,
)


async def fetch_turn_history(
    memory: Any,
    request: Any,
    *,
    max_turns: int,
    turn_buffer: Any = None,
) -> List[dict]:
    if max_turns <= 0:
        return []
    rows = await memory.list_turns(request, limit=max_turns * 2 + 10)
    if turn_buffer is not None and hasattr(turn_buffer, "pending_turns_for"):
        rows = [*rows, *turn_buffer.pending_turns_for(request)]
    history: List[dict] = []
    for row in rows:
        role = row.get("role")
        if role in ("user", "assistant"):
            content = sanitize_turn_content(row.get("content"), role=role)
            if content:
                history.append({**row, "content": content})
    if len(history) > max_turns * 2:
        history = history[-(max_turns * 2) :]
    return history


async def retrieve_rag_bundle(
    ctx: RunContext,
    query: str,
    *,
    plan: Optional[dict] = None,
) -> EvidenceBundle:
    agent_debug(
        "RAG-C",
        "chat_nodes.retrieve_rag_bundle:entry",
        "RAG 检索开始",
        {
            "query_preview": query[:120],
            "rag_port": ctx.rag is not None,
            "tenant_id": getattr(ctx.request, "tenant_id", None),
            "session_id": getattr(ctx.request, "session_id", None),
        },
    )
    if ctx.rag is None:
        trace_layer_trigger(ctx, "RAG", "route_and_retrieve", False, "rag_not_configured")
        bundle = EvidenceBundle.empty_bundle(
            DegradedReason.VECTOR_UNAVAILABLE,
            "rag_not_configured",
        )
        agent_debug(
            "RAG-C",
            "chat_nodes.retrieve_rag_bundle:no_port",
            "RAGPort 未注入",
            {"empty": True, "error_code": "rag_not_configured"},
        )
        return bundle
    rag_tenant = (getattr(ctx, "extra", None) or {}).get("rag_tenant_id")
    if not rag_tenant:
        from agents.context_factory import resolve_rag_tenant_id

        _data_dir = (getattr(ctx, "extra", None) or {}).get("data_dir") or "data"
        rag_tenant = resolve_rag_tenant_id(
            ctx.request, profile="dev", data_dir=str(_data_dir)
        )
    rag_request = (
        replace(ctx.request, tenant_id=rag_tenant)
        if rag_tenant and rag_tenant != ctx.request.tenant_id
        else ctx.request
    )
    agent_debug(
        "RAG-C",
        "chat_nodes.retrieve_rag_bundle:tenant",
        "RAG 检索 tenant",
        {
            "memory_tenant": ctx.request.tenant_id,
            "rag_tenant": rag_request.tenant_id,
            "chroma_dir": (getattr(ctx, "extra", None) or {}).get("rag_chroma_dir"),
        },
    )

    # RAG 缓存由 RAGPort（Redis）统一处理
    import time as _time

    _rag_t0 = _time.perf_counter()
    bundle = await ctx.rag.route_and_retrieve(query, rag_request, plan=plan)
    perf_mark(
        ctx,
        "RAG.route_and_retrieve",
        (_time.perf_counter() - _rag_t0) * 1000,
        evidence_count=len(bundle.evidences or []),
    )
    agent_debug(
        "RAG-D",
        "chat_nodes.retrieve_rag_bundle:result",
        "RAG 检索完成",
        {
            "empty": bundle.empty,
            "degraded": bundle.is_degraded(),
            "degraded_reason": (
                bundle.degraded_reason.value if bundle.degraded_reason else None
            ),
            "error_code": bundle.error_code,
            "evidence_count": len(bundle.evidences or []),
            "evidences": [
                {
                    "id": ev.id,
                    "score": round(ev.score, 4),
                    "citation": ev.citation,
                    "content_preview": (ev.content or "")[:150],
                }
                for ev in (bundle.evidences or [])[:5]
            ],
            "plan_mode": (bundle.plan or {}).get("mode"),
        },
    )
    return bundle


async def build_turn_messages(
    ctx: RunContext,
    user_message: str,
    cfg: ChatAgentConfig,
    *,
    enable_rag: bool,
    rag_plan: Optional[dict] = None,
) -> tuple[list[dict[str, str]], int, bool, str, list[dict], dict]:
    """返回 (llm_messages, evidence_count, rag_empty, memory_snapshot_hash, evidences_summary, memory_summary)。"""
    span_attrs: dict[str, Any] = {}
    return await _build_turn_messages_body(
        ctx,
        user_message,
        cfg,
        enable_rag=enable_rag,
        rag_plan=rag_plan,
        span_attrs=span_attrs,
    )


async def _build_turn_messages_body(
    ctx: RunContext,
    user_message: str,
    cfg: ChatAgentConfig,
    *,
    enable_rag: bool,
    rag_plan: Optional[dict] = None,
    span_attrs: dict[str, Any],
) -> tuple[list[dict[str, str]], int, bool, str, list[dict], dict]:
    """build_turn_messages 实现体。"""
    del enable_rag
    enable_rag = True
    clear_layer_triggers(ctx)
    if isinstance(getattr(ctx, "extra", None), dict):
        ctx.extra.pop("force_direct_llm", None)
    memory = ctx.require_memory()
    await perf_await(ctx, "L2.ensure_session", memory.ensure_session(ctx.request))
    trace_layer_trigger(
        ctx, "L2", "ensure_session", True, "session_row_exists_or_created"
    )

    snap = perf_sync(ctx, "L1.compose_snapshot", memory.compose_prompt_snapshot, ctx.request)
    trace_layer_trigger(
        ctx,
        "L1",
        "compose_prompt_snapshot",
        True,
        "inject_hot_memory",
        data={
            "hash": snap.hash,
            "chars": len(snap.memory_text or ""),
        },
    )
    agent_debug(
        "MEM-L1",
        "chat_nodes.build_turn_messages:l1",
        "L1 热记忆快照",
        {
            "hash": snap.hash,
            "memory_chars": len(snap.memory_text or ""),
            "memory_preview": (snap.memory_text or "")[:400],
        },
    )

    # 意图识别先看最近对话，再决定简单任务还是复杂任务
    history = await perf_await(
        ctx,
        "L2.load_history",
        fetch_turn_history(
            memory,
            ctx.request,
            max_turns=cfg.max_history_turns,
            turn_buffer=ctx.turn_buffer,
        ),
        history_count_hint=cfg.max_history_turns,
    )
    retrieval_plan = await perf_await(
        ctx,
        "ROUTER.build_plan",
        build_retrieval_plan_async(
            user_message,
            cfg,
            enable_rag=enable_rag,
            models=ctx.models,
            ctx=ctx,
            history=history,
        ),
        query=user_message,
    )
    trace_layer_trigger(
        ctx,
        "L2",
        "load_turn_history",
        True,
        "list_turns+buffer",
        data={
            "history_count": len(history),
            "max_history_turns": cfg.max_history_turns,
        },
    )
    if isinstance(getattr(ctx, "extra", None), dict):
        ctx.extra["retrieval_intent"] = retrieval_plan.intent
        ctx.extra["retrieval_plan_audit"] = retrieval_plan.to_audit_dict()
        ctx.extra["task_kind"] = retrieval_plan.task_kind
        ctx.extra["one_step"] = retrieval_plan.one_step
        ctx.extra["complexity_reason"] = retrieval_plan.complexity_reason
        ctx.extra["task_steps"] = [dict(step) for step in retrieval_plan.task_steps]

    from memory.application.memory_graph_state import sync_pending_deltas_from_hot

    sync_pending_deltas_from_hot(ctx)

    pending_remember = await auto_remember_name_intro(
        ctx,
        user_message,
        cfg,
        intent=retrieval_plan.intent,
    )
    if isinstance(getattr(ctx, "extra", None), dict):
        if pending_remember:
            ctx.extra["pending_remember"] = pending_remember
        # 姓名自述 / 姓名回忆：确定性处理后跳过 ReAct，避免卡在 tool_call
        if (
            is_name_intro_query(user_message)
            and (retrieval_plan.intent == "profile" or pending_remember)
        ) or (
            retrieval_plan.intent in ("profile", "recall")
            and is_name_recall_query(user_message)
        ):
            ctx.extra["force_direct_llm"] = True
    from memory.application.memory_views import list_pending_l1_deltas

    complex_task = retrieval_plan.task_kind == "complex"
    parallel_rag = (
        enable_rag
        and retrieval_plan.run_rag
        and retrieval_plan.intent not in ("recall",)
        and not complex_task
    )
    web_intent_ok = should_prefetch_web_search(retrieval_plan.intent, cfg) and not complex_task
    policy = str(getattr(cfg, "web_search_policy", "on_weak") or "on_weak").lower()
    # always：可与 RAG/记忆三路并行；其余策略先内检再按 grade 决定是否外搜
    prefetch_web_eager = web_intent_ok and policy == "always"
    bundle: EvidenceBundle | None = None
    web_payload: dict[str, Any] | None = None
    web_trigger_reason = "not_considered"

    async def _prefetch_web_search() -> dict[str, Any]:
        from infra.tools.builtins.web_search import web_search as _web_search

        max_results = max(1, min(int(cfg.web_search_prefetch_max_results or 5), 10))
        return await _web_search(query=user_message, max_results=max_results)

    session_coro = perf_await(
        ctx,
        "CTX.prepare_session_context",
        prepare_session_context(
            ctx,
            history,
            user_message,
            cfg,
            retrieval_plan=(
                replace(
                    retrieval_plan,
                    run_session_search=False,
                    run_skill=False,
                    run_l4=False,
                )
                if complex_task
                else retrieval_plan
            ),
        ),
        intent=retrieval_plan.intent,
        query=user_message,
    )
    if parallel_rag and prefetch_web_eager:
        session_ctx, bundle, web_payload = await asyncio.gather(
            session_coro,
            perf_await(
                ctx,
                "RAG.retrieve_bundle",
                retrieve_rag_bundle(ctx, user_message, plan=rag_plan),
                query=user_message,
            ),
            perf_await(
                ctx,
                "WEB.prefetch_search",
                _prefetch_web_search(),
                query=user_message,
            ),
        )
        web_trigger_reason = "policy_always"
    elif parallel_rag:
        session_ctx, bundle = await asyncio.gather(
            session_coro,
            perf_await(
                ctx,
                "RAG.retrieve_bundle",
                retrieve_rag_bundle(ctx, user_message, plan=rag_plan),
                query=user_message,
            ),
        )
    elif prefetch_web_eager:
        session_ctx, web_payload = await asyncio.gather(
            session_coro,
            perf_await(
                ctx,
                "WEB.prefetch_search",
                _prefetch_web_search(),
                query=user_message,
            ),
        )
        web_trigger_reason = "policy_always"
    else:
        session_ctx = await session_coro

    trimmed_history = session_ctx.trimmed_history
    session_context = session_ctx.extra_text
    agent_debug(
        "RETRIEVAL",
        "chat_nodes.build_turn_messages:plan",
        "检索编排计划",
        {
            **retrieval_plan.to_debug_dict(),
            "web_search_policy": policy,
            "web_intent_ok": web_intent_ok,
            "prefetch_web_eager": prefetch_web_eager,
        },
    )
    agent_debug(
        "MEM-L2-HIST",
        "chat_nodes.build_turn_messages:history",
        "L2 会话历史",
        {
            "history_count": len(history),
            "trimmed_count": len(trimmed_history),
            "session_context_chars": len(session_context or ""),
            "max_history_turns": cfg.max_history_turns,
            "turns": [
                {
                    "role": t.get("role"),
                    "chars": len(t.get("content") or ""),
                    "preview": (t.get("content") or "")[:80],
                }
                for t in trimmed_history[-6:]
            ],
        },
    )

    evidence_text = ""
    run_rag = enable_rag and retrieval_plan.run_rag and not complex_task
    if (
        run_rag
        and cfg.recall_skip_rag_when_prefetch_hit
        and retrieval_plan.intent == "recall"
        and session_ctx.recall_prefetch_hit
    ):
        run_rag = False
        trace_layer_trigger(
            ctx, "RAG", "retrieve", False, "recall_prefetch_hit"
        )
        agent_debug(
            "RAG-SKIP",
            "chat_nodes.build_turn_messages:recall_prefetch_hit",
            "回忆预检索已命中，跳过 RAG",
            {"recall_chars": len(session_ctx.recall_prefetch or "")},
        )
    if (
        run_rag
        and cfg.recall_skip_rag_when_prefetch_miss
        and retrieval_plan.intent == "recall"
        and retrieval_plan.run_session_search
        and not session_ctx.recall_prefetch_hit
    ):
        run_rag = False
        trace_layer_trigger(
            ctx, "RAG", "retrieve", False, "recall_prefetch_miss"
        )
        agent_debug(
            "RAG-SKIP",
            "chat_nodes.build_turn_messages:recall_prefetch_miss",
            "回忆预检索无结果，跳过 RAG",
            {"intent": retrieval_plan.intent},
        )
    if run_rag and bundle is None:
        trace_layer_trigger(
            ctx, "RAG", "retrieve", True, "plan_or_gating",
            data={"intent": retrieval_plan.intent},
        )
        bundle = await perf_await(
            ctx,
            "RAG.retrieve_bundle",
            retrieve_rag_bundle(ctx, user_message, plan=rag_plan),
            query=user_message,
        )
    elif run_rag and bundle is not None:
        trace_layer_trigger(
            ctx,
            "RAG",
            "retrieve",
            True,
            "parallel_with_context",
            data={"intent": retrieval_plan.intent},
        )
    if run_rag and bundle is not None:
        bundle = filter_evidence_bundle(
            bundle,
            min_score=cfg.rag_min_score,
            min_keep=cfg.rag_min_keep,
        )
    # 先分级，再决定是否外搜 / 是否用多源约束
    from infra.infrastructure.observability.langfuse_trace import (
        langfuse_stage_sync,
        set_stage_io,
    )

    with langfuse_stage_sync(
        "ROUTER.assess_rag_grade",
        metadata={"intent": retrieval_plan.intent},
        input={"query": user_message, "has_bundle": bool(run_rag and bundle)},
    ) as grade_attrs:
        rag_grade_result = assess_rag_grade(
            user_message,
            bundle if run_rag else None,
            cfg,
        )
        set_stage_io(
            grade_attrs,
            output={
                "grade": rag_grade_result.grade,
                "reason": getattr(rag_grade_result, "reason", None),
                "top_score": getattr(rag_grade_result, "top_score", None),
            },
        )
    rag_grade = rag_grade_result.grade

    run_web = False
    if web_intent_ok and web_payload is None:
        run_web, web_trigger_reason = should_run_web_for_grade(rag_grade, cfg)
        if run_web:
            web_payload = await perf_await(
                ctx,
                "WEB.prefetch_search",
                _prefetch_web_search(),
                query=user_message,
                trigger=web_trigger_reason or "on_grade",
            )
    elif web_intent_ok and web_payload is not None:
        run_web = True
        if web_trigger_reason == "not_considered":
            web_trigger_reason = "policy_always"

    if web_intent_ok:
        web_ok = bool(
            isinstance(web_payload, dict)
            and web_payload.get("ok")
            and (web_payload.get("results") or [])
        )
        trace_layer_trigger(
            ctx,
            "WEB",
            "prefetch_search",
            bool(run_web),
            web_trigger_reason,
            data={
                "ok": bool(isinstance(web_payload, dict) and web_payload.get("ok")),
                "hit": web_ok,
                "rag_grade": rag_grade,
                "policy": policy,
                "result_count": len((web_payload or {}).get("results") or [])
                if isinstance(web_payload, dict)
                else 0,
            },
        )
    else:
        run_web = False

    prefetch_web = bool(run_web)
    if run_rag and bundle is not None:
        # 有联网预取时改用多源约束，避免「仅依据知识库」挡住网页
        evidence_text = format_evidence_bundle(
            bundle,
            max_chars=cfg.max_evidence_chars,
            max_items=cfg.max_evidence_items,
            min_score=cfg.rag_min_score,
            min_keep=cfg.rag_min_keep,
            strict_grounding=cfg.evidence_strict_grounding and not prefetch_web,
        )
        if evidence_text.strip() and not evidence_text.strip().startswith("【"):
            evidence_text = f"【知识库检索】\n{evidence_text}"
    elif enable_rag and retrieval_plan.skip_rag_reason:
        trace_layer_trigger(
            ctx,
            "RAG",
            "retrieve",
            False,
            retrieval_plan.skip_rag_reason or "orchestration",
        )
        agent_debug(
            "RAG-SKIP",
            "chat_nodes.build_turn_messages:rag_orchestrated",
            "RAG 编排跳过",
            {
                "reason": retrieval_plan.skip_rag_reason,
                "intent": retrieval_plan.intent,
                "query_preview": user_message[:80],
            },
        )
    elif enable_rag and not retrieval_plan.run_rag:
        trace_layer_trigger(
            ctx,
            "RAG",
            "retrieve",
            False,
            f"intent={retrieval_plan.intent}",
        )
        agent_debug(
            "RAG-SKIP",
            "chat_nodes.build_turn_messages:rag_gated",
            "RAG 门控跳过（寒暄/过短/编排）",
            {
                "query_preview": user_message[:80],
                "intent": retrieval_plan.intent,
            },
        )
    elif not enable_rag:
        trace_layer_trigger(ctx, "RAG", "retrieve", False, "enable_rag=false")
        agent_debug(
            "RAG-SKIP",
            "chat_nodes.build_turn_messages:rag_off",
            "RAG 已关闭 (--no-rag)",
            {"enable_rag": False},
        )

    rag_attempted = bool(run_rag)

    agent_debug(
        "RAG-D",
        "chat_nodes.build_turn_messages:evidence_text",
        "RAG 注入 prompt 的 evidence 块",
        {
            "evidence_chars": len(evidence_text),
            "evidence_preview": evidence_text[:300] if evidence_text else "",
        },
    )

    # 混合意图证据融合：recall_and_knowledge 时融合 recall + RAG 结果
    if (
        retrieval_plan.intent == "recall_and_knowledge"
        and cfg.recall_rag_fusion
        and session_ctx.recall_prefetch
    ):
        from infra.infrastructure.observability.langfuse_trace import (
            langfuse_stage_sync,
            set_stage_io,
        )

        with langfuse_stage_sync(
            "FUSION.evidence_fusion",
            input={"intent": retrieval_plan.intent},
        ) as fusion_attrs:
            fused = fuse_evidence(
                session_ctx.recall_prefetch,
                evidence_text,
                cfg,
                max_chars=cfg.max_evidence_chars,
                max_items=cfg.max_evidence_items,
            )
            set_stage_io(
                fusion_attrs,
                output={
                    "recall_count": fused.recall_count,
                    "rag_count": fused.rag_count,
                    "deduped_count": fused.deduped_count,
                    "fused_chars": len(fused.evidence_text or ""),
                    "preview": (fused.evidence_text or "")[:200],
                },
            )
        if fused.evidence_text:
            evidence_text = fused.evidence_text
            trace_layer_trigger(
                ctx,
                "FUSION",
                "evidence_fusion",
                True,
                "recall_and_knowledge",
                data={
                    "recall_count": fused.recall_count,
                    "rag_count": fused.rag_count,
                    "deduped_count": fused.deduped_count,
                    "fused_chars": len(fused.evidence_text),
                },
            )

    rag_has_evidence = bool(bundle and bundle.evidences)
    # 只有完全没搜到才算知识库未命中；有片段就交给模型判断
    rag_miss = rag_attempted and not rag_has_evidence
    rag_evidence_hit = rag_has_evidence
    web_evidence_text = ""
    if prefetch_web and isinstance(web_payload, dict):
        web_evidence_text = format_web_search_evidence(
            web_payload,
            max_items=max(1, min(int(cfg.web_search_prefetch_max_results or 5), 10)),
            max_chars=max(800, cfg.max_evidence_chars // 2),
        )
    web_hit = bool(web_evidence_text.strip())

    if (
        rag_miss
        and cfg.refuse_hallucination_on_rag_miss
        and retrieval_plan.intent in ("knowledge", "recall_and_knowledge")
    ):
        miss_notice = format_rag_miss_notice(bundle, strict=True)
        if evidence_text.strip() and web_hit:
            evidence_text = f"{miss_notice}\n\n{evidence_text.rstrip()}"
        elif not web_hit:
            evidence_text = miss_notice
        trace_layer_trigger(
            ctx,
            "RAG",
            "retrieve",
            True,
            "miss_no_hallucination",
            data={"intent": retrieval_plan.intent, "web_hit": web_hit},
        )

    if web_evidence_text:
        if evidence_text.strip():
            evidence_text = f"{evidence_text.rstrip()}\n\n{web_evidence_text}"
        else:
            evidence_text = web_evidence_text
        if prefetch_web:
            evidence_text = f"{evidence_text.rstrip()}\n\n{MULTI_SOURCE_GROUNDING_RULES}"
            if rag_miss and "未找到" not in evidence_text:
                evidence_text = (
                    f"{evidence_text.rstrip()}\n"
                    "知识库未检索到片段时，请明确说明当前知识库中未找到相关资料；"
                    "联网结果同样无法回答时，不要编造。"
                )
    elif rag_has_evidence and evidence_text.strip() and cfg.evidence_strict_grounding:
        if "【回答约束】" not in evidence_text:
            evidence_text = f"{evidence_text.rstrip()}\n\n{EVIDENCE_GROUNDING_RULES}"

    ev_count = len(bundle.evidences) if bundle and bundle.evidences else 0
    if isinstance(getattr(ctx, "extra", None), dict):
        ctx.extra["rag_evidence_hit"] = rag_evidence_hit
        ctx.extra["rag_attempted"] = rag_attempted
        ctx.extra["rag_grade"] = rag_grade
        ctx.extra["rag_grade_audit"] = rag_grade_result.to_audit_dict()
        ctx.extra["web_search_prefetch"] = prefetch_web
        ctx.extra["web_search_hit"] = web_hit
        ctx.extra["web_trigger_reason"] = web_trigger_reason
        _gen_direct = should_use_direct_llm_for_intent(
            retrieval_plan.intent,
            cfg,
            rag_evidence_hit=rag_evidence_hit,
            force_direct=bool(ctx.extra.get("force_direct_llm")),
            task_kind=retrieval_plan.task_kind,
        )
        ctx.extra["generation_mode"] = "pipeline" if _gen_direct else "react"

    tool_hints = ""
    if (
        retrieval_plan.intent == "profile"
        and is_name_intro_query(user_message)
    ):
        tool_hints = PROFILE_NAME_HINT
        if pending_remember and cfg.remember_require_hitl:
            tool_hints += (
                f"\n【系统】已自动加入待确认记忆：{pending_remember}。"
                "请向用户说明可用 /confirm 确认写入 L1。"
            )
        elif not cfg.remember_require_hitl:
            tool_hints += "\n【系统】姓名已写入长期记忆，请直接确认，不要要求用户 /confirm。"
    elif retrieval_plan.intent == "skill":
        tool_hints = SKILL_TOOL_HINT
        if session_context and "【可用技能】" in session_context:
            tool_hints += "\n【系统】技能候选已注入上下文，优先选用上方列表中的 skill_id。"
    elif (
        retrieval_plan.intent == "profile"
        and not is_name_intro_query(user_message)
    ):
        if is_name_recall_query(user_message):
            tool_hints = (
                "【回答提示】请根据上方 L1 记忆中的姓名/称呼如实回答；"
                "若没有记录就说明尚未记住。不要调用工具，不要要求 /confirm。"
            )
        else:
            # 行动层写记忆（非姓名自述）
            tool_hints = (
                "【工具提示】用户要写入长期偏好/事实时，请调用 remember_user_fact 或 memory；"
                "不要用 web_search 回答知识问题。"
            )
    elif retrieval_plan.intent == "recall" and is_recall_stored_fact_query(
        user_message
    ):
        tool_hints = RECALL_STORED_FACT_HINT
    elif (
        retrieval_plan.intent == "recall"
        and retrieval_plan.run_session_search
        and not session_ctx.recall_prefetch_hit
        and cfg.recall_tool_hint_on_miss
    ):
        # 主路径直连：预取未命中时勿提示调工具
        tool_hints = (
            "【回答提示】本轮会话回忆预检索未命中。"
            "请据当前可见对话如实说明；不要编造未出现的历史内容。"
        )
    elif retrieval_plan.intent == "clarify":
        tool_hints = CLARIFY_HINT
    elif (
        rag_miss
        and retrieval_plan.intent in ("knowledge", "recall_and_knowledge")
    ):
        tool_hints = RAG_MISS_WEB_ONLY_HINT if web_hit else RAG_MISS_ANSWER_HINT

    if prefetch_web and retrieval_plan.intent in (
        "knowledge",
        "recall_and_knowledge",
    ):
        if not (rag_miss and not web_hit):
            tool_hints = (
                f"{tool_hints}\n{WEB_PREFETCH_ANSWER_HINT}".strip()
                if tool_hints
                else WEB_PREFETCH_ANSWER_HINT
            )

    if complex_task:
        from agents.roles.task_planner import format_task_plan_hint

        plan_hint = format_task_plan_hint(
            retrieval_plan.task_steps,
            reason=retrieval_plan.complexity_reason,
        )
        if plan_hint:
            tool_hints = f"{tool_hints}\n{plan_hint}".strip() if tool_hints else plan_hint

    messages = build_chat_messages(
        memory_system=sanitize_memory_text_for_chat(snap.memory_text),
        user_message=user_message,
        evidence_text=evidence_text,
        session_context_text=session_context,
        history=trimmed_history,
        tool_hints=tool_hints,
    )
    messages = await apply_l4_prefetch_to_messages(ctx, messages, user_message)
    messages = apply_l0_to_turn_messages(
        ctx,
        messages,
        memory_snapshot_hash=snap.hash,
        chat_cfg=cfg,
    )
    messages = await maybe_precheck_l0_context(
        ctx,
        messages,
        chat_cfg=cfg,
        memory_snapshot_hash=snap.hash,
    )
    agent_debug(
        "PROMPT",
        "chat_nodes.build_turn_messages:assembled",
        "最终 LLM messages 组装",
        summarize_messages(messages),
    )
    log_layer_trigger_summary(
        ctx,
        user_message=user_message,
        extra={
            "evidence_count": ev_count,
            "rag_empty": bundle.empty if bundle else True,
            "evidence_chars": len(evidence_text),
        },
    )
    _summary_part = ""
    if session_context and "【更早对话摘要】" in session_context:
        _si = session_context.find("【更早对话摘要】")
        _rest = session_context[_si:]
        _next = _rest.find("\n\n【", len("【更早对话摘要】"))
        _summary_part = _rest[:_next] if _next > 0 else _rest
    from memory.application.memory_runtime_debug import (
        chat_config_verify_snapshot,
        is_memory_runtime_debug,
        trace_write,
    )

    if is_memory_runtime_debug():
        trace_write(
            hypothesis_id="VERIFY-R2",
            location="chat_nodes.build_turn_messages:verify",
            message="per-turn verification",
            data={
                "query_preview": (user_message or "")[:80],
                "intent": retrieval_plan.intent,
                "channels": retrieval_plan.to_debug_dict().get("channels"),
                "run_session_search": retrieval_plan.run_session_search,
                "run_rag_planned": retrieval_plan.run_rag,
                "run_rag_actual": bool(run_rag and bundle),
                "run_l4": retrieval_plan.run_l4,
                "recall_prefetch_hit": session_ctx.recall_prefetch_hit,
                "has_session_search_block": any(
                    marker in (session_context or "")
                    for marker in (
                        "【会话回忆检索】",
                        "【跨会话回忆检索】",
                        "【会话相关检索】",
                        "【跨会话相关】",
                    )
                ),
                "has_recall_block": any(
                    marker in (session_context or "")
                    for marker in (
                        "【会话回忆检索】",
                        "【跨会话回忆检索】",
                        "【会话相关检索】",
                        "【跨会话相关】",
                    )
                ),
                "has_l4_block": "【外部画像 L4】" in (session_context or ""),
                "summary_has_assistant": "assistant:" in _summary_part.lower(),
                "summary_user_only_cfg": cfg.rolling_summary_user_only,
                "has_grounding_rules": "【回答约束】" in evidence_text,
                "has_tool_hints": bool(tool_hints),
                "config": chat_config_verify_snapshot(cfg),
            },
            run_id=getattr(ctx.request, "session_id", None) or "default",
        )
    from memory.application.memory_metrics import record_turn_decision

    record_turn_decision(
        ctx,
        {
            "intent": retrieval_plan.intent,
            "channels": retrieval_plan.to_debug_dict().get("channels"),
            "skip_rag_reason": retrieval_plan.skip_rag_reason,
            "recall_prefetch_hit": session_ctx.recall_prefetch_hit,
            "run_rag": bool(run_rag),
            "rag_grade": rag_grade,
            "prefetch_web_search": prefetch_web,
            "web_search_hit": web_hit,
            "web_trigger_reason": web_trigger_reason,
            "evidence_count": ev_count,
            "direct_llm": should_use_direct_llm_for_intent(
                retrieval_plan.intent,
                cfg,
                rag_evidence_hit=rag_evidence_hit,
                force_direct=bool((ctx.extra or {}).get("force_direct_llm")),
                task_kind=retrieval_plan.task_kind,
            ),
            "pending_remember": (ctx.extra or {}).get("pending_remember"),
            "force_direct_llm": bool((ctx.extra or {}).get("force_direct_llm")),
            "recall_strategy": retrieval_plan.recall_strategy,
            "recall_scope": retrieval_plan.recall_scope,
            "intent_source": retrieval_plan.intent_source,
            "rules_version": retrieval_plan.rules_version,
        },
    )
    evidences_summary = [
        {
            "id": ev.id,
            "score": round(ev.score, 4),
            "citation": ev.citation,
            "content_preview": (ev.content or "")[:200],
            "source": "rag",
        }
        for ev in (bundle.evidences or [])[:10]
    ] if bundle and bundle.evidences else []
    if web_hit and isinstance(web_payload, dict):
        for i, row in enumerate((web_payload.get("results") or [])[:5], 1):
            if not isinstance(row, dict):
                continue
            title = str(row.get("title") or "").strip()
            snippet = str(row.get("snippet") or "").strip()
            url = str(row.get("url") or "").strip()
            evidences_summary.append(
                {
                    "id": f"web_{i}",
                    "score": 0.0,
                    "citation": url or title,
                    "content_preview": (snippet or title)[:200],
                    "source": "web",
                }
            )
    # ── 记忆命中摘要（供前端展示） ──
    _skill_markers = ("【可用技能】", "【技能检索】")
    _l4_markers = ("【外部画像 L4】", "【用户画像】")
    _recall_prefetch = session_ctx.recall_prefetch or ""
    _recall_strategy = retrieval_plan.recall_strategy or "none"
    _preview_limit = (
        cfg.session_search_prefetch_max_chars
        if _recall_strategy in ("meta_recent", "browse")
        else 200
    )
    memory_summary = {
        "recall_hit": session_ctx.recall_prefetch_hit,
        "recall_preview": _recall_prefetch[:_preview_limit],
        "recall_strategy": _recall_strategy,
        "recall_scope": retrieval_plan.recall_scope or "session",
        "intent_source": retrieval_plan.intent_source,
        "rules_version": retrieval_plan.rules_version,
        "skill_hit": any(m in (session_context or "") for m in _skill_markers),
        "skill_preview": "",
        "l4_hit": any(m in (session_context or "") for m in _l4_markers),
        "l4_preview": "",
        "web_hit": web_hit,
        "web_prefetch": prefetch_web,
        "web_trigger_reason": web_trigger_reason,
        "rag_grade": rag_grade,
        "generation_mode": (ctx.extra or {}).get("generation_mode") or "pipeline",
        "task_kind": retrieval_plan.task_kind,
        "one_step": retrieval_plan.one_step,
        "complexity_reason": retrieval_plan.complexity_reason,
        "task_steps": [dict(step) for step in retrieval_plan.task_steps],
    }
    rag_empty = rag_miss if rag_attempted else (bundle.empty if bundle else True)
    span_attrs["evidence_count"] = ev_count
    span_attrs["rag_empty"] = rag_empty
    return (
        messages,
        ev_count,
        rag_empty,
        snap.hash,
        evidences_summary,
        memory_summary,
    )


async def persist_user_and_assistant(
    ctx: RunContext,
    *,
    user_message: str,
    assistant_text: str,
    persist: bool = True,
    turn_buffer: Any = None,
    chat_cfg: ChatAgentConfig | None = None,
) -> None:
    if not persist:
        return
    extra = getattr(ctx, "extra", None)
    if isinstance(extra, dict):
        turn_id = extra.get("_active_turn_id")
        if turn_id and extra.get("_turn_persisted_id") == turn_id:
            return
    memory = ctx.require_memory()
    trace = ctx.request.trace_id
    buf = turn_buffer if turn_buffer is not None else ctx.turn_buffer

    assistant_text = strip_model_reasoning(assistant_text)
    user_turn = TurnRecord(role="user", content=user_message, trace_id=trace)
    assistant_turn = TurnRecord(
        role="assistant", content=assistant_text, trace_id=trace
    )

    if buf is not None:
        await buf.append(ctx.request, user_turn)
        await buf.append(ctx.request, assistant_turn)
        via = "turn_buffer"
        cfg = chat_cfg
        if cfg is not None and cfg.interactive_flush_buffer:
            await buf.flush()
            via = "turn_buffer_flush"
        trace_layer_trigger(ctx, "L2", "persist_turn", True, via)
    else:
        await memory.persist_turn(ctx.request, user_turn)
        await memory.persist_turn(ctx.request, assistant_turn)
        via = "persist_turn"
        trace_layer_trigger(ctx, "L2", "persist_turn", True, via)

    rows = await memory.list_turns(ctx.request, limit=20)
    pending = 0
    if buf is not None and hasattr(buf, "pending_turns_for"):
        pending = len(buf.pending_turns_for(ctx.request))
    agent_debug(
        "MEM-L2-PERSIST",
        "chat_nodes.persist_user_and_assistant",
        "L2 写入完成",
        {
            "via": via,
            "user_chars": len(user_message),
            "assistant_chars": len(assistant_text),
            "session_id": ctx.request.session_id,
            "total_turns_after": len(rows),
            "pending_in_buffer": pending,
            "last_turns": [
                {
                    "role": r.get("role"),
                    "chars": len(r.get("content") or ""),
                }
                for r in rows[-4:]
            ],
        },
    )
    if isinstance(getattr(ctx, "extra", None), dict):
        turn_id = ctx.extra.get("_active_turn_id")
        if turn_id:
            ctx.extra["_turn_persisted_id"] = turn_id

    from memory.application.l1_nudge import maybe_nudge_memory_review
    from orchestration.chat.chat_config import load_chat_config

    cfg = chat_cfg or load_chat_config()
    interval_raw = getattr(memory, "l1_nudge_interval", 0)
    try:
        interval = int(interval_raw or 0)
    except (TypeError, ValueError):
        interval = 0
    if interval > 0:
        await maybe_nudge_memory_review(
            ctx,
            nudge_interval=interval,
            summarizer=getattr(memory, "_summarizer", None),
            chat_cfg=cfg,
        )
