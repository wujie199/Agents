# -*- coding: utf-8 -*-
"""检索编排：意图分类 + 通道互斥（L0 路由）。"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any, Optional, Sequence

from orchestration.chat.chat_config import ChatAgentConfig, force_agent_components
from agents.context_builder import (
    is_chitchat_query,
    is_jailbreak_query,
    is_knowledge_like,
    is_l4_query,
    is_meta_recall_query,
    is_mixed_recall_knowledge,
    is_name_intro_query,
    is_recall_query,
    is_recall_stored_fact_query,
    is_skill_query,
    is_vague_query,
    resolve_recall_scope,
    should_run_rag,
)

Intent = str  # recall | knowledge | skill | profile | chitchat | clarify | recall_and_knowledge | legacy
RecallStrategy = str  # none | meta_recent | semantic | browse
ROUTING_RULES_VERSION = "2026.12.25-compact"


@dataclass(frozen=True)
class RetrievalPlan:
    """单轮检索通道计划。"""

    intent: Intent
    run_session_search: bool
    run_rag: bool
    run_skill: bool
    run_l4: bool
    recall_strategy: RecallStrategy = "none"
    recall_scope: str = "session"
    intent_source: str = "regex"
    rules_version: str = ROUTING_RULES_VERSION
    skip_rag_reason: Optional[str] = None
    skip_recall_reason: Optional[str] = None
    task_kind: str = "simple"
    one_step: bool = True
    complexity_reason: str = ""
    resolved_query: str = ""
    task_steps: tuple[dict[str, Any], ...] = ()

    def to_debug_dict(self) -> dict[str, Any]:
        channels = []
        if self.run_session_search:
            channels.append("SESSION_SEARCH")
        if self.run_rag:
            channels.append("RAG")
        if self.run_skill:
            channels.append("SKILL")
        if self.run_l4:
            channels.append("L4")
        skipped: dict[str, str] = {}
        if self.skip_rag_reason:
            skipped["RAG"] = self.skip_rag_reason
        if self.skip_recall_reason:
            skipped["SESSION_SEARCH"] = self.skip_recall_reason
        return {
            "intent": self.intent,
            "channels": channels,
            "skipped": skipped,
            "recall_strategy": self.recall_strategy,
            "recall_scope": self.recall_scope,
            "intent_source": self.intent_source,
            "rules_version": self.rules_version,
            "task_kind": self.task_kind,
            "one_step": self.one_step,
            "complexity_reason": self.complexity_reason,
        }

    def to_audit_dict(self) -> dict[str, Any]:
        """Turn 审计 / metrics 用精简路由包。"""
        return {
            "intent": self.intent,
            "recall_strategy": self.recall_strategy,
            "recall_scope": self.recall_scope,
            "intent_source": self.intent_source,
            "rules_version": self.rules_version,
            "run_session_search": self.run_session_search,
            "run_rag": self.run_rag,
            "run_skill": self.run_skill,
            "run_l4": self.run_l4,
            "skip_rag_reason": self.skip_rag_reason,
            "skip_recall_reason": self.skip_recall_reason,
            "task_kind": self.task_kind,
            "one_step": self.one_step,
            "complexity_reason": self.complexity_reason,
            "resolved_query": self.resolved_query,
            "task_steps": [dict(step) for step in self.task_steps],
        }


def resolve_recall_strategy(
    query: str,
    cfg: ChatAgentConfig,
    *,
    intent: Intent,
) -> RecallStrategy:
    """L2 预检索策略：meta 枚举 / 跨会话 browse / 语义 discovery。"""
    if intent in ("skill", "profile", "chitchat", "clarify"):
        return "none"
    if intent == "recall" or (intent == "legacy" and is_recall_query(query)):
        if cfg.meta_recall_recent_list and is_meta_recall_query(query):
            if resolve_recall_scope(query, cfg) == "user":
                return "browse"
            return "meta_recent"
        return "semantic"
    if intent in ("knowledge", "recall_and_knowledge", "legacy"):
        return "semantic"
    return "none"


def _attach_recall_routing(
    plan: RetrievalPlan,
    query: str,
    cfg: ChatAgentConfig,
) -> RetrievalPlan:
    if not plan.run_session_search:
        return plan
    scope = resolve_recall_scope(query, cfg)
    strategy = resolve_recall_strategy(query, cfg, intent=plan.intent)
    return replace(
        plan,
        recall_strategy=strategy,
        recall_scope=scope,
    )


def classify_intent_hard_rules(query: str, cfg: ChatAgentConfig) -> Optional[Intent]:
    """硬规则 fast path：skill / profile / 寒暄，LLM 不可覆盖。"""
    q = (query or "").strip()
    if not q:
        return "chitchat"
    if is_skill_query(q):
        return "skill"
    if is_jailbreak_query(q):
        return "chitchat"
    if is_recall_stored_fact_query(q):
        return "recall"
    if is_l4_query(q) or is_name_intro_query(q):
        return "profile"
    if is_chitchat_query(q):
        return "chitchat"
    if is_meta_recall_query(q):
        return "recall"
    if is_vague_query(q):
        return "clarify"
    if not should_run_rag(q, cfg):
        return "chitchat"
    return None


def is_ambiguous_for_llm_router(query: str, cfg: ChatAgentConfig) -> bool:
    """仅歧义 query 才调用 LLM router（硬规则与清晰 regex 跳过）。"""
    q = (query or "").strip()
    if not q or classify_intent_hard_rules(q, cfg) is not None:
        return False
    if is_meta_recall_query(q):
        return False
    if is_recall_query(q) and is_knowledge_like(q) and not is_meta_recall_query(q):
        return True
    if is_recall_query(q) and not is_meta_recall_query(q):
        if re.search(r"(上次|之前|刚才).+(说|问|提|讨论|聊).+", q):
            return False
        return True
    if len(q) >= 14 and not is_recall_query(q):
        return False
    return len(q) < 10


def validate_llm_intent(query: str, cfg: ChatAgentConfig, llm_intent: Intent) -> bool:
    """LLM 意图 guardrail：不得违背硬规则信号。"""
    q = (query or "").strip()
    allowed = {
        "recall",
        "knowledge",
        "skill",
        "profile",
        "chitchat",
        "clarify",
        "recall_and_knowledge",
    }
    if llm_intent not in allowed:
        return False
    if llm_intent == "skill" and not is_skill_query(q):
        return False
    if llm_intent == "profile" and not (is_l4_query(q) or is_name_intro_query(q)):
        return False
    if llm_intent == "chitchat" and should_run_rag(q, cfg):
        return False
    if is_vague_query(q) and llm_intent not in ("clarify", "chitchat"):
        return False
    if llm_intent == "clarify" and not is_vague_query(q):
        return False
    hard = classify_intent_hard_rules(q, cfg)
    if hard is not None and llm_intent != hard:
        return False
    return True


def resolve_intent(query: str, cfg: ChatAgentConfig) -> tuple[Intent, str]:
    """同步意图解析：硬规则 → 正则。"""
    hard = classify_intent_hard_rules(query, cfg)
    if hard is not None:
        return hard, "hard_rule"
    return classify_intent(query, cfg), "regex"


def accept_laya_intent(
    query: str,
    cfg: ChatAgentConfig,
    regex_intent: Intent,
    laya_intent: Intent,
    confidence: float,
) -> bool:
    """Laya 可确认正则，但只能在歧义句上改判；混合意图不得被收成纯回忆。"""
    q = (query or "").strip()
    if not laya_intent or confidence < cfg.retrieval_laya_confidence_min:
        return False
    allowed = validate_llm_intent(q, cfg, laya_intent)
    if not allowed:
        from agents.roles.laya_router import looks_like_tool_query

        skill_paraphrase = (
            laya_intent == "skill"
            and confidence >= max(cfg.retrieval_laya_confidence_min, 0.85)
            and looks_like_tool_query(q)
        )
        if not skill_paraphrase:
            return False
        hard = classify_intent_hard_rules(q, cfg)
        if hard is not None and laya_intent != hard:
            return False
    if laya_intent == regex_intent:
        return True
    if not is_ambiguous_for_llm_router(q, cfg):
        return False
    if regex_intent == "recall_and_knowledge" and laya_intent == "recall":
        return False
    if (
        regex_intent == "knowledge"
        and laya_intent in {"recall", "recall_and_knowledge"}
        and not is_recall_query(q)
    ):
        return False
    return True


async def resolve_intent_async(
    query: str,
    cfg: ChatAgentConfig,
    *,
    models: Any = None,
    history: Optional[Sequence[dict]] = None,
) -> tuple[Intent, str]:
    """异步意图解析：确定性匹配 → 语义召回 → Laya →（仍不确定时）大模型。"""
    from agents.roles.task_planner import ground_query_with_history

    grounded, used_history = ground_query_with_history(query, history)
    classify_query = grounded if used_history else query
    intent, source = resolve_intent(query, cfg)
    if source == "hard_rule" and not used_history:
        return intent, source
    if used_history:
        intent, source = resolve_intent(classify_query, cfg)
        source = f"{source}|history"
        if source.startswith("hard_rule"):
            return intent, source
    query = classify_query

    candidates = []
    if getattr(cfg, "retrieval_intent_recall", False):
        from agents.roles.intent_recall import (
            candidate_intents,
            recall_similar_intents,
        )

        hits = await recall_similar_intents(query, cfg, models)
        candidates = list(hits)
        # 正则基线也放入候选，避免召回漏掉确定性结果
        allowed = candidate_intents(hits, intent)
        if intent and all(getattr(item, "intent", "") != intent for item in candidates):
            candidates.append({"intent": intent, "text": "", "score": None})
        if allowed and hits:
            source = f"{source}|recall:{','.join(allowed)}"

    if cfg.retrieval_laya_router:
        import asyncio

        from agents.roles.laya_router import classify_intent_laya

        laya_intent, confidence, _raw = await asyncio.to_thread(
            classify_intent_laya, query, cfg, candidates
        )
        if accept_laya_intent(query, cfg, intent, laya_intent, confidence):
            return laya_intent, f"laya:{confidence:.2f}"
        if laya_intent:
            intent, source = intent, f"regex:laya_rejected:{confidence:.2f}"
        if not cfg.retrieval_llm_router or models is None:
            return intent, source
    if not cfg.retrieval_llm_router or models is None:
        return intent, source
    if not is_ambiguous_for_llm_router(query, cfg):
        return intent, source
    from agents.prompts.retrieval_llm import classify_intent_llm

    llm_intent, confidence = await classify_intent_llm(
        query, cfg, models, candidates=candidates
    )
    if confidence < cfg.retrieval_router_confidence_min:
        return intent, f"regex:llm_rejected:{confidence:.2f}"
    if not validate_llm_intent(query, cfg, llm_intent):
        return intent, f"regex:llm_rejected:{confidence:.2f}"
    if intent == "recall_and_knowledge" and llm_intent == "recall":
        return intent, f"regex:llm_rejected:{confidence:.2f}"
    if (
        intent == "knowledge"
        and llm_intent in {"recall", "recall_and_knowledge"}
        and not is_recall_query(query)
    ):
        return intent, f"regex:llm_rejected:{confidence:.2f}"
    return llm_intent, f"llm:{confidence:.2f}"


def _plan_with_routing_meta(
    plan: RetrievalPlan,
    *,
    intent_source: str,
) -> RetrievalPlan:
    return replace(
        plan,
        intent_source=intent_source,
        rules_version=ROUTING_RULES_VERSION,
    )


def should_prefetch_web_search(intent: Intent, cfg: ChatAgentConfig) -> bool:
    """knowledge / 混合意图是否允许在 prepare 按策略注入外搜（非 always 时仍先内检）。"""
    del cfg
    return intent in ("knowledge", "recall_and_knowledge")


def should_use_direct_llm_for_intent(
    intent: Intent,
    cfg: ChatAgentConfig,
    *,
    rag_evidence_hit: bool = False,
    force_direct: bool = False,
    task_kind: str = "simple",
) -> bool:
    """主路径 A 直连 vs 行动层 ReAct。

    - knowledge / recall / recall_and_knowledge / chitchat → 证据管道后直连
    - skill / profile → 行动层短 ReAct（写记忆、跑技能）；无记忆工具时仍直连
    - ``force_direct``：姓名自述等已确定性处理后跳过 ReAct

    ``rag_evidence_hit`` / ``knowledge_direct_llm`` 保留兼容，主路径不再用它们
    把 knowledge 拧回 ReAct（避免预取+ReAct 双轨）。
    """
    del rag_evidence_hit  # 主路径不因 miss 改走 ReAct
    if force_direct:
        return True
    if str(task_kind or "simple") == "complex":
        return False
    # 行动层：skill / profile 在启用记忆或道路工具时走 ReAct
    del cfg
    if intent == "skill":
        return False
    if intent == "profile":
        return False
    # 主路径 A：问答/回忆/寒暄一律直连
    if intent in (
        "knowledge",
        "recall",
        "recall_and_knowledge",
        "chitchat",
        "clarify",
        "legacy",
    ):
        return True
    # 未知意图：有工具则保守走 ReAct，否则直连
    return False


def _plan_from_intent(
    intent: Intent,
    query: str,
    cfg: ChatAgentConfig,
    *,
    enable_rag: bool,
) -> RetrievalPlan:
    run_session_search = False
    run_rag = False
    run_skill = False
    run_l4 = False
    skip_rag: Optional[str] = None
    skip_recall: Optional[str] = None

    del enable_rag
    if intent == "recall":
        run_session_search = True
    elif intent == "recall_and_knowledge" and cfg.recall_rag_fusion:
        # 混合意图：回忆 + RAG 并行
        run_session_search = True
        run_rag = should_run_rag(query, cfg)
    elif intent == "knowledge":
        run_rag = should_run_rag(query, cfg)
        if cfg.knowledge_session_search:
            run_session_search = True
        else:
            skip_recall = "knowledge_intent"
        if cfg.l4_prefetch_on_knowledge and is_l4_query(query):
            run_l4 = True
    elif intent == "skill":
        run_skill = True
        skip_rag = "skill_intent"
        skip_recall = "skill_intent"
    elif intent == "profile":
        run_l4 = True
        skip_rag = "profile_intent"
        skip_recall = "profile_intent"
    elif intent == "clarify":
        skip_rag = "vague_query"
        skip_recall = "vague_query"

    if cfg.recall_wins_over_rag and intent == "recall" and run_rag:
        run_rag = False
        skip_rag = "recall_intent"
    elif cfg.recall_wins_over_rag and intent == "recall":
        skip_rag = "recall_intent"

    if (
        cfg.knowledge_skips_recall
        and not cfg.knowledge_session_search
        and intent == "knowledge"
        and run_session_search
    ):
        run_session_search = False
        skip_recall = "knowledge_intent"
    elif (
        cfg.knowledge_skips_recall
        and not cfg.knowledge_session_search
        and intent == "knowledge"
    ):
        skip_recall = "knowledge_intent"

    return RetrievalPlan(
        intent=intent,
        run_session_search=run_session_search,
        run_rag=run_rag,
        run_skill=run_skill,
        run_l4=run_l4,
        skip_rag_reason=skip_rag,
        skip_recall_reason=skip_recall,
    )


def _attach_task_decision(
    plan: RetrievalPlan,
    query: str,
    cfg: ChatAgentConfig,
    history: Optional[Sequence[dict]] = None,
) -> RetrievalPlan:
    from agents.roles.task_planner import classify_task

    decision = classify_task(query, plan.intent, cfg, history)
    return replace(
        plan,
        task_kind=decision.task_kind,
        one_step=decision.one_step,
        complexity_reason=decision.reason,
        resolved_query=decision.resolved_query,
        task_steps=decision.steps,
    )


def _finalize_plan(
    query: str,
    cfg: ChatAgentConfig,
    plan: RetrievalPlan,
    history: Optional[Sequence[dict]] = None,
) -> RetrievalPlan:
    routed = _attach_recall_routing(plan, query, cfg)
    return _attach_task_decision(routed, query, cfg, history)


def classify_intent(query: str, cfg: ChatAgentConfig) -> Intent:
    q = (query or "").strip()
    hard = classify_intent_hard_rules(q, cfg)
    if hard is not None:
        return hard
    if is_meta_recall_query(q):
        return "recall"
    # 混合意图：回忆 + 求结论/对比（如"上次问的那个方案怎么样了"）
    if (
        cfg.recall_rag_fusion
        and is_mixed_recall_knowledge(q)
        and not is_meta_recall_query(q)
    ):
        return "recall_and_knowledge"
    if is_recall_query(q):
        return "recall"
    if not should_run_rag(q, cfg):
        return "chitchat"
    return "knowledge"


def _legacy_plan(
    query: str,
    cfg: ChatAgentConfig,
    *,
    enable_rag: bool,
) -> RetrievalPlan:
    """关闭 orchestration 时保持原有独立门控行为。"""
    return RetrievalPlan(
        intent="legacy",
        run_session_search=bool(
            cfg.session_search_prefetch and is_recall_query(query)
        ),
        run_rag=bool(enable_rag and cfg.enable_rag and should_run_rag(query, cfg)),
        run_skill=bool(
            cfg.skill_prefetch
            and cfg.enable_skill_tools
            and is_skill_query(query)
        ),
        run_l4=bool(
            cfg.l4_profile_prefetch
            and cfg.enable_l4_tools
            and is_l4_query(query)
        ),
    )


def build_retrieval_plan(
    query: str,
    cfg: ChatAgentConfig,
    *,
    enable_rag: bool = True,
) -> RetrievalPlan:
    del enable_rag
    cfg = force_agent_components(cfg)
    intent, source = resolve_intent(query, cfg)
    base = _plan_from_intent(intent, query, cfg, enable_rag=True)
    return _finalize_plan(
        query, cfg, _plan_with_routing_meta(base, intent_source=source)
    )


def _log_retrieval_plan(
    ctx: Any,
    query: str,
    plan: RetrievalPlan,
    *,
    intent_source: str = "regex",
) -> None:
    try:
        from memory.application.memory_runtime_debug import trace_layer_trigger

        trace_layer_trigger(
            ctx,
            "ROUTER",
            "build_plan",
            True,
            intent_source,
            data={
                "intent": plan.intent,
                "query_preview": (query or "")[:80],
                **plan.to_debug_dict(),
            },
        )
    except Exception:
        pass


async def build_retrieval_plan_async(
    query: str,
    cfg: ChatAgentConfig,
    *,
    enable_rag: bool = True,
    models: Any = None,
    ctx: Any = None,
    history: Optional[Sequence[dict]] = None,
) -> RetrievalPlan:
    from infra.infrastructure.observability.langfuse_trace import (
        langfuse_stage,
        set_stage_io,
    )

    async with langfuse_stage(
        "ROUTER.classify_intent",
        input={"query": (query or "")[:200]},
        metadata={"orchestration": cfg.retrieval_orchestration},
    ) as router_attrs:
        cfg = force_agent_components(cfg)
        intent, source = await resolve_intent_async(
            query, cfg, models=models, history=history
        )
        plan_query = query
        if history:
            from agents.roles.task_planner import ground_query_with_history

            grounded, used_history = ground_query_with_history(query, history)
            if used_history:
                plan_query = grounded
        base = _plan_from_intent(intent, plan_query, cfg, enable_rag=True)
        plan = _finalize_plan(
            query,
            cfg,
            _plan_with_routing_meta(base, intent_source=source),
            history=history,
        )
        _log_retrieval_plan(ctx, query, plan, intent_source=plan.intent_source)
        if ctx is not None and isinstance(getattr(ctx, "extra", None), dict):
            ctx.extra["retrieval_plan_audit"] = plan.to_audit_dict()
        set_stage_io(router_attrs, output=_router_eval_output(query, plan))
        return plan


def _router_eval_output(query: str, plan: RetrievalPlan) -> dict[str, Any]:
    """Langfuse 评测用：output 内嵌 query，避免 evaluator 取不到 input。"""
    out = plan.to_debug_dict()
    out["query"] = (query or "").strip()[:200]
    return out
