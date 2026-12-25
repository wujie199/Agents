# -*- coding: utf-8 -*-
"""简单/复杂任务判断与短计划。"""

from __future__ import annotations

from orchestration.chat.chat_config import ChatAgentConfig
import pytest

from agents.roles.retrieval_router import (
    build_retrieval_plan,
    build_retrieval_plan_async,
    should_use_direct_llm_for_intent,
)
from agents.roles.task_planner import (
    classify_task,
    format_task_plan_hint,
    ground_query_with_history,
)


def _cfg() -> ChatAgentConfig:
    return ChatAgentConfig(retrieval_orchestration=True, recall_rag_fusion=True)


def test_simple_knowledge_is_one_step():
    plan = build_retrieval_plan("尘盒多久清理一次", _cfg(), enable_rag=True)
    assert plan.intent == "knowledge"
    assert plan.task_kind == "simple"
    assert plan.one_step
    assert plan.task_steps == ()


def test_mixed_recall_knowledge_is_complex():
    plan = build_retrieval_plan("上次说的那个品牌怎么样", _cfg(), enable_rag=True)
    assert plan.intent == "recall_and_knowledge"
    assert plan.task_kind == "complex"
    assert not plan.one_step
    assert [step["action"] for step in plan.task_steps][:2] == [
        "session_search",
        "rag_search",
    ]


def test_sequential_query_is_complex():
    decision = classify_task(
        "先查环岛规范再画一个环岛",
        "skill",
        _cfg(),
    )
    assert decision.task_kind == "complex"
    assert not decision.one_step
    assert decision.steps


def test_single_skill_stays_simple():
    plan = build_retrieval_plan("帮我画条直路", _cfg(), enable_rag=True)
    assert plan.intent == "skill"
    assert plan.task_kind == "simple"
    assert plan.one_step


def test_followup_uses_recent_history():
    history = [
        {"role": "user", "content": "尘盒多久清理一次"},
        {"role": "assistant", "content": "建议每月清理。"},
    ]
    grounded, used = ground_query_with_history("那个怎么样了", history)
    assert used
    assert "尘盒多久清理一次" in grounded
    decision = classify_task("那个怎么样了", "knowledge", _cfg(), history)
    assert decision.used_history
    assert decision.task_kind == "simple"
    plan = build_retrieval_plan("尘盒多久清理一次", _cfg(), enable_rag=True)
    assert plan.intent == "knowledge"


def test_complex_task_uses_react():
    cfg = _cfg()
    assert not should_use_direct_llm_for_intent(
        "recall_and_knowledge", cfg, task_kind="complex"
    )
    assert should_use_direct_llm_for_intent("knowledge", cfg, task_kind="simple")


@pytest.mark.asyncio
async def test_followup_plan_uses_history():
    history = [
        {"role": "user", "content": "自动生成设计说明会议纪要都涉及到了哪些内容"},
        {"role": "assistant", "content": "涉及策略选定和数据预览。"},
    ]
    plan = await build_retrieval_plan_async(
        "那个怎么样了",
        _cfg(),
        enable_rag=True,
        history=history,
    )
    assert plan.intent == "knowledge"
    assert plan.task_kind == "simple"
    assert "会议纪要" in plan.resolved_query


def test_plan_hint_lists_steps():
    plan = build_retrieval_plan("上次说的那个品牌怎么样", _cfg(), enable_rag=True)
    hint = format_task_plan_hint(plan.task_steps, reason=plan.complexity_reason)
    assert "【任务计划】" in hint
    assert "rag_search" in hint
