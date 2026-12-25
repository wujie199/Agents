"""Prompt 组装：证据 grounding 与滚动摘要。"""

from __future__ import annotations

from contracts.domain.evidence import Evidence, EvidenceBundle, SourceType

from orchestration.chat.chat_config import ChatAgentConfig
from agents.context_builder import _format_turns_for_summary
from agents.prompts.prompt_builder import (
    EVIDENCE_EVAL_GROUNDING_RULES,
    EVIDENCE_GROUNDING_RULES,
    MULTI_SOURCE_GROUNDING_RULES,
    RAG_MISS_GROUNDING_RULES,
    format_evidence_bundle,
    format_rag_miss_notice,
    build_chat_messages,
)


def test_format_rag_miss_notice():
    text = format_rag_miss_notice(strict=True)
    assert RAG_MISS_GROUNDING_RULES in text
    assert "未找到" in text


def test_multi_source_rules_require_kb_miss_honesty():
    assert "未找到" in MULTI_SOURCE_GROUNDING_RULES
    assert "不要用模型记忆补全" in MULTI_SOURCE_GROUNDING_RULES


def test_format_evidence_strict_grounding():
    bundle = EvidenceBundle(
        evidences=[
            Evidence(
                id="1",
                content="米家1C 适合小户型",
                score=0.9,
                source_type=SourceType.VECTOR,
            )
        ],
        empty=False,
    )
    text = format_evidence_bundle(bundle, strict_grounding=True)
    assert EVIDENCE_GROUNDING_RULES in text
    assert "米家1C" in text


def test_rolling_summary_user_only():
    turns = [
        {"role": "user", "content": "品牌有哪些"},
        {"role": "assistant", "content": "小红书/LG 是常见品牌"},
    ]
    all_text = _format_turns_for_summary(turns, user_only=False)
    user_text = _format_turns_for_summary(turns, user_only=True)
    assert "小红书" in all_text
    assert "小红书" not in user_text
    assert "品牌有哪些" in user_text


def test_format_evidence_eval_strict_answer():
    bundle = EvidenceBundle(
        evidences=[
            Evidence(
                id="1",
                content="清理充电座周围障碍物，保证充电座前方3米、左右1米无遮挡",
                score=0.9,
                source_type=SourceType.VECTOR,
            )
        ],
        empty=False,
    )
    text = format_evidence_bundle(bundle, eval_strict_answer=True)
    assert EVIDENCE_EVAL_GROUNDING_RULES in text
    assert EVIDENCE_GROUNDING_RULES not in text
    assert "3米" in text


def test_build_chat_messages_tool_hints():
    msgs = build_chat_messages(
        memory_system="sys",
        user_message="之前说过什么",
        tool_hints="请调用 session_search",
    )
    assert "session_search" in msgs[0]["content"]


def test_rag_evidence_stays_out_of_system_prompt():
    msgs = build_chat_messages(
        memory_system="sys",
        user_message="尘盒多久清理一次",
        evidence_text="【知识库检索】\n建议每 2-3 天清理。",
        history=[{"role": "assistant", "content": "上一轮回答"}],
    )
    assert "2-3 天" not in msgs[0]["content"]
    assert msgs[-2]["content"].startswith("【本轮检索材料】")
    assert "2-3 天" in msgs[-2]["content"]
    assert msgs[-1]["content"] == "尘盒多久清理一次"
