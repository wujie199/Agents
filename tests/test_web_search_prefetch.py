"""企业级：内检优先，弱相关/miss 再外搜。"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from contracts.composition.run_context import RunContext
from contracts.domain.context import RequestContext
from contracts.domain.evidence import Evidence, EvidenceBundle, SourceType

from orchestration.chat.chat_config import ChatAgentConfig
from orchestration.chat.chat_nodes import build_turn_messages
from agents.roles.retrieval_router import (
    RetrievalPlan,
    should_prefetch_web_search,
)


def _ctx() -> RunContext:
    memory = MagicMock()
    memory.ensure_session = AsyncMock()
    memory.compose_prompt_snapshot = MagicMock(
        return_value=MagicMock(hash="h1", memory_text="【记忆】ok")
    )
    memory.list_turns = AsyncMock(return_value=[])
    memory.session_search = AsyncMock(return_value="")
    return RunContext(
        request=RequestContext(
            tenant_id="t",
            user_id="u",
            session_id="s",
            trace_id="tr",
            channel="test",
        ),
        memory=memory,
        extra={},
    )


def _patches(plan, rag_bundle, web_payload=None):
    web_mock = AsyncMock(return_value=web_payload or {"ok": True, "results": []})
    return (
        patch(
            "orchestration.chat.chat_nodes.build_retrieval_plan_async",
            new=AsyncMock(return_value=plan),
        ),
        patch(
            "orchestration.chat.chat_nodes.retrieve_rag_bundle",
            new=AsyncMock(return_value=rag_bundle),
        ),
        patch(
            "orchestration.chat.chat_nodes.prepare_session_context",
            new=AsyncMock(
                return_value=MagicMock(
                    trimmed_history=[],
                    extra_text="",
                    recall_prefetch="",
                    recall_prefetch_hit=False,
                )
            ),
        ),
        patch(
            "infra.tools.builtins.web_search.web_search",
            new=web_mock,
        ),
        patch(
            "orchestration.chat.chat_nodes.fetch_turn_history",
            new=AsyncMock(return_value=[]),
        ),
        patch(
            "orchestration.chat.chat_nodes.auto_remember_name_intro",
            new=AsyncMock(return_value=None),
        ),
        patch(
            "orchestration.chat.chat_nodes.apply_l4_prefetch_to_messages",
            new=AsyncMock(side_effect=lambda _c, messages, _u: messages),
        ),
        patch(
            "orchestration.chat.chat_nodes.apply_l0_to_turn_messages",
            side_effect=lambda _c, messages, **_k: messages,
        ),
        web_mock,
    )


def test_should_prefetch_web_search_respects_never():
    assert should_prefetch_web_search(
        "knowledge",
        ChatAgentConfig(
            enable_web_search=True,
            prefetch_web_search=True,
            web_search_policy="never",
        ),
    )
    assert should_prefetch_web_search(
        "knowledge",
        ChatAgentConfig(
            enable_web_search=True,
            prefetch_web_search=True,
            web_search_policy="on_weak",
        ),
    )


@pytest.mark.asyncio
async def test_on_weak_keeps_retrieved_evidence_for_model():
    ctx = _ctx()
    cfg = ChatAgentConfig(
        enable_rag=True,
        enable_web_search=True,
        prefetch_web_search=True,
        web_search_policy="on_weak",
        rag_strong_min_score=0.7,
        rag_relevance_require_all_terms=True,
        knowledge_direct_llm=True,
        enable_memory_tools=True,
        retrieval_orchestration=True,
        knowledge_session_search=False,
        session_search_prefetch=False,
        refuse_hallucination_on_rag_miss=True,
        evidence_strict_grounding=True,
    )
    plan = RetrievalPlan(
        intent="knowledge",
        run_session_search=False,
        run_rag=True,
        run_skill=False,
        run_l4=False,
    )
    rag_bundle = EvidenceBundle(
        evidences=[
            Evidence(
                id="r1",
                content="本次讨论了自动生成设计说明的设计方案，并整理了会议纪要。",
                source_type=SourceType.VECTOR,
                score=1.0,
            )
        ],
        empty=False,
    )
    *ctx_patches, web_mock = _patches(plan, rag_bundle)
    with ctx_patches[0], ctx_patches[1], ctx_patches[2], ctx_patches[3], ctx_patches[4], ctx_patches[5], ctx_patches[6], ctx_patches[7]:
        messages, ev_count, _rag_empty, _hash, evidences, memory_summary = (
            await build_turn_messages(
                ctx, "自动生成设计说明会议纪要都涉及到了哪些内容", cfg, enable_rag=True
            )
        )

    assert web_mock.await_count == 0
    joined = "\n".join(m.get("content", "") for m in messages)
    assert "自动生成设计说明的设计方案" in joined
    assert "只根据检索片段" in joined
    assert "当前知识库中未找到相关资料" not in joined
    assert memory_summary.get("rag_grade") == "strong"
    assert memory_summary.get("web_hit") is False
    assert ctx.extra.get("web_trigger_reason") == "rag_strong"
    assert not any(e.get("source") == "web" for e in evidences)
    assert ev_count == 1


@pytest.mark.asyncio
async def test_on_weak_triggers_web_when_rag_empty():
    ctx = _ctx()
    cfg = ChatAgentConfig(
        enable_rag=True,
        enable_web_search=True,
        prefetch_web_search=True,
        web_search_policy="on_weak",
        knowledge_direct_llm=True,
        enable_memory_tools=True,
        retrieval_orchestration=True,
        knowledge_session_search=False,
        session_search_prefetch=False,
        refuse_hallucination_on_rag_miss=True,
    )
    plan = RetrievalPlan(
        intent="knowledge",
        run_session_search=False,
        run_rag=True,
        run_skill=False,
        run_l4=False,
    )
    rag_bundle = EvidenceBundle(evidences=[], empty=True)
    web_payload = {
        "ok": True,
        "query": "秀山县有什么特产",
        "results": [
            {
                "title": "秀山特产",
                "url": "https://example.com/special",
                "snippet": "秀山黑猪是当地著名特产",
            }
        ],
    }
    *ctx_patches, web_mock = _patches(plan, rag_bundle, web_payload)
    with ctx_patches[0], ctx_patches[1], ctx_patches[2], ctx_patches[3], ctx_patches[4], ctx_patches[5], ctx_patches[6], ctx_patches[7]:
        messages, _ev_count, _rag_empty, _hash, evidences, memory_summary = (
            await build_turn_messages(
                ctx, "秀山县有什么特产", cfg, enable_rag=True
            )
        )

    assert web_mock.await_count == 1
    joined = "\n".join(m.get("content", "") for m in messages)
    assert "【联网检索】" in joined
    assert "秀山黑猪" in joined
    assert "当前知识库中未找到相关资料" in joined
    assert memory_summary.get("rag_grade") == "miss"
    assert memory_summary.get("web_hit") is True
    assert ctx.extra.get("web_trigger_reason") == "grade_miss"
    assert any(e.get("source") == "web" for e in evidences)


@pytest.mark.asyncio
async def test_on_weak_skips_web_when_rag_strong():
    ctx = _ctx()
    cfg = ChatAgentConfig(
        enable_rag=True,
        enable_web_search=True,
        prefetch_web_search=True,
        web_search_policy="on_weak",
        rag_strong_min_score=0.7,
        rag_relevance_require_all_terms=True,
        knowledge_direct_llm=True,
        enable_memory_tools=True,
        retrieval_orchestration=True,
        knowledge_session_search=False,
        session_search_prefetch=False,
        refuse_hallucination_on_rag_miss=False,
    )
    plan = RetrievalPlan(
        intent="knowledge",
        run_session_search=False,
        run_rag=True,
        run_skill=False,
        run_l4=False,
    )
    rag_bundle = EvidenceBundle(
        evidences=[
            Evidence(
                id="r1",
                content="秀山县特产以秀山黑猪最为著名。",
                source_type=SourceType.VECTOR,
                score=0.9,
            )
        ],
        empty=False,
    )
    *ctx_patches, web_mock = _patches(plan, rag_bundle)
    with ctx_patches[0], ctx_patches[1], ctx_patches[2], ctx_patches[3], ctx_patches[4], ctx_patches[5], ctx_patches[6], ctx_patches[7]:
        messages, _ev, _empty, _h, evidences, memory_summary = await build_turn_messages(
            ctx, "秀山县有什么特产", cfg, enable_rag=True
        )

    assert web_mock.await_count == 0
    joined = "\n".join(m.get("content", "") for m in messages)
    assert "【联网检索】" not in joined
    assert "秀山黑猪" in joined
    assert memory_summary.get("rag_grade") == "strong"
    assert memory_summary.get("web_hit") is False
    assert ctx.extra.get("web_trigger_reason") == "rag_strong"
    assert not any(e.get("source") == "web" for e in evidences)
