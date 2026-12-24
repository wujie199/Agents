"""RAG 相关门控与 web_search_policy。"""

from __future__ import annotations

from contracts.domain.evidence import Evidence, EvidenceBundle, SourceType

from orchestration.chat.chat_config import ChatAgentConfig
from agents.roles.rag_relevance import (
    assess_rag_grade,
    extract_query_content_terms,
    should_run_web_for_grade,
)


def test_extract_query_content_terms_specialty():
    terms = extract_query_content_terms("秀山县有什么特产")
    assert "秀山县" in terms
    assert "特产" in terms
    assert "什么" not in terms


def test_assess_rag_grade_topic_mismatch_is_miss():
    cfg = ChatAgentConfig(rag_strong_min_score=0.7, rag_relevance_require_all_terms=True)
    bundle = EvidenceBundle(
        evidences=[
            Evidence(
                id="1",
                content="秀山工业园区是实施工业强县战略的载体，园区建设稳步推进。",
                source_type=SourceType.VECTOR,
                score=0.93,
            )
        ],
        empty=False,
    )
    result = assess_rag_grade("秀山县有什么特产", bundle, cfg)
    assert result.grade == "miss"
    assert "特产" in result.missing_terms
    assert "topic_mismatch" in result.reason
    assert result.matched_terms == ()


def test_assess_rag_grade_strong_when_topic_and_score_ok():
    cfg = ChatAgentConfig(rag_strong_min_score=0.7, rag_relevance_require_all_terms=True)
    bundle = EvidenceBundle(
        evidences=[
            Evidence(
                id="1",
                content="秀山县特产以秀山黑猪最为著名，另有油茶、合渣等。",
                source_type=SourceType.VECTOR,
                score=0.88,
            )
        ],
        empty=False,
    )
    result = assess_rag_grade("秀山县有什么特产", bundle, cfg)
    assert result.grade == "strong"
    assert not result.missing_terms


def test_assess_rag_grade_miss_empty():
    cfg = ChatAgentConfig()
    result = assess_rag_grade("扫地机器人品牌", None, cfg)
    assert result.grade == "miss"


def test_should_run_web_for_grade_policies():
    base = dict(enable_web_search=True, prefetch_web_search=True)
    assert should_run_web_for_grade(
        "weak", ChatAgentConfig(**base, web_search_policy="on_weak")
    ) == (True, "grade_weak")
    assert should_run_web_for_grade(
        "strong", ChatAgentConfig(**base, web_search_policy="on_weak")
    ) == (False, "rag_strong")
    assert should_run_web_for_grade(
        "weak", ChatAgentConfig(**base, web_search_policy="on_miss")
    ) == (False, "skip_grade_weak")
    assert should_run_web_for_grade(
        "miss", ChatAgentConfig(**base, web_search_policy="on_miss")
    ) == (True, "grade_miss")
    assert should_run_web_for_grade(
        "strong", ChatAgentConfig(**base, web_search_policy="always")
    ) == (True, "policy_always")
    assert should_run_web_for_grade(
        "miss", ChatAgentConfig(**base, web_search_policy="never")
    ) == (True, "grade_miss")
