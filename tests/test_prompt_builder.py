"""prompt_builder 单元测试。"""

from __future__ import annotations

from contracts.domain.evidence import Evidence, EvidenceBundle, SourceType

from agents.prompts.prompt_builder import (
    filter_evidence_bundle,
    format_evidence_bundle,
    format_web_search_evidence,
)


def _bundle() -> EvidenceBundle:
    return EvidenceBundle(
        evidences=[
            Evidence(id="1", content="高相关", source_type=SourceType.VECTOR, score=0.9),
            Evidence(id="2", content="低相关", source_type=SourceType.VECTOR, score=0.1),
        ],
        empty=False,
    )


def test_format_web_search_evidence():
    text = format_web_search_evidence(
        {
            "ok": True,
            "results": [
                {
                    "title": "秀山特产",
                    "url": "https://example.com/a",
                    "snippet": "秀山黑猪很有名",
                }
            ],
        }
    )
    assert "【联网检索】" in text
    assert "秀山黑猪" in text
    assert "example.com" in text


def test_format_web_search_evidence_empty_on_failure():
    assert format_web_search_evidence({"ok": False, "error": "超时", "results": []}) == ""
    assert format_web_search_evidence({"ok": True, "results": []}) == ""


def test_filter_evidence_bundle_by_score():
    filtered = filter_evidence_bundle(_bundle(), min_score=0.5)
    assert len(filtered.evidences) == 1
    assert filtered.evidences[0].id == "1"


def test_filter_evidence_bundle_min_keep():
    filtered = filter_evidence_bundle(_bundle(), min_score=0.5, min_keep=2)
    assert len(filtered.evidences) == 2


def test_filter_evidence_bundle_all_below_threshold():
    filtered = filter_evidence_bundle(_bundle(), min_score=0.95)
    assert filtered.empty
    assert filtered.error_code == "rag_below_min_score"


def test_filter_evidence_bundle_uses_rerank_score():
    bundle = EvidenceBundle(
        evidences=[
            Evidence(
                id="1",
                content="高相关",
                source_type=SourceType.VECTOR,
                score=0.1,
                metadata={"rerank_score": 0.9},
            ),
            Evidence(
                id="2",
                content="低相关",
                source_type=SourceType.VECTOR,
                score=0.9,
                metadata={"rerank_score": 0.2},
            ),
        ],
        empty=False,
    )
    filtered = filter_evidence_bundle(bundle, min_score=0.5)
    assert len(filtered.evidences) == 1
    assert filtered.evidences[0].id == "1"


def test_filter_evidence_bundle_prefers_routing_score_order():
    bundle = EvidenceBundle(
        evidences=[
            Evidence(
                id="faq",
                content="189. FAQ",
                source_type=SourceType.VECTOR,
                score=0.77,
                metadata={"rerank_score": 0.89, "routing_score": 0.77},
            ),
            Evidence(
                id="maint",
                content="8. 断开电源",
                source_type=SourceType.VECTOR,
                score=0.88,
                metadata={"rerank_score": 0.70, "routing_score": 0.88},
            ),
        ],
        empty=False,
    )
    filtered = filter_evidence_bundle(bundle, min_score=0.0)
    assert [ev.id for ev in filtered.evidences] == ["maint", "faq"]


def test_format_evidence_bundle_respects_min_score():
    text = format_evidence_bundle(_bundle(), min_score=0.5)
    assert "高相关" in text
    assert "低相关" not in text
