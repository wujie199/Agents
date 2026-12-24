"""BM25 与混合检索单元测试（无本地模型）。"""

from pathlib import Path

import pytest

from contracts.domain.context import ACL, RequestContext
from contracts.domain.evidence import SourceType
from knowledge.rag.components.storage.bm25_local import LocalBm25Index, tokenize
from knowledge.rag.application.retrieval.hybrid_pipeline import (
    dedupe_by_chunk_id,
    filter_by_rerank_min_score,
)
from knowledge.rag.application.retrieval.helpers import search_results_to_evidences
from knowledge.rag.application.retrieval.router.fusion import WeightedFusion
from contracts.domain.evidence import Evidence


def test_tokenize_chinese_and_words():
    tokens = tokenize("扫地机器人 租赁 合同")
    assert "扫" in tokens
    assert "租" in tokens


def test_bm25_index_search(tmp_path: Path):
    idx = LocalBm25Index.for_collection(tmp_path, "agent")
    idx.index_chunks(
        [
            {"chunk_id": "c1", "content": "扫地机器人如何充电", "metadata": {}},
            {"chunk_id": "c2", "content": "租赁合同注意事项", "metadata": {}},
        ],
        tenant_id="default",
        doc_id="doc_a",
    )
    hits = idx.search("扫地机器人", top_k=5, tenant_id="default")
    assert hits
    assert hits[0]["id"] == "c1"
    assert hits[0]["score"] > 0


def test_weighted_fusion_prefers_both_lists():
    vector = [
        Evidence(id="a", content="v", source_type=SourceType.VECTOR, score=1.0),
        Evidence(id="b", content="vb", source_type=SourceType.VECTOR, score=0.2),
    ]
    bm25 = [
        Evidence(id="b", content="vb", source_type=SourceType.VECTOR, score=1.0),
        Evidence(id="c", content="bm", source_type=SourceType.VECTOR, score=0.5),
    ]
    fused = WeightedFusion().fuse([vector, bm25], weights=[0.5, 0.5])
    ids = [e.id for e in fused]
    assert "b" in ids
    assert len(ids) >= 2


def test_dedupe_by_chunk_id():
    evs = [
        Evidence(id="x", content="a", source_type=SourceType.VECTOR, score=0.5),
        Evidence(id="x", content="a", source_type=SourceType.VECTOR, score=0.9),
    ]
    out = dedupe_by_chunk_id(evs)
    assert len(out) == 1
    assert out[0].score == 0.9


def test_filter_by_rerank_min_score():
    evs = [
        Evidence(
            id="a",
            content="a",
            source_type=SourceType.VECTOR,
            score=0.9,
            metadata={"rerank_score": 0.9},
        ),
        Evidence(
            id="b",
            content="b",
            source_type=SourceType.VECTOR,
            score=0.5,
            metadata={"rerank_score": 0.5},
        ),
        Evidence(
            id="c",
            content="c",
            source_type=SourceType.VECTOR,
            score=0.8,
            metadata={"rerank_score": 0.8},
        ),
    ]
    out = filter_by_rerank_min_score(evs, 0.8, rerank_applied=True)
    assert [e.id for e in out] == ["a"]
    assert filter_by_rerank_min_score(evs, 0.8, rerank_applied=False) == evs
    assert filter_by_rerank_min_score(evs, None, rerank_applied=True) == evs


def test_mock_rerank_chinese_overlap():
    from knowledge.rag.components.rerank.mock import MockRerankModel

    ranked = MockRerankModel().rerank(
        "尘盒多久清理一次",
        [
            "保修期限为整机 1-2 年。",
            "尘盒多久清理一次？普通家庭 2-3 天清理一次。",
        ],
        top_n=2,
    )
    assert ranked[0]["index"] == 1
    assert ranked[0]["score"] > ranked[1]["score"]


def test_missing_local_rerank_weights_skip_mock(tmp_path):
    from dataclasses import replace

    from knowledge.rag.components.rerank.registry import build_rerank
    from knowledge.rag.config.pipeline import RagPipelineConfig
    from knowledge.rag.config.rerank import RerankConfig

    base = RagPipelineConfig()
    cfg = replace(
        base,
        retrieval=replace(
            base.retrieval,
            enable_rerank=True,
            use_mock_rerank_fallback=True,
        ),
        rerank=RerankConfig(
            backend="local_bge",
            model_path=str(tmp_path / "missing-rerank"),
            device="cpu",
        ),
    )
    assert build_rerank(cfg) is None

    partial = tmp_path / "partial-rerank"
    partial.mkdir()
    (partial / "config.json").write_text("{}", encoding="utf-8")
    cfg_partial = replace(
        cfg,
        rerank=RerankConfig(
            backend="local_bge",
            model_path=str(partial),
            device="cpu",
        ),
    )
    assert build_rerank(cfg_partial) is None

    raw = [{"id": "1", "content": "hello", "score": 0.8, "metadata": {"doc_id": "d1"}}]
    evs = search_results_to_evidences(raw, SourceType.VECTOR)
    assert len(evs) == 1
    assert evs[0].id == "1"
    assert evs[0].metadata["doc_id"] == "d1"
