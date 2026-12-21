# -*- coding: utf-8 -*-
"""向量库预热去重与空库跳过。"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from contracts.domain.context import RequestContext
from contracts.composition.run_context import RunContext
from knowledge.rag.application.retrieval.vector_warmup import (
    ensure_rag_vector_warm,
    get_rag_vector_warmup_status,
    invalidate_rag_vector_warmup,
    reset_rag_vector_warmup_state,
    schedule_rag_vector_warm,
)


@pytest.fixture(autouse=True)
def _reset_warmup():
    reset_rag_vector_warmup_state()
    yield
    reset_rag_vector_warmup_state()


@pytest.mark.asyncio
async def test_warmup_skips_without_vector_port():
    req = RequestContext(
        tenant_id="t", user_id="u", session_id="s", trace_id="tr", channel="test"
    )
    ctx = RunContext(request=req, extra={})
    out = await ensure_rag_vector_warm(ctx)
    assert out.get("skipped") is True
    assert out.get("reason") == "no_vector_port"


@pytest.mark.asyncio
async def test_warmup_skips_empty_collection(monkeypatch):
    req = RequestContext(
        tenant_id="t", user_id="u", session_id="s", trace_id="tr", channel="test"
    )
    vector = MagicMock()
    vector.count = MagicMock(return_value=0)
    models = MagicMock()
    ctx = RunContext(
        request=req,
        models=models,
        extra={"vector_port": vector, "rag_chroma_dir": "/tmp/chroma_test"},
    )

    class _Cfg:
        collection_name = "agent"
        model_version = "v1"
        embedding = MagicMock(versioned_collection=False)

    monkeypatch.setattr(
        "knowledge.rag.config.load_rag_pipeline_config",
        lambda *_a, **_k: _Cfg(),
    )
    monkeypatch.setattr(
        "knowledge.rag.bootstrap.model_bridge.apply_models_to_rag_config",
        lambda *a, **k: None,
    )
    out = await ensure_rag_vector_warm(ctx)
    assert out.get("skipped") is True
    assert out.get("reason") == "empty_collection"
    vector.similarity_search.assert_not_called()

    # 空库不得锁死：补数据后应能真正预热
    vector.count = MagicMock(return_value=5)
    vector.similarity_search = MagicMock(return_value=[MagicMock()])
    emb = MagicMock()
    emb.aembed = AsyncMock(return_value=[[0.1, 0.2]])
    models.get_embedding_port = MagicMock(return_value=emb)
    out2 = await ensure_rag_vector_warm(ctx)
    assert out2.get("ok") is True
    vector.similarity_search.assert_called_once()


@pytest.mark.asyncio
async def test_warmup_runs_once(monkeypatch):
    req = RequestContext(
        tenant_id="t", user_id="u", session_id="s", trace_id="tr", channel="test"
    )
    vector = MagicMock()
    vector.count = MagicMock(return_value=10)
    vector.similarity_search = MagicMock(return_value=[MagicMock()])
    emb = MagicMock()
    emb.aembed = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    models = MagicMock()
    models.get_embedding_port = MagicMock(return_value=emb)
    ctx = RunContext(
        request=req,
        models=models,
        extra={"vector_port": vector, "rag_chroma_dir": "/tmp/chroma_test"},
    )

    class _Cfg:
        collection_name = "agent"
        model_version = "v1"
        embedding = MagicMock(versioned_collection=False)

    monkeypatch.setattr(
        "knowledge.rag.config.load_rag_pipeline_config",
        lambda *_a, **_k: _Cfg(),
    )
    monkeypatch.setattr(
        "knowledge.rag.bootstrap.model_bridge.apply_models_to_rag_config",
        lambda *a, **k: None,
    )
    out1 = await ensure_rag_vector_warm(ctx)
    out2 = await ensure_rag_vector_warm(ctx)
    assert out1.get("ok") is True
    assert out2.get("skipped") is True
    assert vector.similarity_search.call_count == 1


@pytest.mark.asyncio
async def test_schedule_warmup_background(monkeypatch):
    req = RequestContext(
        tenant_id="t", user_id="u", session_id="s", trace_id="tr", channel="test"
    )
    vector = MagicMock()
    vector.count = MagicMock(return_value=10)
    vector.similarity_search = MagicMock(return_value=[MagicMock()])
    emb = MagicMock()
    emb.aembed = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    models = MagicMock()
    models.get_embedding_port = MagicMock(return_value=emb)
    ctx = RunContext(
        request=req,
        models=models,
        extra={"vector_port": vector, "rag_chroma_dir": "/tmp/chroma_bg"},
    )

    class _Cfg:
        collection_name = "agent"
        model_version = "v1"
        embedding = MagicMock(versioned_collection=False)

    monkeypatch.setattr(
        "knowledge.rag.config.load_rag_pipeline_config",
        lambda *_a, **_k: _Cfg(),
    )
    monkeypatch.setattr(
        "knowledge.rag.bootstrap.model_bridge.apply_models_to_rag_config",
        lambda *a, **k: None,
    )

    sched = schedule_rag_vector_warm(ctx)
    assert sched.get("scheduled") is True
    assert "后台预热" in (sched.get("message") or "")
    st = get_rag_vector_warmup_status()
    assert st.get("phase") == "running"

    # 与后台 task 共用同一把锁：await 会等到预热结束
    out = await ensure_rag_vector_warm(ctx)
    assert out.get("ok") is True or out.get("skipped") is True
    # 等后台 runner 写完 phase
    for _ in range(50):
        if get_rag_vector_warmup_status().get("phase") != "running":
            break
        await asyncio.sleep(0.02)
    st2 = get_rag_vector_warmup_status()
    assert st2.get("phase") == "done"
    assert "已热" in (st2.get("message") or "")

    sched2 = schedule_rag_vector_warm(ctx)
    assert sched2.get("already_warm") is True
    assert vector.similarity_search.call_count == 1

    # force 可在「已热」后再次跑
    invalidate_rag_vector_warmup()
    sched3 = schedule_rag_vector_warm(ctx, force=True)
    assert sched3.get("scheduled") is True
    assert sched3.get("forced") is True
    out3 = await ensure_rag_vector_warm(ctx, force=True)
    assert out3.get("ok") is True
    assert vector.similarity_search.call_count >= 2
