# -*- coding: utf-8 -*-
"""安全隔离回归测试：RAG 缓存与 LangGraph checkpoint 按 tenant/user 隔离。"""

from __future__ import annotations

import asyncio
import fnmatch
from dataclasses import replace

from contracts.composition.run_context import RunContext
from contracts.domain.context import ACL, RequestContext, scoped_thread_id
from contracts.ports.storage.vector import SearchResult

from knowledge.rag.components.embedding.mock import MockEmbeddingModel
from knowledge.rag.config import RagPipelineConfig
from knowledge.rag.facades.rag import RAGPortAdapter
from knowledge.rag.application.retrieval.helpers import vector_similarity_search
from knowledge.rag.pipelines.retrieval_pipeline import get_cache_key
from memory.application.memory_graph_state import (
    build_prepare_state_patch,
    pending_memory_delta_from_ctx,
    rehydrate_working_memory_to_ctx,
)
from orchestration.chat.chat_config import ChatAgentConfig
from orchestration.runtime.adapters.langgraph.engine import LangGraphRuntime


class _InMemoryCache:
    def __init__(self) -> None:
        self.store: dict[str, object] = {}

    def get(self, key: str):
        return self.store.get(key)

    def set(self, key: str, value, ttl_seconds=None) -> None:
        self.store[key] = value

    def delete(self, key: str) -> None:
        self.store.pop(key, None)

    def expire(self, key: str, ttl_seconds: int) -> None:
        return None

    def invalidate_pattern(self, pattern: str) -> int:
        keys = [k for k in self.store if fnmatch.fnmatch(k, pattern)]
        for k in keys:
            del self.store[k]
        return len(keys)

    def build_key(self, tenant_id: str, category: str, identifier: str) -> str:
        return f"{tenant_id}:{category}:{identifier}"


class _OwnerScopedVector:
    def __init__(self, records: list[SearchResult]) -> None:
        self._records = records

    def similarity_search(self, collection, query_vector, top_k=10, filter=None):
        return list(self._records)[:top_k]

    def delete_by_doc_id(self, collection, doc_id) -> int:
        return 0


def _ctx(tenant: str, user: str, session: str, acl: ACL | None = None) -> RunContext:
    return RunContext(
        request=RequestContext(
            tenant_id=tenant,
            user_id=user,
            session_id=session,
            trace_id="tr",
            channel="test",
            acl=acl or ACL(allow_all_docs=True, cross_user_docs=False),
        )
    )


def test_cache_key_scopes_user_acl_and_plan():
    acl_a = ACL(allow_all_docs=True, cross_user_docs=False)
    acl_b = ACL(allow_all_docs=True, cross_user_docs=False, doc_ids=frozenset({"docA"}))
    plan = {"path": "vector", "top_k": 10}

    base = get_cache_key("q", "t1", user_id="ua", acl=acl_a, plan=plan)
    assert base.startswith("t1:rag:qc:")
    assert fnmatch.fnmatch(base, "t1:rag:qc:*")
    assert base == get_cache_key("q", "t1", user_id="ua", acl=acl_a, plan=plan)
    assert base != get_cache_key("q", "t1", user_id="ub", acl=acl_a, plan=plan)
    assert base != get_cache_key("q", "t1", user_id="ua", acl=acl_b, plan=plan)
    assert base != get_cache_key(
        "q", "t1", user_id="ua", acl=acl_a, plan={"path": "vector", "top_k": 3}
    )
    assert base != get_cache_key("q", "t2", user_id="ua", acl=acl_a, plan=plan)


def test_rag_cache_does_not_leak_across_users():
    config = RagPipelineConfig(collection_name="agent", enable_cache=True)
    config = replace(
        config,
        retrieval=replace(
            config.retrieval,
            enable_router=False,
            enable_hybrid=False,
            enable_bm25_search=False,
        ),
    )
    cache = _InMemoryCache()
    vector = _OwnerScopedVector(
        [
            SearchResult(
                id="chunk-a",
                score=0.9,
                content="A 私有内容",
                metadata={"doc_id": "docA", "owner_user_id": "ua"},
            ),
            SearchResult(
                id="chunk-b",
                score=0.8,
                content="B 私有内容",
                metadata={"doc_id": "docB", "owner_user_id": "ub"},
            ),
        ]
    )
    adapter = RAGPortAdapter(
        vector_port=vector,
        embedding_model=MockEmbeddingModel(8),
        config=config,
        cache_port=cache,
        rerank_top_n=5,
    )

    ctx_a = _ctx("t1", "ua", "s1").request
    ctx_b = _ctx("t1", "ub", "s2").request

    bundle_a = asyncio.run(adapter.route_and_retrieve("同一个问题", ctx_a))
    assert [e.id for e in bundle_a.evidences] == ["chunk-a"]

    bundle_b = asyncio.run(adapter.route_and_retrieve("同一个问题", ctx_b))
    assert [e.id for e in bundle_b.evidences] == ["chunk-b"]
    # B 不应命中 A 的缓存
    assert adapter.get_cache_stats()["miss"] == 2
    assert len(cache.store) == 2


def test_vector_similarity_search_filters_owner():
    vector = _OwnerScopedVector(
        [
            SearchResult(
                id="chunk-a",
                score=0.9,
                content="A 私有内容",
                metadata={"doc_id": "docA", "owner_user_id": "ua"},
            ),
            SearchResult(
                id="chunk-b",
                score=0.8,
                content="B 私有内容",
                metadata={"doc_id": "docB", "owner_user_id": "ub"},
            ),
        ]
    )
    acl = ACL(allow_all_docs=True, cross_user_docs=False)
    hits = asyncio.run(
        vector_similarity_search(
            vector, "agent", [0.1], 10, "t1", acl, user_id="ua"
        )
    )
    assert [h.id for h in hits] == ["chunk-a"]


def test_checkpoint_thread_id_scoped_by_tenant_and_user():
    c1 = _ctx("t1", "u1", "s1")
    c2 = _ctx("t1", "u2", "s1")
    c3 = _ctx("t2", "u1", "s1")
    ids = {
        c1.request.checkpoint_thread_id,
        c2.request.checkpoint_thread_id,
        c3.request.checkpoint_thread_id,
    }
    assert len(ids) == 3
    runtime = LangGraphRuntime()
    assert (
        runtime.build_config(c1)["configurable"]["thread_id"]
        == c1.request.checkpoint_thread_id
    )
    # 分隔符转义：含冒号的 ID 不发生拼接碰撞
    assert scoped_thread_id("a:b", "c", "d") != scoped_thread_id("a", "b:c", "d")


def test_prepare_patch_carries_checkpoint_owner():
    ctx = _ctx("t1", "u1", "s1")
    ctx.extra = {}
    patch = build_prepare_state_patch(
        user_input="hi",
        lc_messages=[],
        ev_count=0,
        rag_empty=True,
        mem_hash="h",
        evidences_summary=[],
        memory_summary={},
        ctx=ctx,
        chat_cfg=ChatAgentConfig(enable_memory_tools=False),
    )
    assert patch["tenant_id"] == "t1"
    assert patch["user_id"] == "u1"


def test_rehydrate_rejects_foreign_checkpoint_owner():
    ctx = _ctx("t1", "u1", "s1")
    ctx.extra = {}
    foreign = {
        "tenant_id": "t1",
        "user_id": "u2",
        "retrieval_intent": "knowledge",
        "pending_memory_delta": [
            {"key": "隐私", "value": "他人记忆", "source": "user", "require_hitl": True}
        ],
        "pending_remember": "隐私=他人记忆",
        "memory_path": "path_b",
        "l0_applied": False,
    }
    rehydrate_working_memory_to_ctx(ctx, foreign)
    assert "retrieval_intent" not in ctx.extra
    assert pending_memory_delta_from_ctx(ctx) == []

    own = {**foreign, "user_id": "u1", "retrieval_intent": "maintenance"}
    rehydrate_working_memory_to_ctx(ctx, own)
    assert ctx.extra["retrieval_intent"] == "maintenance"
    assert len(pending_memory_delta_from_ctx(ctx)) == 1
