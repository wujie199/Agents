import asyncio

import pytest

from contracts.domain.context import RequestContext, acl_allow_all_docs
from contracts.domain.evidence import SourceType
from infra.storage.adapters.chroma.vector_adapter import ChromaVectorAdapter
from knowledge.rag.facades.rag import RAGPortAdapter
from knowledge.rag.config import RagPipelineConfig
from dataclasses import replace
from knowledge.rag.components.embedding.mock import MockEmbeddingModel
from knowledge.rag.application.retrieval.router.router import RetrievalRouter


class TestRouterDelegation:
    def test_plan_override_vector(self, tmp_path):
        config = RagPipelineConfig(
            collection_name="router_test",
            enable_cache=False,
            retrieval=replace(RagPipelineConfig().retrieval, enable_router=True, auto_route=False),
        )

        vector = ChromaVectorAdapter(persist_directory=str(tmp_path / "chroma"))
        embed = MockEmbeddingModel(48)
        router = RetrievalRouter(
            vector_port=vector,
            embedding_model=embed,
            collection_name=config.collection_name,
            enable_cache=False,
        )
        from knowledge.rag.application.indexing.service import IndexService

        index = IndexService(vector_port=vector, embedding_model=embed, config=config)
        asyncio.run(
            index.index_document(
                "d1",
                "æ¡¥æ¢æ£æµè§èä¸å»æ¤è¦æ±æè¦ã",
                "t1",
            )
        )

        rag = RAGPortAdapter(
            vector_port=vector,
            embedding_model=embed,
            config=config,
            router=router,
            enable_cache=False,
        )
        request = RequestContext(
            tenant_id="t1",
            user_id="u1",
            session_id="s1",
            trace_id="tr1",
            channel="test",
            acl=acl_allow_all_docs(),
        )
        bundle = asyncio.run(
            rag.route_and_retrieve(
                "æ¡¥æ¢æ£æµ",
                request,
                plan={"primary": "vector", "top_k": 5},
            )
        )
        assert len(bundle.evidences) >= 1
        assert bundle.plan.get("primary") == "vector"
        assert bundle.evidences[0].source_type == SourceType.VECTOR

    def test_auto_route_classifies_semantic(self, tmp_path):
        config = RagPipelineConfig(
            collection_name="rt2",
            enable_cache=False,
            retrieval=replace(RagPipelineConfig().retrieval, enable_router=True, auto_route=True),
        )

        vector = ChromaVectorAdapter(persist_directory=str(tmp_path / "chroma2"))
        embed = MockEmbeddingModel(32)
        router = RetrievalRouter(
            vector_port=vector,
            embedding_model=embed,
            collection_name="rt2",
            enable_cache=False,
        )
        rag = RAGPortAdapter(
            vector_port=vector,
            embedding_model=embed,
            config=config,
            router=router,
            enable_cache=False,
        )
        request = RequestContext(
            tenant_id="t1",
            user_id="u1",
            session_id="s1",
            trace_id="tr2",
            channel="test",
            acl=acl_allow_all_docs(),
        )
        from knowledge.rag.application.indexing.service import IndexService

        index = IndexService(vector_port=vector, embedding_model=embed, config=config)
        asyncio.run(
            index.index_document("d1", "å¦ä½è¿è¡ä»£ç å®¡æ¥çæä½³å®è·µã", "t1")
        )
        bundle = asyncio.run(
            rag.route_and_retrieve("å¦ä½è¿è¡ä»£ç å®¡æ¥ï¼", request)
        )
        assert "primary" in (bundle.plan or {})
