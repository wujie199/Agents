"""兼容层：在线 RAG 组装已迁至 document.rag.bootstrap.online。"""

from pathlib import Path

from knowledge.rag.bootstrap.online import (
    RagStack,
    build_rag_stack,
    build_retrieval_router,
    resolve_embedding_model,
    resolve_rerank_model,
)


def offline_manifest_has_tenant(data_dir: str, tenant_id: str) -> bool:
    """供 agents/context_factory 查询离线索引租户，避免直连 IndexManifest 路径。"""
    from knowledge.rag.application.indexing.index_manifest import IndexManifest
    from contracts.composition.production_factory import _resolve_dev_rag_paths

    _, rag_base = _resolve_dev_rag_paths(data_dir)
    rag_dir = Path(rag_base)
    if not (rag_dir / "indexed_by_md5.json").is_file():
        return False
    return IndexManifest.for_data_dir(rag_dir).has_tenant(tenant_id)


__all__ = [
    "RagStack",
    "build_rag_stack",
    "build_retrieval_router",
    "resolve_embedding_model",
    "resolve_rerank_model",
    "offline_manifest_has_tenant",
]
