"""向后兼容层 — 所有 registry 函数已迁移至 components/ 子包。"""

from knowledge.rag.components.embedding.registry import build_embedding, resolve_local_embedding
from knowledge.rag.components.rerank.registry import build_rerank
from knowledge.rag.components.ingest.registry import build_ingest
from knowledge.rag.components.metadata.registry import build_metadata_enricher
from knowledge.rag.components.storage.registry import build_bm25_index

__all__ = [
    "build_embedding",
    "resolve_local_embedding",
    "build_rerank",
    "build_ingest",
    "build_metadata_enricher",
    "build_bm25_index",
]
