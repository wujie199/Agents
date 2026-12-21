"""Embedding 组件 — port + 实现 + registry。"""

from knowledge.rag.components.embedding.port import EmbeddingPort
from knowledge.rag.components.embedding.registry import build_embedding

__all__ = ["EmbeddingPort", "build_embedding"]
