"""元数据管道 — 从 application 层 re-export。"""

from knowledge.rag.application.metadata_pipeline import apply_metadata_enrichment

__all__ = ["apply_metadata_enrichment"]
