"""RAG 配置子包 — re-export 所有配置类与加载函数，保持向后兼容。"""

from knowledge.rag.config.ingest import IngestConfig
from knowledge.rag.config.retrieval import RetrievalConfig
from knowledge.rag.config.rewrite import RewriteConfig
from knowledge.rag.config.embedding import EmbeddingConfig
from knowledge.rag.config.rerank import RerankConfig
from knowledge.rag.config.metadata import MetadataConfig
from knowledge.rag.config.pipeline import (
    RagPipelineConfig,
    RAG_PIPELINE_PROFILES,
    compute_index_config_hash,
    detect_rag_profile_for_path,
    load_rag_pipeline_config,
    resolve_rag_pipeline_config_path,
)
from knowledge.rag.config.rag_yaml import (
    RAG_PROFILES,
    resolve_rag_config_path,
    load_rag_eval_section,
    load_rag_scenarios_section,
)

__all__ = [
    "IngestConfig",
    "RetrievalConfig",
    "RewriteConfig",
    "EmbeddingConfig",
    "RerankConfig",
    "MetadataConfig",
    "RagPipelineConfig",
    "RAG_PROFILES",
    "RAG_PIPELINE_PROFILES",
    "compute_index_config_hash",
    "detect_rag_profile_for_path",
    "load_rag_pipeline_config",
    "resolve_rag_config_path",
    "resolve_rag_pipeline_config_path",
    "load_rag_eval_section",
    "load_rag_scenarios_section",
]
