"""RAG 组装辅助：将 models.yml 中的模型路径注入管道配置。"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Optional, Tuple

from knowledge.rag.config.pipeline import RagPipelineConfig


def ensure_model_registry(
    models: Any,
    *,
    config_dir: str = "config",
) -> Any:
    if models is not None:
        return models
    from infra.model.config_path import resolve_models_config
    from infra.model.registry import ModelRegistry

    return ModelRegistry(config_path=resolve_models_config(config_dir))


def apply_models_to_rag_config(
    cfg: RagPipelineConfig,
    models: Any,
    *,
    config_dir: str = "config",
) -> Tuple[RagPipelineConfig, Any]:
    registry = ensure_model_registry(models, config_dir=config_dir)
    ocr_root = registry.get_ocr_model_root()
    if ocr_root:
        cfg = replace(cfg, ingest=replace(cfg.ingest, ocr_model_root=ocr_root))
    try:
        emb = registry._get_profile_for_role("embedding")
        if getattr(emb, "model_path", None):
            cfg = replace(
                cfg,
                embedding=replace(cfg.embedding, model_path=emb.model_path),
            )
        rerank = registry._get_profile_for_role("rerank")
        if getattr(rerank, "model_path", None):
            cfg = replace(
                cfg,
                rerank=replace(cfg.rerank, model_path=rerank.model_path),
            )
    except Exception:
        pass
    return cfg, registry
