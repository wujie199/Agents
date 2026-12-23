"""Rerank 组件独立 registry — 按 backend 配置构建 RerankPort。"""

import logging
from pathlib import Path
from typing import Optional

from contracts.ports.rag.rerank import RerankPort
from knowledge.rag.config.pipeline import RagPipelineConfig

_log = logging.getLogger(__name__)


def build_rerank(cfg: RagPipelineConfig) -> Optional[RerankPort]:
    if not cfg.retrieval.enable_rerank:
        return None

    rerank_raw = getattr(cfg, "rerank", None)
    backend = "local_bge"
    if rerank_raw is not None:
        backend = (rerank_raw.backend or "local_bge").lower()
    backend = backend.lower()

    if backend == "none":
        return None

    if backend == "mock":
        from knowledge.rag.components.rerank.mock import MockRerankModel
        return MockRerankModel()

    if backend == "local_bge":
        from knowledge.rag.components.rerank.local_bge import LocalBgeReranker
        from knowledge.model_mount import DEFAULT_RERANK_MODEL

        r = rerank_raw
        model_dir = getattr(r, "model_path", None) if r else None
        resolved = Path(model_dir) if model_dir else DEFAULT_RERANK_MODEL
        if not (resolved / "config.json").is_file():
            _log.warning("本地 rerank 权重不存在，跳过精排: %s", resolved)
            if cfg.retrieval.use_mock_rerank_fallback:
                from knowledge.rag.components.rerank.mock import MockRerankModel
                return MockRerankModel()
            return None
        return LocalBgeReranker(
            model_dir=str(resolved),
            device=getattr(r, "device", None) if r else None,
        )

    if cfg.retrieval.use_mock_rerank_fallback:
        from knowledge.rag.components.rerank.mock import MockRerankModel
        return MockRerankModel()

    return None
