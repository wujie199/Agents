"""Storage 独立 registry。"""

from pathlib import Path
from typing import Any

from knowledge.rag.application.embedding.collection import effective_collection_name
from knowledge.rag.config.pipeline import RagPipelineConfig


def build_bm25_index(data_dir: Path, cfg: RagPipelineConfig) -> Any:
    from knowledge.rag.components.storage.bm25_local import LocalBm25Index
    return LocalBm25Index.for_collection(data_dir, effective_collection_name(cfg))

