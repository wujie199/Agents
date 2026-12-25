"""本地 BAAI/bge-small-zh-v1.5 向量（sentence-transformers）。"""

import asyncio
import logging
from pathlib import Path
from threading import Lock
from typing import List, Optional

from knowledge.model_mount import (
    DEFAULT_EMBEDDING_MODEL,
    require_mounted_volume,
    unmounted_reminder,
)

_log = logging.getLogger("knowledge.rag.components.embedding.local_bge")


class LocalBgeEmbedding:
    """使用本地 bge-small-zh-v1.5 生成文本向量；接口与 Embedder / MockEmbeddingModel 一致。"""

    def __init__(
        self,
        model_dir: Optional[str] = None,
        device: Optional[str] = None,
        normalize_embeddings: bool = True,
    ):
        try:
            from knowledge.torch_preload import preload_torch_for_windows

            preload_torch_for_windows()
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            raise ImportError(
                "本地 embedding 加载失败: "
                f"{exc}. 若提示 huggingface-hub 版本不兼容，请执行: "
                'pip install "huggingface-hub>=0.34.0,<1.0"'
            ) from exc

        if model_dir:
            resolved = Path(model_dir).expanduser()
            if not resolved.is_absolute():
                resolved = (Path.cwd() / resolved).resolve()
            else:
                resolved = resolved.resolve()
            self._model_dir = str(resolved)
        else:
            self._model_dir = str(DEFAULT_EMBEDDING_MODEL)

        require_mounted_volume(
            self._model_dir,
            purpose="RAG 本地 embedding（bge-small-zh-v1.5）",
            env_hint="可在 config/rag.yml 的 embedding 段或 RAG_EMBEDDING_MODEL 指定路径",
        )

        model_path = Path(self._model_dir)
        if not (model_path / "config.json").is_file():
            raise FileNotFoundError(
                f"本地 embedding 目录不完整: {self._model_dir}\n"
                + unmounted_reminder(
                    path=self._model_dir,
                    purpose="RAG embedding 权重缺失",
                    env_hint="embedding.model_path",
                )
            )

        self._normalize = normalize_embeddings
        kwargs = {}
        if device is not None:
            kwargs["device"] = device
        self._model = SentenceTransformer(self._model_dir, **kwargs)
        self._infer_lock = Lock()
        _log.info("已加载本地 embedding: %s", self._model_dir)

    @property
    def model_dir(self) -> str:
        return self._model_dir

    def token_length(self, text: str) -> int:
        tokenizer = self._model.tokenizer
        return len(tokenizer.encode(text, add_special_tokens=False))

    def truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        tokenizer = self._model.tokenizer
        token_ids = tokenizer.encode(text, add_special_tokens=False)[:max_tokens]
        return tokenizer.decode(token_ids, skip_special_tokens=True)

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        with self._infer_lock:
            vectors = self._model.encode(
                texts,
                normalize_embeddings=self._normalize,
                convert_to_numpy=True,
            )
        return vectors.tolist()

    async def aembed(self, texts: List[str]) -> List[List[float]]:
        return await asyncio.to_thread(self.embed, texts)
