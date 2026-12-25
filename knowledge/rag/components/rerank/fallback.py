"""云端 rerank 失败时立即回退本地，不重试。"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

_log = logging.getLogger(__name__)


class FallbackReranker:
    def __init__(
        self,
        primary: Any,
        fallback_factory: Optional[Callable[[], Any]] = None,
    ):
        self._primary = primary
        self._fallback_factory = fallback_factory
        self._fallback = None
        self._fallback_failed = False

    def _get_fallback(self) -> Any:
        if self._fallback is not None or self._fallback_failed:
            return self._fallback
        if self._fallback_factory is None:
            self._fallback_failed = True
            return None
        try:
            self._fallback = self._fallback_factory()
        except Exception as exc:
            self._fallback_failed = True
            _log.warning("本地 rerank 回退加载失败: %s", exc)
            self._fallback = None
        return self._fallback

    def rerank(
        self,
        query: str,
        documents: List[str],
        top_n: int = 5,
    ) -> List[Dict[str, Any]]:
        try:
            return self._primary.rerank(query, documents, top_n=top_n)
        except Exception as exc:
            _log.warning("云端 rerank 失败，立即回退本地: %s", exc)
            fallback = self._get_fallback()
            if fallback is None:
                raise
            return fallback.rerank(query, documents, top_n=top_n)
