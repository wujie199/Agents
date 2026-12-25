"""Glodon rerank-v1 云端精排。失败不重试，由 FallbackReranker 立即切本地。"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

_log = logging.getLogger(__name__)


def _extract_items(payload: Any) -> List[Any]:
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        return []
    data = payload.get("data", payload)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("results", "rerank", "items", "texts"):
            value = data.get(key)
            if isinstance(value, list):
                return value
    for key in ("results", "rerank"):
        value = payload.get(key)
        if isinstance(value, list):
            return value
    return []


def _item_score(item: dict[str, Any]) -> Optional[float]:
    for key in ("score", "relevance_score", "similarity", "rank_score"):
        if key in item and item[key] is not None:
            try:
                return float(item[key])
            except (TypeError, ValueError):
                return None
    return None


def parse_glodon_rerank_response(
    payload: Any,
    documents: List[str],
    top_n: int,
) -> List[Dict[str, Any]]:
    items = _extract_items(payload)
    if not items:
        raise RuntimeError("云端 rerank 返回空结果")

    text_to_index = {doc: idx for idx, doc in enumerate(documents)}
    parsed: List[Dict[str, Any]] = []
    missing_score = False
    for rank, item in enumerate(items):
        if isinstance(item, dict):
            idx = item.get("index")
            text = item.get("text") or item.get("document")
            score = _item_score(item)
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            idx, score = item[0], item[1]
            text = None
            try:
                score = float(score)
            except (TypeError, ValueError):
                score = None
        else:
            continue
        if idx is None and text is not None:
            idx = text_to_index.get(str(text))
        try:
            idx_int = int(idx)
        except (TypeError, ValueError):
            continue
        if idx_int < 0 or idx_int >= len(documents):
            continue
        if score is None:
            missing_score = True
            # 接口未返回分数时按名次映射到 (0.5, 1.0]，保证现有阈值仍可工作
            score = 1.0 - (rank / max(len(items), 1)) * 0.49
        parsed.append({"index": idx_int, "score": float(score)})

    if not parsed:
        raise RuntimeError("云端 rerank 结果无法解析")
    if missing_score:
        _log.warning("云端 rerank 未返回分数，已按排序名次生成兼容分数")
    parsed.sort(key=lambda x: x["score"], reverse=True)
    limit = min(top_n, len(parsed)) if top_n > 0 else len(parsed)
    return parsed[:limit]


class GlodonReranker:
    """调用 Glodon `v2/infer?serviceId=rerank-v1`，单次请求，不重试。"""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: Optional[str] = None,
        timeout: float = 8.0,
        model_name: str = "rerank-v1",
    ):
        if not base_url:
            raise ValueError("云端 rerank 缺少 base_url")
        self._base_url = base_url
        self._api_key = api_key or ""
        self._timeout = timeout
        self._model_name = model_name

    def rerank(
        self,
        query: str,
        documents: List[str],
        top_n: int = 5,
    ) -> List[Dict[str, Any]]:
        if not documents:
            return []
        if not self._api_key:
            raise RuntimeError("云端 rerank 缺少 GLODON_API_KEY")

        import httpx

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        body = {"query": query, "texts": list(documents)}
        try:
            with httpx.Client(timeout=self._timeout) as client:
                response = client.post(self._base_url, headers=headers, json=body)
        except Exception as exc:
            raise RuntimeError(f"云端 rerank 请求失败: {exc}") from exc

        if response.status_code >= 400:
            raise RuntimeError(
                f"云端 rerank HTTP {response.status_code}: {response.text[:200]}"
            )
        try:
            payload = response.json()
        except Exception as exc:
            raise RuntimeError("云端 rerank 响应不是 JSON") from exc

        if isinstance(payload, dict):
            code = payload.get("code")
            if code not in (None, 200, "200"):
                raise RuntimeError(
                    f"云端 rerank 业务失败: {payload.get('message') or code}"
                )
        return parse_glodon_rerank_response(payload, documents, top_n)
