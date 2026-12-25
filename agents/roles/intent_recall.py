# -*- coding: utf-8 -*-
"""意图语义召回：用本地向量在意图样例库中找相近说法。"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import yaml

from orchestration.chat.chat_config import ChatAgentConfig

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_EXAMPLES = _REPO_ROOT / "config" / "intent_examples.yml"
_CACHE_PATH = _REPO_ROOT / "var" / "data" / "intent_recall_vectors.json"

_INDEX: dict[str, Any] = {"key": "", "rows": []}


@dataclass(frozen=True)
class IntentHit:
    intent: str
    text: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "text": self.text,
            "score": round(float(self.score), 4),
        }


def _examples_path(cfg: ChatAgentConfig) -> Path:
    raw = str(getattr(cfg, "retrieval_intent_examples_path", "") or "").strip()
    if raw:
        path = Path(raw)
        if not path.is_absolute():
            path = _REPO_ROOT / path
        return path
    return _DEFAULT_EXAMPLES


def load_intent_examples(cfg: ChatAgentConfig) -> list[dict[str, str]]:
    path = _examples_path(cfg)
    if not path.is_file():
        logger.warning("意图样例文件不存在: %s", path)
        return []
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    rows: list[dict[str, str]] = []
    for item in payload.get("examples") or []:
        if not isinstance(item, dict):
            continue
        intent = str(item.get("intent") or "").strip()
        text = str(item.get("text") or "").strip()
        if intent and text:
            rows.append({"intent": intent, "text": text})
    return rows


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for a, b in zip(left, right):
        dot += float(a) * float(b)
        left_norm += float(a) * float(a)
        right_norm += float(b) * float(b)
    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    return dot / math.sqrt(left_norm * right_norm)


def _embedding_port(models: Any) -> Any:
    if models is None:
        return None
    getter = getattr(models, "get_embedding_port", None) or getattr(
        models, "get_embedding", None
    )
    if not callable(getter):
        return None
    try:
        return getter("embedding")
    except Exception as exc:
        logger.warning("意图召回无法加载 embedding: %s", exc)
        return None


def _cache_key(path: Path, examples: Sequence[dict[str, str]]) -> str:
    stamp = path.stat().st_mtime_ns if path.is_file() else 0
    texts = "|".join(f"{row['intent']}:{row['text']}" for row in examples)
    return f"{path}:{stamp}:{texts}"


def _load_cached_vectors(key: str, size: int) -> Optional[list[list[float]]]:
    if not _CACHE_PATH.is_file():
        return None
    try:
        payload = json.loads(_CACHE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None
    if payload.get("key") != key:
        return None
    vectors = payload.get("vectors") or []
    if len(vectors) != size:
        return None
    return vectors


def _save_cached_vectors(key: str, vectors: Sequence[Sequence[float]]) -> None:
    try:
        _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        _CACHE_PATH.write_text(
            json.dumps({"key": key, "vectors": vectors}, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception as exc:
        logger.warning("意图向量缓存写入失败: %s", exc)


async def _embed_texts(port: Any, texts: list[str]) -> list[list[float]]:
    aembed = getattr(port, "aembed", None)
    if callable(aembed):
        return await aembed(texts)
    embed = getattr(port, "embed", None)
    if not callable(embed):
        raise RuntimeError("embedding port 缺少 embed/aembed")
    return embed(texts)


async def _ensure_index(
    cfg: ChatAgentConfig,
    models: Any,
) -> list[dict[str, Any]]:
    examples = load_intent_examples(cfg)
    if not examples:
        return []
    path = _examples_path(cfg)
    key = _cache_key(path, examples)
    if _INDEX.get("key") == key and _INDEX.get("rows"):
        return list(_INDEX["rows"])

    vectors = _load_cached_vectors(key, len(examples))
    if vectors is None:
        port = _embedding_port(models)
        if port is None:
            return []
        vectors = await _embed_texts(port, [row["text"] for row in examples])
        if len(vectors) != len(examples):
            return []
        _save_cached_vectors(key, vectors)

    rows = [
        {"intent": row["intent"], "text": row["text"], "vector": vector}
        for row, vector in zip(examples, vectors)
    ]
    _INDEX["key"] = key
    _INDEX["rows"] = rows
    return rows


async def recall_similar_intents(
    query: str,
    cfg: ChatAgentConfig,
    models: Any = None,
) -> list[IntentHit]:
    """从意图样例向量库召回相近说法。失败时返回空列表，不阻断后续路由。"""
    if not getattr(cfg, "retrieval_intent_recall", False):
        return []
    q = (query or "").strip()
    if not q:
        return []
    try:
        rows = await _ensure_index(cfg, models)
        if not rows:
            return []
        port = _embedding_port(models)
        if port is None:
            return []
        query_vec = (await _embed_texts(port, [q]))[0]
    except Exception as exc:
        logger.warning("意图语义召回失败: %s", exc)
        return []

    scored = [
        IntentHit(
            intent=str(row["intent"]),
            text=str(row["text"]),
            score=_cosine(query_vec, row["vector"]),
        )
        for row in rows
    ]
    scored.sort(key=lambda item: item.score, reverse=True)
    min_score = float(getattr(cfg, "retrieval_intent_recall_min_score", 0.45) or 0.45)
    top_k = max(1, int(getattr(cfg, "retrieval_intent_recall_top_k", 5) or 5))
    hits = [item for item in scored if item.score >= min_score][:top_k]
    return hits


def candidate_intents(
    hits: Sequence[IntentHit],
    regex_intent: str = "",
) -> list[str]:
    """召回意图去重，并保留正则基线，供 Laya / 大模型选择。"""
    ordered: list[str] = []
    for item in hits:
        if item.intent and item.intent not in ordered:
            ordered.append(item.intent)
    if regex_intent and regex_intent not in ordered:
        ordered.append(regex_intent)
    return ordered
