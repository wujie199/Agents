import asyncio
import logging
from typing import Any, List, Optional

from contracts.domain.evidence import Evidence


async def apply_rerank(
    rerank_model: Any,
    query: str,
    evidences: List[Evidence],
    top_n: int,
    logger: Optional[logging.Logger] = None,
) -> List[Evidence]:
    """Module docstring."""
    import time as _time

    log = logger or logging.getLogger("rag.retrieval.rerank")
    if not evidences or rerank_model is None or top_n <= 0:
        return evidences[:top_n] if top_n else evidences

    try:
        documents = [e.content for e in evidences]
        if not hasattr(rerank_model, "rerank"):
            return evidences[:top_n]

        _t0 = _time.perf_counter()
        raw = await asyncio.to_thread(
            rerank_model.rerank, query, documents, top_n=top_n
        )
        _ms = round((_time.perf_counter() - _t0) * 1000, 1)
        # #region agent log
        try:
            from utils.debug_session_log import agent_dbg

            agent_dbg(
                "RAG",
                "knowledge/rag/.../rerank_utils.py:apply_rerank",
                "rerank_call",
                {
                    "elapsed_ms": _ms,
                    "n_docs": len(documents),
                    "top_n": top_n,
                    "n_raw": len(raw or []),
                },
            )
        except Exception:
            pass
        # #endregion
        if not raw:
            return evidences[:top_n]

        reranked: List[Evidence] = []
        for item in raw:
            if isinstance(item, dict):
                idx = int(item.get("index", 0))
                score = float(item.get("score", 0.0))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                idx, score = int(item[0]), float(item[1])
            else:
                continue
            if idx >= len(evidences):
                continue
            e = evidences[idx]
            reranked.append(
                Evidence(
                    id=e.id,
                    content=e.content,
                    score=score,
                    source_type=e.source_type,
                    citation=e.citation,
                    metadata={**e.metadata, "rerank_score": score},
                )
            )
        return reranked[:top_n] if reranked else evidences[:top_n]
    except (RuntimeError, ValueError, OSError) as exc:
        log.warning("Rerank failed: %s", exc)
        return evidences[:top_n]
