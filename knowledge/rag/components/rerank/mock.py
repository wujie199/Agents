import re
from typing import Any, Dict, List

from contracts.ports.rag.rerank import RerankPort

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN_RE.findall(text or "") if t.strip()}


class MockRerankModel(RerankPort):
    """Dev/test reranker: token overlap with query."""

    def rerank(
        self,
        query: str,
        documents: List[str],
        top_n: int = 5,
    ) -> List[Dict[str, Any]]:
        q_tokens = _tokens(query)
        scored = []
        denom = max(1, len(q_tokens))
        for idx, doc in enumerate(documents):
            d_tokens = _tokens(doc)
            overlap = len(q_tokens & d_tokens) / denom
            scored.append((idx, float(overlap) + 0.01 * (len(documents) - idx) / max(1, len(documents))))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [
            {"index": idx, "score": score}
            for idx, score in scored[:top_n]
        ]
