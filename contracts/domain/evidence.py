from dataclasses import dataclass, field
from typing import Any, Optional, List, Literal
from enum import Enum


class SourceType(str, Enum):
    VECTOR = "vector"
    SQL = "sql"
    GRAPH = "graph"
    CACHE = "cache"


class DegradedReason(str, Enum):
    ALL_BACKENDS_FAILED = "all_backends_failed"
    VECTOR_UNAVAILABLE = "vector_unavailable"
    GRAPH_UNAVAILABLE = "graph_unavailable"
    PARTIAL_RESULTS = "partial_results"


@dataclass
class Evidence:
    id: str
    content: str
    source_type: SourceType
    score: float = 0.0
    citation: Optional[str] = None
    metadata: dict = field(default_factory=dict)


def evidence_routing_score(evidence: Any) -> float:
    """用于排序的有效分：优先 routing_score，其次 rerank_score / score。

    放在 contracts 层，避免 agents 直连 knowledge.rag 实现细节。
    """
    meta = getattr(evidence, "metadata", None) or {}
    raw = meta.get("routing_score")
    if raw is not None:
        return float(raw)
    raw = meta.get("rerank_score")
    if raw is not None:
        return float(raw)
    return float(getattr(evidence, "score", None) or 0.0)


@dataclass
class EvidenceBundle:
    evidences: List[Evidence] = field(default_factory=list)
    plan: Optional[dict] = None
    empty: bool = False
    degraded_reason: Optional[DegradedReason] = None
    error_code: Optional[str] = None

    def __post_init__(self):
        if not self.evidences and not self.empty:
            self.empty = True

    @classmethod
    def empty_bundle(
        cls,
        reason: DegradedReason,
        error_code: str,
        plan: Optional[dict] = None
    ) -> "EvidenceBundle":
        return cls(
            evidences=[],
            empty=True,
            degraded_reason=reason,
            error_code=error_code,
            plan=plan
        )

    def is_degraded(self) -> bool:
        return self.degraded_reason is not None

    def total_content_length(self) -> int:
        return sum(len(e.content) for e in self.evidences)
