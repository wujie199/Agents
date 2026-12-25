# -*- coding: utf-8 -*-
"""RAG 证据分级：有检索片段视为可交给模型，完全没搜到才记为 miss。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal, Optional, Sequence

from contracts.domain.evidence import Evidence, EvidenceBundle, evidence_routing_score

from orchestration.chat.chat_config import ChatAgentConfig

RagGrade = Literal["strong", "weak", "miss"]

# 疑问/虚词：去掉后剩余为内容焦点
_STOP_PHRASES = (
    "有没有",
    "有什么",
    "有哪些",
    "是什么",
    "是哪些",
    "怎么样",
    "怎么做",
    "如何",
    "怎样",
    "什么",
    "哪些",
    "哪个",
    "多少",
    "可否",
    "能否",
    "可以",
    "请帮我",
    "帮我",
    "请问",
    "一下",
    "介绍",
    "告诉我",
    "查一下",
    "检索",
)
_STOP_CHARS = set("的了吗呢啊呀吧嘛么？?！!。，,、；;：:（）()[]【】《》<>\"' \t\n\r")


@dataclass(frozen=True)
class RagGradeResult:
    grade: RagGrade
    top_score: float
    evidence_count: int
    query_terms: tuple[str, ...]
    matched_terms: tuple[str, ...]
    missing_terms: tuple[str, ...]
    reason: str

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "grade": self.grade,
            "top_score": round(self.top_score, 4),
            "evidence_count": self.evidence_count,
            "query_terms": list(self.query_terms),
            "matched_terms": list(self.matched_terms),
            "missing_terms": list(self.missing_terms),
            "reason": self.reason,
        }


def extract_query_content_terms(query: str) -> list[str]:
    """从问题中抽出内容词（去疑问套话），用于主题重叠判定。"""
    q = (query or "").strip().lower()
    if not q:
        return []
    for phrase in sorted(_STOP_PHRASES, key=len, reverse=True):
        q = q.replace(phrase, " ")
    q = "".join(ch if ch not in _STOP_CHARS else " " for ch in q)
    parts = re.findall(r"[\u4e00-\u9fff]{2,}|[a-z0-9][a-z0-9\-_.]{1,}", q)
    seen: set[str] = set()
    out: list[str] = []
    for p in parts:
        if p in seen:
            continue
        seen.add(p)
        out.append(p)
    return out


def _evidence_blob(evidences: Sequence[Evidence], *, max_chars: int = 8000) -> str:
    parts: list[str] = []
    used = 0
    for ev in evidences:
        text = (ev.content or "").strip().lower()
        if not text:
            continue
        if used + len(text) > max_chars:
            text = text[: max(0, max_chars - used)]
        parts.append(text)
        used += len(text)
        if used >= max_chars:
            break
    return "\n".join(parts)


def assess_rag_grade(
    query: str,
    bundle: Optional[EvidenceBundle],
    cfg: ChatAgentConfig,
) -> RagGradeResult:
    """有过滤后的检索片段就记为 strong，交给模型结合问题判断。

    内容词重叠只写入审计，不再用来丢掉已召回片段。
    片段能否回答，由系统提示词中的回答约束交给模型决定。
    """
    _ = cfg  # 分级不再用分数门槛或“全部内容词必须出现”
    evidences = list(bundle.evidences or []) if bundle and not bundle.empty else []
    terms = extract_query_content_terms(query)
    if not evidences:
        return RagGradeResult(
            grade="miss",
            top_score=0.0,
            evidence_count=0,
            query_terms=tuple(terms),
            matched_terms=(),
            missing_terms=tuple(terms),
            reason="no_evidence",
        )

    scores = [float(evidence_routing_score(ev)) for ev in evidences]
    top_score = max(scores) if scores else 0.0
    blob = _evidence_blob(evidences)
    matched = tuple(t for t in terms if t in blob)
    missing = tuple(t for t in terms if t not in blob)
    return RagGradeResult(
        grade="strong",
        top_score=top_score,
        evidence_count=len(evidences),
        query_terms=tuple(terms),
        matched_terms=matched,
        missing_terms=missing,
        reason="retrieved",
    )


def should_run_web_for_grade(
    grade: RagGrade,
    cfg: ChatAgentConfig,
) -> tuple[bool, str]:
    """按 web_search_policy 决定是否外搜。返回 (run, reason)。"""
    policy = str(getattr(cfg, "web_search_policy", "on_weak") or "on_weak").lower()
    if policy == "never":
        policy = "on_weak"
    if policy == "always":
        return True, "policy_always"
    if policy == "on_miss":
        if grade == "miss":
            return True, "grade_miss"
        return False, f"skip_grade_{grade}"
    # on_weak（默认）：miss 或 weak 都外搜
    if grade in ("miss", "weak"):
        return True, f"grade_{grade}"
    return False, "rag_strong"
