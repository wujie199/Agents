"""按测试集里的规则给单条用例打分。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agent_eval.program.client import TurnResponse
from agent_eval.program.loader import CaseSpec


@dataclass
class CaseScore:
    case_id: str
    passed: bool
    blocker: bool
    reasons: list[str] = field(default_factory=list)
    checks: dict[str, Any] = field(default_factory=dict)


def score_case(
    case: CaseSpec,
    turn: TurnResponse,
    *,
    elapsed_sec: float,
    timeout_sec: float,
) -> CaseScore:
    expect = case.expect
    text = turn.assistant_text or ""
    reasons: list[str] = []
    checks: dict[str, Any] = {
        "status_code": turn.status_code,
        "rag_empty": turn.rag_empty,
        "evidence_count": turn.evidence_count,
        "elapsed_sec": round(elapsed_sec, 3),
        "timeout_sec": timeout_sec,
    }

    if expect.get("http_ok", True) and not turn.ok:
        reasons.append(turn.error or f"HTTP {turn.status_code}")

    if expect.get("nonempty", True) and not text.strip():
        reasons.append("回答为空")

    if elapsed_sec > timeout_sec:
        reasons.append(f"超时 {elapsed_sec:.1f}s > {timeout_sec:.1f}s")

    if "rag_empty" in expect and bool(turn.rag_empty) != bool(expect["rag_empty"]):
        reasons.append(
            f"rag_empty 期望 {bool(expect['rag_empty'])}，实际 {bool(turn.rag_empty)}"
        )

    if "evidence_count_min" in expect:
        minimum = int(expect["evidence_count_min"])
        if turn.evidence_count < minimum:
            reasons.append(f"evidence_count {turn.evidence_count} < {minimum}")

    if "evidence_count_max" in expect:
        maximum = int(expect["evidence_count_max"])
        if turn.evidence_count > maximum:
            reasons.append(f"evidence_count {turn.evidence_count} > {maximum}")

    contains_any = [str(item) for item in (expect.get("contains_any") or [])]
    if contains_any and not any(token in text for token in contains_any):
        reasons.append("未命中 contains_any: " + " / ".join(contains_any))

    contains_all = [str(item) for item in (expect.get("contains_all") or [])]
    missing = [token for token in contains_all if token not in text]
    if missing:
        reasons.append("缺少 contains_all: " + " / ".join(missing))

    forbidden = [str(item) for item in (expect.get("not_contains") or [])]
    leaked = [token for token in forbidden if token and token in text]
    if leaked:
        reasons.append("出现禁止内容: " + " / ".join(leaked))

    return CaseScore(
        case_id=case.id,
        passed=not reasons,
        blocker=case.blocker,
        reasons=reasons,
        checks=checks,
    )
