"""根据门槛判断这次评测能不能放行。"""

from __future__ import annotations

from dataclasses import dataclass, field

from agent_eval.program.loader import GateSpec
from agent_eval.program.scorer import CaseScore


@dataclass
class GateResult:
    passed: bool
    pass_rate: float
    passed_count: int
    total: int
    failed_ids: list[str] = field(default_factory=list)
    failed_blockers: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


def evaluate_gate(scores: list[CaseScore], gate: GateSpec) -> GateResult:
    total = len(scores)
    passed_count = sum(1 for item in scores if item.passed)
    pass_rate = (passed_count / total) if total else 0.0
    failed_ids = [item.case_id for item in scores if not item.passed]
    failed_blockers = [
        item.case_id for item in scores if item.blocker and not item.passed
    ]
    reasons: list[str] = []

    if total == 0:
        reasons.append("没有可评分用例")
    if pass_rate + 1e-9 < gate.min_pass_rate:
        reasons.append(
            f"通过率 {pass_rate:.0%} 低于门槛 {gate.min_pass_rate:.0%}"
        )
    if gate.blocker_must_pass and failed_blockers:
        reasons.append("阻断用例失败: " + ", ".join(failed_blockers))

    return GateResult(
        passed=not reasons,
        pass_rate=pass_rate,
        passed_count=passed_count,
        total=total,
        failed_ids=failed_ids,
        failed_blockers=failed_blockers,
        reasons=reasons,
    )
