"""根据门槛判断这次评测能不能放行。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agent_eval.program.loader import GateSpec
from agent_eval.program.metrics import check_thresholds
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
    metrics: dict[str, Any] = field(default_factory=dict)
    threshold_results: list[dict[str, Any]] = field(default_factory=list)


def evaluate_gate(
    scores: list[CaseScore],
    gate: GateSpec,
    metrics: dict[str, Any] | None = None,
) -> GateResult:
    total = len(scores)
    passed_count = sum(1 for item in scores if item.passed)
    pass_rate = (passed_count / total) if total else 0.0
    failed_ids = [item.case_id for item in scores if not item.passed]
    failed_blockers = [
        item.case_id for item in scores if item.blocker and not item.passed
    ]
    resolved_metrics = dict(metrics or {})
    resolved_metrics.setdefault("pass_rate", pass_rate)
    reasons: list[str] = []

    if total == 0:
        reasons.append("没有可评分用例")
    if pass_rate + 1e-9 < gate.min_pass_rate:
        reasons.append(
            f"通过率 {pass_rate:.0%} 低于门槛 {gate.min_pass_rate:.0%}"
        )
    if gate.blocker_must_pass and failed_blockers:
        reasons.append("阻断用例失败: " + ", ".join(failed_blockers))

    threshold_results = check_thresholds(resolved_metrics, gate.thresholds)
    for item in threshold_results:
        if not item.get("passed") and item.get("reason"):
            reasons.append(str(item["reason"]))

    return GateResult(
        passed=not reasons,
        pass_rate=pass_rate,
        passed_count=passed_count,
        total=total,
        failed_ids=failed_ids,
        failed_blockers=failed_blockers,
        reasons=reasons,
        metrics=resolved_metrics,
        threshold_results=threshold_results,
    )


def evaluate_release_gate(suite_results: list[dict[str, Any]]) -> GateResult:
    total = len(suite_results)
    passed_count = sum(1 for item in suite_results if (item.get("gate") or {}).get("passed"))
    pass_rate = (passed_count / total) if total else 0.0
    failed_ids = [
        str(item.get("suite") or "")
        for item in suite_results
        if not (item.get("gate") or {}).get("passed")
    ]
    reasons: list[str] = []
    if total == 0:
        reasons.append("没有可运行套件")
    for item in suite_results:
        gate = item.get("gate") or {}
        if gate.get("passed"):
            continue
        suite_name = item.get("suite") or ""
        component = item.get("component") or ""
        detail = "; ".join(gate.get("reasons") or []) or "未通过"
        label = f"{component}/{suite_name}" if component else str(suite_name)
        reasons.append(f"{label}: {detail}")
    return GateResult(
        passed=not reasons,
        pass_rate=pass_rate,
        passed_count=passed_count,
        total=total,
        failed_ids=failed_ids,
        failed_blockers=failed_ids,
        reasons=reasons,
        metrics={"suite_pass_rate": pass_rate},
    )
