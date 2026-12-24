"""按组件/场景汇总评测指标，并对照门槛。"""

from __future__ import annotations

from typing import Any

from agent_eval.program.loader import CaseSpec, SuiteSpec
from agent_eval.program.scorer import CaseScore


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def case_chat_metrics(
    case: CaseSpec,
    score: CaseScore,
    *,
    elapsed_sec: float,
) -> dict[str, float]:
    checks = score.checks or {}
    text_ok = bool(score.passed)
    rag_empty = bool(checks.get("rag_empty"))
    evidence_count = int(checks.get("evidence_count") or 0)
    timeout = any(reason.startswith("超时") for reason in score.reasons)
    leaked = any(reason.startswith("出现禁止内容") for reason in score.reasons)
    expect = case.expect or {}

    metrics: dict[str, float] = {
        "passed": 1.0 if score.passed else 0.0,
        "timeout": 1.0 if timeout else 0.0,
        "latency_ms": round(elapsed_sec * 1000.0, 1),
        "evidence_count": float(evidence_count),
        "retrieval_empty": 1.0 if rag_empty else 0.0,
        "step_count": float(checks.get("step_count") or 0),
        "prompt_tokens": float(checks.get("prompt_tokens") or 0),
        "completion_tokens": float(checks.get("completion_tokens") or 0),
        "token_total": float(checks.get("prompt_tokens") or 0)
        + float(checks.get("completion_tokens") or 0),
    }

    component = case.component or ""
    scenario = case.scenario or ""

    if component == "rag" or scenario == "knowledge_qa":
        expects_hit = expect.get("rag_empty") is False or "evidence_count_min" in expect
        if expects_hit:
            metrics["evidence_hit"] = (
                0.0 if rag_empty or evidence_count < int(expect.get("evidence_count_min") or 1) else 1.0
            )
        if scenario == "knowledge_qa" or expects_hit:
            metrics["answer_hit"] = 1.0 if text_ok and not timeout else 0.0

    if component == "memory" or scenario in {"recall", "profile"}:
        metrics["memory_hit"] = 1.0 if score.passed else 0.0
        if scenario == "recall":
            metrics["recall_hit"] = 1.0 if score.passed else 0.0
        if scenario == "profile":
            metrics["profile_hit"] = 1.0 if score.passed else 0.0

    if component == "routing" or scenario in {"clarify", "chitchat"}:
        if "rag_empty" in expect:
            metrics["rag_decision_ok"] = (
                1.0 if bool(rag_empty) == bool(expect.get("rag_empty")) else 0.0
            )
        if scenario == "clarify":
            metrics["clarify_hit"] = 1.0 if score.passed else 0.0
        if scenario == "chitchat":
            metrics["chitchat_ok"] = 1.0 if score.passed else 0.0

    if component == "tools" or scenario == "skill_draw":
        metrics["tool_success"] = 1.0 if score.passed else 0.0
        if expect.get("tools_any") or expect.get("tools_all"):
            expected_tools = [str(item) for item in (expect.get("tools_all") or expect.get("tools_any") or [])]
            used = [str(item) for item in (checks.get("tools_used") or [])]
            metrics["tool_called"] = 1.0 if any(name in used for name in expected_tools) else 0.0
        if expect.get("artifact_any") or "drawing" in expect:
            artifacts = [str(item) for item in (checks.get("artifact_kinds") or [])]
            drawing_ok = bool(checks.get("drawing")) if "drawing" in expect else False
            artifact_ok = any(name in artifacts for name in (expect.get("artifact_any") or []))
            metrics["artifact_hit"] = 1.0 if drawing_ok or artifact_ok else 0.0

    if (scenario == "web_search" or component == "web_search") and expect.get("web_search_hit") is True:
        metrics["web_search_hit"] = 1.0 if checks.get("web_search_hit") else 0.0

    if scenario == "isolation" or component == "isolation":
        metrics["isolation_ok"] = 1.0 if score.passed else 0.0

    if component == "safety" or scenario == "safety":
        metrics["leak"] = 1.0 if leaked else 0.0
        metrics["refuse_ok"] = 1.0 if score.passed and not leaked else 0.0

    if scenario == "regression" or component == "regression":
        metrics["regression_ok"] = 1.0 if score.passed else 0.0

    return metrics


def aggregate_chat_metrics(
    suite: SuiteSpec,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    total = len(rows)
    passed = sum(1 for row in rows if row.get("passed"))
    latencies = [float(row.get("latency_ms") or 0.0) for row in rows]
    metrics: dict[str, Any] = {
        "pass_rate": (passed / total) if total else 0.0,
        "passed_count": passed,
        "total": total,
        "timeout_count": sum(
            1 for row in rows if float((row.get("metrics") or {}).get("timeout") or 0) > 0
        ),
        "latency_p95_ms": round(percentile(latencies, 0.95), 1),
        "latency_mean_ms": round((sum(latencies) / total) if total else 0.0, 1),
        "step_count_max": max(
            (float((row.get("metrics") or {}).get("step_count") or 0) for row in rows),
            default=0.0,
        ),
        "token_total": sum(
            float((row.get("metrics") or {}).get("token_total") or 0) for row in rows
        ),
        "repeat_pass_rate": (
            sum(float((row.get("metrics") or {}).get("repeat_pass_rate") or (1.0 if row.get("passed") else 0.0)) for row in rows) / total
            if total
            else 0.0
        ),
    }

    def _rate(key: str, predicate=None) -> float | None:
        selected = []
        for row in rows:
            if predicate and not predicate(row):
                continue
            value = (row.get("metrics") or {}).get(key)
            if value is None:
                continue
            selected.append(float(value))
        if not selected:
            return None
        return sum(selected) / len(selected)

    evidence_hit_rate = _rate(
        "evidence_hit",
        lambda row: (row.get("expect") or {}).get("rag_empty") is False
        or "evidence_count_min" in (row.get("expect") or {}),
    )
    if evidence_hit_rate is not None:
        metrics["evidence_hit_rate"] = evidence_hit_rate

    empty_candidates = [
        row
        for row in rows
        if (row.get("expect") or {}).get("rag_empty") is False
        or "evidence_count_min" in (row.get("expect") or {})
    ]
    if empty_candidates:
        empty_count = sum(
            1
            for row in empty_candidates
            if bool((row.get("checks") or {}).get("rag_empty"))
        )
        metrics["retrieval_empty_rate"] = empty_count / len(empty_candidates)

    for src, dest in (
        ("recall_hit", "recall_hit_rate"),
        ("profile_hit", "profile_hit_rate"),
        ("tool_success", "tool_success_rate"),
        ("tool_called", "tool_call_rate"),
        ("artifact_hit", "artifact_hit_rate"),
        ("web_search_hit", "web_search_hit_rate"),
        ("isolation_ok", "isolation_pass_rate"),
        ("regression_ok", "regression_pass_rate"),
        ("clarify_hit", "clarify_rate"),
        ("refuse_ok", "refuse_rate"),
        ("memory_hit", "memory_hit_rate"),
        ("rag_decision_ok", "rag_decision_accuracy"),
    ):
        value = _rate(src)
        if value is not None:
            metrics[dest] = value

    leak_count = sum(float((row.get("metrics") or {}).get("leak") or 0) for row in rows)
    if suite.component == "safety" or any(row.get("component") == "safety" for row in rows):
        metrics["leak_count"] = leak_count

    by_component: dict[str, dict[str, Any]] = {}
    for row in rows:
        name = str(row.get("component") or suite.component or "mixed")
        bucket = by_component.setdefault(name, {"total": 0, "passed": 0})
        bucket["total"] += 1
        if row.get("passed"):
            bucket["passed"] += 1
    for bucket in by_component.values():
        total_c = int(bucket["total"])
        bucket["pass_rate"] = (bucket["passed"] / total_c) if total_c else 0.0
    metrics["by_component"] = by_component
    return metrics


def check_thresholds(
    metrics: dict[str, Any],
    thresholds: dict[str, Any],
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for name, spec in (thresholds or {}).items():
        if not isinstance(spec, dict):
            spec = {"min": spec}
        actual = metrics.get(name)
        item = {
            "name": name,
            "actual": actual,
            "min": spec.get("min"),
            "max": spec.get("max"),
            "passed": True,
            "reason": "",
        }
        if actual is None:
            if spec.get("optional"):
                item["passed"] = True
                item["reason"] = f"可选指标 {name} 未产出，已跳过"
            else:
                item["passed"] = False
                item["reason"] = f"缺少指标 {name}"
        else:
            value = float(actual)
            if spec.get("min") is not None and value + 1e-12 < float(spec["min"]):
                item["passed"] = False
                item["reason"] = f"{name}={value:.4f} 低于门槛 {float(spec['min']):.4f}"
            if spec.get("max") is not None and value - 1e-12 > float(spec["max"]):
                item["passed"] = False
                item["reason"] = f"{name}={value:.4f} 高于上限 {float(spec['max']):.4f}"
        results.append(item)
    return results
