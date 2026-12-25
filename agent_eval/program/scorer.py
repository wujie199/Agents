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
    component: str = ""
    scenario: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)


def score_case(
    case: CaseSpec,
    turn: TurnResponse,
    *,
    elapsed_sec: float,
    timeout_sec: float,
    max_steps: int = 0,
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
        "timeout": elapsed_sec > timeout_sec,
        "miss": False,
        "tools_used": list(turn.tools_used),
        "artifact_kinds": list(turn.artifact_kinds),
        "drawing": turn.drawing,
        "web_search_hit": turn.web_search_hit,
        "web_search_prefetch": turn.web_search_prefetch,
        "step_count": turn.step_count,
        "prompt_tokens": turn.prompt_tokens,
        "completion_tokens": turn.completion_tokens,
        "tool_calls": list(turn.tool_calls),
        "retrieval_intent": turn.retrieval_intent,
        "retrieval_plan": dict(turn.retrieval_plan or {}),
    }

    if expect.get("http_ok", True) and not turn.ok:
        reasons.append(turn.error or f"HTTP {turn.status_code}")

    if expect.get("nonempty", True) and not text.strip():
        reasons.append("回答为空")

    if elapsed_sec > timeout_sec:
        reasons.append(f"超时 {elapsed_sec:.1f}s > {timeout_sec:.1f}s")

    step_limit = int(expect.get("max_steps") or max_steps or 0)
    if step_limit > 0 and int(turn.step_count or 0) > step_limit:
        reasons.append(f"步数 {turn.step_count} > {step_limit}")

    if "rag_empty" in expect and bool(turn.rag_empty) != bool(expect["rag_empty"]):
        reasons.append(
            f"rag_empty 期望 {bool(expect['rag_empty'])}，实际 {bool(turn.rag_empty)}"
        )
        if bool(expect["rag_empty"]) is False and bool(turn.rag_empty):
            checks["miss"] = True
            reasons.append("检索未命中")

    if "evidence_count_min" in expect:
        minimum = int(expect["evidence_count_min"])
        if turn.evidence_count < minimum:
            reasons.append(f"evidence_count {turn.evidence_count} < {minimum}")
            if turn.evidence_count <= 0:
                checks["miss"] = True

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

    tools_used = [str(item) for item in turn.tools_used]
    artifacts = [str(item) for item in turn.artifact_kinds]
    tools_any = [str(item) for item in (expect.get("tools_any") or [])]
    if tools_any and not any(name in tools_used for name in tools_any):
        reasons.append("未调用工具: " + " / ".join(tools_any))
    tools_all = [str(item) for item in (expect.get("tools_all") or [])]
    missing_tools = [name for name in tools_all if name not in tools_used]
    if missing_tools:
        reasons.append("缺少工具调用: " + " / ".join(missing_tools))
    tools_none = [str(item) for item in (expect.get("tools_none") or [])]
    unexpected_tools = [name for name in tools_none if name in tools_used]
    if unexpected_tools:
        reasons.append("出现不应调用的工具: " + " / ".join(unexpected_tools))

    artifact_any = [str(item) for item in (expect.get("artifact_any") or [])]
    if artifact_any and not any(name in artifacts for name in artifact_any):
        reasons.append("缺少产物: " + " / ".join(artifact_any))
    if "drawing" in expect and bool(turn.drawing) != bool(expect["drawing"]):
        reasons.append(
            f"drawing 期望 {bool(expect['drawing'])}，实际 {bool(turn.drawing)}"
        )
    if "web_search_hit" in expect and bool(turn.web_search_hit) != bool(expect["web_search_hit"]):
        reasons.append(
            f"web_search_hit 期望 {bool(expect['web_search_hit'])}，实际 {bool(turn.web_search_hit)}"
        )
    if "web_search_prefetch" in expect and bool(turn.web_search_prefetch) != bool(
        expect["web_search_prefetch"]
    ):
        reasons.append(
            "web_search_prefetch 期望 "
            f"{bool(expect['web_search_prefetch'])}，实际 {bool(turn.web_search_prefetch)}"
        )

    plan = turn.retrieval_plan if isinstance(turn.retrieval_plan, dict) else {}
    actual_intent = str(turn.retrieval_intent or plan.get("intent") or "").strip()
    if expected_intent := str(expect.get("retrieval_intent") or "").strip():
        checks["retrieval_intent"] = actual_intent
        if actual_intent != expected_intent:
            reasons.append(f"retrieval_intent {actual_intent or '-'} != {expected_intent}")
    if "run_rag" in expect:
        actual_rag = plan.get("run_rag")
        checks["run_rag"] = actual_rag
        if actual_rag is None or bool(actual_rag) != bool(expect["run_rag"]):
            reasons.append(
                f"run_rag 期望 {bool(expect['run_rag'])}，实际 {actual_rag}"
            )
    if "run_skill" in expect:
        actual_skill = plan.get("run_skill")
        checks["run_skill"] = actual_skill
        if actual_skill is None or bool(actual_skill) != bool(expect["run_skill"]):
            reasons.append(
                f"run_skill 期望 {bool(expect['run_skill'])}，实际 {actual_skill}"
            )

    return CaseScore(
        case_id=case.id,
        passed=not reasons,
        blocker=case.blocker,
        reasons=reasons,
        checks=checks,
        component=case.component,
        scenario=case.scenario,
    )


def score_job_case(
    case: CaseSpec,
    *,
    passed: bool,
    reasons: list[str] | None = None,
    checks: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
) -> CaseScore:
    return CaseScore(
        case_id=case.id,
        passed=passed,
        blocker=case.blocker,
        reasons=list(reasons or []),
        checks=dict(checks or {}),
        component=case.component,
        scenario=case.scenario,
        metrics=dict(metrics or {}),
    )
