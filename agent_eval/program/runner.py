"""按测试集逐条调用 Agent，打分并套用门禁。"""

from __future__ import annotations

import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from agent_eval.program.client import ChatApiClient, TurnResponse
from agent_eval.program.gate import evaluate_gate
from agent_eval.program.loader import CaseSpec, GateSpec, SuiteSpec, load_gate, load_suite
from agent_eval.program.paths import RESULTS_DIR
from agent_eval.program.report import write_reports
from agent_eval.program.scorer import score_case


def run_suite(
    *,
    suite_name: str | None = None,
    gate_path: str | None = None,
    base_url: str | None = None,
    run_id: str | None = None,
    api_key: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    gate = load_gate(gate_path)
    suite = load_suite(suite_name or gate.suite)
    resolved_run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    resolved_base = (base_url or gate.base_url).rstrip("/")
    key = api_key if api_key is not None else os.environ.get("CHAT_API_KEY")

    if dry_run:
        return {
            "run_id": resolved_run_id,
            "suite": suite.name,
            "suite_path": str(suite.path),
            "gate_path": str(gate.path),
            "case_count": len(suite.cases),
            "dry_run": True,
            "gate": {"passed": True, "reasons": []},
        }

    client = ChatApiClient(resolved_base, api_key=key, timeout_sec=gate.timeout_sec)
    if gate.require_health:
        health = client.health()
        status = str(health.get("status") or "")
        if status and status not in {"ok", "healthy", "ready"}:
            print(
                f"warning: Chat API health status={status}，继续评测",
                flush=True,
            )

    case_rows: list[dict[str, Any]] = []
    scores = []
    for index, case in enumerate(suite.cases, start=1):
        row, score = _run_case(
            client,
            case,
            gate=gate,
            run_id=resolved_run_id,
            index=index,
        )
        case_rows.append(row)
        scores.append(score)
        mark = "PASS" if score.passed else "FAIL"
        print(
            f"[{index}/{len(suite.cases)}] {mark} {case.id} "
            f"{row['latency_ms']:.0f}ms trace={row['trace_id']}"
            + (f" reason={'; '.join(score.reasons)}" if score.reasons else ""),
            flush=True,
        )

    gate_result = evaluate_gate(scores, gate)
    payload = {
        "run_id": resolved_run_id,
        "suite": suite.name,
        "suite_version": suite.version,
        "suite_path": str(suite.path),
        "gate_path": str(gate.path),
        "base_url": resolved_base,
        "tenant_id": gate.tenant_id,
        "engine": gate.engine,
        "started_at": resolved_run_id,
        "gate": {
            "passed": gate_result.passed,
            "pass_rate": gate_result.pass_rate,
            "passed_count": gate_result.passed_count,
            "total": gate_result.total,
            "min_pass_rate": gate.min_pass_rate,
            "failed_ids": gate_result.failed_ids,
            "failed_blockers": gate_result.failed_blockers,
            "reasons": gate_result.reasons,
        },
        "cases": case_rows,
    }
    paths = write_reports(RESULTS_DIR / resolved_run_id, payload)
    payload["report_paths"] = paths
    print(
        f"gate={'PASS' if gate_result.passed else 'FAIL'} "
        f"{gate_result.passed_count}/{gate_result.total} "
        f"report={paths['report_md']}",
        flush=True,
    )
    return payload


def _run_case(
    client: ChatApiClient,
    case: CaseSpec,
    *,
    gate: GateSpec,
    run_id: str,
    index: int,
) -> tuple[dict[str, Any], Any]:
    user_id = f"ae-{run_id}-{case.id}"[:64]
    session_id = f"ae-{run_id}-{index:02d}-{uuid.uuid4().hex[:6]}"
    timeout_sec = case.timeout_sec or gate.timeout_sec
    turns_out: list[dict[str, Any]] = []
    last_turn = TurnResponse(
        ok=False,
        status_code=0,
        assistant_text="",
        evidence_count=0,
        rag_empty=True,
        history_turns=0,
        session_id=session_id,
        latency_ms=0.0,
        error="未执行",
    )
    last_trace_id = ""
    started = time.perf_counter()

    for turn_index, turn in enumerate(case.turns, start=1):
        trace_id = f"ae-{run_id}-{case.id}-{turn_index}-{uuid.uuid4().hex[:6]}"
        last_trace_id = trace_id
        last_turn = client.chat_turn(
            tenant_id=gate.tenant_id,
            user_id=user_id,
            session_id=session_id,
            message=turn.message,
            engine=gate.engine,
            trace_id=trace_id,
            enable_rag=turn.enable_rag,
            timeout_sec=timeout_sec,
        )
        turns_out.append(
            {
                "index": turn_index,
                "message": turn.message,
                "trace_id": trace_id,
                "ok": last_turn.ok,
                "status_code": last_turn.status_code,
                "rag_empty": last_turn.rag_empty,
                "evidence_count": last_turn.evidence_count,
                "latency_ms": round(last_turn.latency_ms, 1),
                "error": last_turn.error,
                "assistant_preview": _preview(last_turn.assistant_text),
            }
        )
        if not last_turn.ok:
            break

    elapsed_sec = time.perf_counter() - started
    score = score_case(
        case,
        last_turn,
        elapsed_sec=elapsed_sec,
        timeout_sec=timeout_sec * max(1, len(case.turns)),
    )
    if gate.end_session:
        client.end_session(
            tenant_id=gate.tenant_id,
            user_id=user_id,
            session_id=session_id,
            trace_id=last_trace_id or session_id,
        )

    row = {
        "id": case.id,
        "title": case.title,
        "tags": list(case.tags),
        "blocker": case.blocker,
        "passed": score.passed,
        "reasons": score.reasons,
        "checks": score.checks,
        "user_id": user_id,
        "session_id": session_id,
        "trace_id": last_trace_id,
        "latency_ms": round(elapsed_sec * 1000.0, 1),
        "assistant_text": last_turn.assistant_text,
        "assistant_preview": _preview(last_turn.assistant_text),
        "turns": turns_out,
        "inspect_hint": (
            f"python -m tools.langfuse_inspect fetch --trace-id {last_trace_id}"
            if last_trace_id
            else ""
        ),
    }
    return row, score


def _preview(text: str, limit: int = 160) -> str:
    compact = (text or "").replace("\n", " ").strip()
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."
