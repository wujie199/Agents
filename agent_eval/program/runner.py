"""按测试集逐条调用 Agent 或组件评测，打分并套用门禁。"""

from __future__ import annotations

import os
import time
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
from threading import Event, Lock
from typing import Any

from agent_eval.program.adapters import run_component_suite, validate_runner_inputs
from agent_eval.program.client import ChatApiClient, TurnResponse
from agent_eval.program.gate import evaluate_gate, evaluate_release_gate
from agent_eval.program.loader import (
    CaseSpec,
    GateSpec,
    SuiteSpec,
    is_release_target,
    load_gate,
    load_suite,
    merge_suite_gate,
)
from agent_eval.program.metrics import aggregate_chat_metrics, case_chat_metrics
from agent_eval.program.paths import RESULTS_DIR
from agent_eval.program.report import write_reports
from agent_eval.program.scorer import CaseScore, score_case

ProgressFn = Callable[[dict[str, Any]], None]


class EvalCancelled(Exception):
    """评测被界面或调用方主动停止。"""


def _emit(on_event: ProgressFn | None, payload: dict[str, Any]) -> None:
    if on_event is None:
        return
    try:
        on_event(dict(payload))
    except Exception:
        pass


def _check_cancel(cancel_event: Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise EvalCancelled("评测已停止")


def _apply_repeat_override(gate: GateSpec, repeat_override: int | None) -> GateSpec:
    if repeat_override is None:
        return gate
    return replace(gate, repeat=max(1, int(repeat_override)))


def _apply_concurrency_override(
    gate: GateSpec, concurrency_override: int | None
) -> GateSpec:
    if concurrency_override is None:
        return gate
    return replace(gate, concurrency=max(1, int(concurrency_override)))


def _routing_brief(row: dict[str, Any] | None) -> str:
    if not row:
        return ""
    checks = row.get("checks") if isinstance(row.get("checks"), dict) else {}
    plan = row.get("retrieval_plan") if isinstance(row.get("retrieval_plan"), dict) else {}
    intent = str(
        plan.get("intent") or checks.get("intent") or row.get("retrieval_intent") or ""
    ).strip()
    if not intent:
        return ""
    bits = [f"intent={intent}"]
    run_rag = plan["run_rag"] if "run_rag" in plan else checks.get("run_rag")
    if run_rag is True:
        bits.append("RAG=on")
    elif run_rag is False:
        bits.append("RAG=off")
    strategy = plan.get("recall_strategy") or checks.get("recall_strategy")
    if strategy:
        bits.append(f"recall={strategy}")
    grade = str(row.get("rag_grade") or "").strip()
    if grade:
        bits.append(f"grade={grade}")
    return " ".join(bits)


def run_suite(
    *,
    suite_name: str | None = None,
    gate_path: str | None = None,
    base_url: str | None = None,
    run_id: str | None = None,
    api_key: str | None = None,
    dry_run: bool = False,
    on_event: ProgressFn | None = None,
    cancel_event: Event | None = None,
    repeat_override: int | None = None,
    concurrency_override: int | None = None,
) -> dict[str, Any]:
    if suite_name and suite_name.replace("\\", "/") in {
        "release",
        "gates/release",
        "gates/release.yaml",
        "gates/release.yml",
    }:
        gate_path = gate_path or "gates/release.yaml"
        suite_name = None

    gate = _apply_concurrency_override(
        _apply_repeat_override(load_gate(gate_path), repeat_override),
        concurrency_override,
    )
    resolved_run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    resolved_base = (base_url or gate.base_url).rstrip("/")
    key = api_key if api_key is not None else os.environ.get("CHAT_API_KEY")

    if is_release_target(suite_name, gate) and not suite_name:
        return run_selected_suites(
            list(gate.suites),
            gate=gate,
            run_id=resolved_run_id,
            base_url=resolved_base,
            api_key=key,
            dry_run=dry_run,
            batch_name="release",
            on_event=on_event,
            cancel_event=cancel_event,
        )

    suite = load_suite(suite_name or gate.suite or "min10")
    suite_gate = merge_suite_gate(gate, suite)
    return _run_one_suite(
        suite=suite,
        gate=suite_gate,
        run_id=resolved_run_id,
        base_url=resolved_base,
        api_key=key,
        dry_run=dry_run,
        write=True,
        on_event=on_event,
        cancel_event=cancel_event,
    )


def run_selected_suites(
    suite_names: Sequence[str],
    *,
    gate: GateSpec | None = None,
    gate_path: str | None = None,
    run_id: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    dry_run: bool = False,
    batch_name: str = "selected",
    on_event: ProgressFn | None = None,
    cancel_event: Event | None = None,
    repeat_override: int | None = None,
    concurrency_override: int | None = None,
) -> dict[str, Any]:
    resolved_names = [str(item).replace("\\", "/").strip() for item in suite_names if str(item).strip()]
    if not resolved_names:
        raise ValueError("请至少选择一个组件或场景")

    resolved_gate = gate or _apply_concurrency_override(
        _apply_repeat_override(load_gate(gate_path), repeat_override),
        concurrency_override,
    )
    if gate is not None and repeat_override is not None:
        resolved_gate = _apply_repeat_override(gate, repeat_override)
    if gate is not None and concurrency_override is not None:
        resolved_gate = _apply_concurrency_override(resolved_gate, concurrency_override)
    resolved_run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    resolved_base = (base_url or resolved_gate.base_url).rstrip("/")
    key = api_key if api_key is not None else os.environ.get("CHAT_API_KEY")
    suites = [load_suite(name) for name in resolved_names]

    _emit(
        on_event,
        {
            "type": "run_started",
            "run_id": resolved_run_id,
            "suite": batch_name,
            "suite_ids": resolved_names,
            "dry_run": dry_run,
            "message": f"开始评测 {len(suites)} 个套件",
        },
    )

    if dry_run:
        for suite in suites:
            validate_runner_inputs(suite)
            _emit(
                on_event,
                {
                    "type": "suite_validated",
                    "run_id": resolved_run_id,
                    "suite": suite.name,
                    "component": suite.component,
                    "kind": suite.kind,
                    "runner": suite.runner,
                    "case_count": len(suite.cases),
                    "message": f"校验通过 {suite.name} · {len(suite.cases)} 条",
                },
            )
        payload = {
            "run_id": resolved_run_id,
            "suite": batch_name,
            "suite_path": str(resolved_gate.path),
            "gate_path": str(resolved_gate.path),
            "case_count": sum(len(item.cases) for item in suites),
            "suite_ids": resolved_names,
            "suites": [
                {
                    "suite": item.name,
                    "suite_id": resolved_names[index],
                    "component": item.component,
                    "kind": item.kind,
                    "runner": item.runner,
                    "case_count": len(item.cases),
                    "path": str(item.path),
                }
                for index, item in enumerate(suites)
            ],
            "dry_run": True,
            "gate": {"passed": True, "reasons": []},
        }
        _emit(
            on_event,
            {
                "type": "run_finished",
                "run_id": resolved_run_id,
                "payload": payload,
                "message": f"校验完成，共 {payload['case_count']} 条用例",
            },
        )
        return payload

    if any(item.runner == "chat" for item in suites):
        _maybe_health(resolved_gate, resolved_base, key)
        _emit(
            on_event,
            {
                "type": "health_checked",
                "run_id": resolved_run_id,
                "message": f"已检查 Chat API {resolved_base}",
            },
        )

    suite_payloads: list[dict[str, Any]] = []
    all_cases: list[dict[str, Any]] = []
    cancelled = False
    for index, suite in enumerate(suites):
        try:
            _check_cancel(cancel_event)
        except EvalCancelled:
            cancelled = True
            break
        print(f"== suite {suite.name} runner={suite.runner} ==", flush=True)
        _emit(
            on_event,
            {
                "type": "suite_started",
                "run_id": resolved_run_id,
                "suite": suite.name,
                "suite_id": resolved_names[index],
                "component": suite.component,
                "kind": suite.kind,
                "runner": suite.runner,
                "index": index + 1,
                "total": len(suites),
                "message": f"[{index + 1}/{len(suites)}] 开始 {suite.name}（{suite.runner}）",
            },
        )
        try:
            payload = _run_one_suite(
                suite=suite,
                gate=merge_suite_gate(resolved_gate, suite),
                run_id=f"{resolved_run_id}-{suite.name}",
                base_url=resolved_base,
                api_key=key,
                dry_run=False,
                write=False,
                skip_health=True,
                on_event=on_event,
                cancel_event=cancel_event,
            )
        except EvalCancelled:
            cancelled = True
            payload = {
                "run_id": f"{resolved_run_id}-{suite.name}",
                "suite": suite.name,
                "component": suite.component,
                "kind": suite.kind,
                "runner": suite.runner,
                "metrics": {},
                "gate": {
                    "passed": False,
                    "pass_rate": 0.0,
                    "passed_count": 0,
                    "total": 0,
                    "failed_ids": [suite.name],
                    "failed_blockers": [suite.name],
                    "reasons": ["评测已停止"],
                    "thresholds": [],
                },
                "cases": [],
            }
        except Exception as exc:
            payload = {
                "run_id": f"{resolved_run_id}-{suite.name}",
                "suite": suite.name,
                "component": suite.component,
                "kind": suite.kind,
                "runner": suite.runner,
                "metrics": {},
                "gate": {
                    "passed": False,
                    "pass_rate": 0.0,
                    "passed_count": 0,
                    "total": 0,
                    "failed_ids": [suite.name],
                    "failed_blockers": [suite.name],
                    "reasons": [f"套件执行失败: {exc}"],
                    "thresholds": [],
                },
                "cases": [],
            }
            print(f"suite={suite.name} gate=FAIL error={exc}", flush=True)
        payload["suite_id"] = resolved_names[index]
        suite_payloads.append(payload)
        for row in payload.get("cases") or []:
            cloned = dict(row)
            cloned["suite"] = suite.name
            all_cases.append(cloned)
        gate_info = payload.get("gate") or {}
        _emit(
            on_event,
            {
                "type": "suite_finished",
                "run_id": resolved_run_id,
                "suite": suite.name,
                "suite_id": resolved_names[index],
                "payload": payload,
                "passed": bool(gate_info.get("passed")),
                "message": (
                    f"{suite.name} "
                    f"{'通过' if gate_info.get('passed') else '失败'} "
                    f"{gate_info.get('passed_count', 0)}/{gate_info.get('total', 0)}"
                ),
            },
        )
        if cancelled:
            break

    release_gate = evaluate_release_gate(suite_payloads)
    reasons = list(release_gate.reasons)
    if cancelled:
        reasons.append("评测已停止")
    payload = {
        "run_id": resolved_run_id,
        "suite": batch_name,
        "suite_version": "",
        "suite_path": str(resolved_gate.path),
        "gate_path": str(resolved_gate.path),
        "base_url": resolved_base,
        "tenant_id": resolved_gate.tenant_id,
        "engine": resolved_gate.engine,
        "repeat": resolved_gate.repeat,
        "max_steps": resolved_gate.max_steps,
        "started_at": resolved_run_id,
        "suite_ids": resolved_names,
        "cancelled": cancelled,
        "gate": {
            "passed": bool(release_gate.passed and not cancelled),
            "pass_rate": release_gate.pass_rate,
            "passed_count": release_gate.passed_count,
            "total": release_gate.total,
            "min_pass_rate": 1.0,
            "failed_ids": release_gate.failed_ids,
            "failed_blockers": release_gate.failed_blockers,
            "reasons": reasons,
            "metrics": release_gate.metrics,
        },
        "suites": suite_payloads,
        "cases": all_cases,
    }
    paths = write_reports(RESULTS_DIR / resolved_run_id, payload)
    payload["report_paths"] = paths
    print(
        f"gate={'PASS' if payload['gate']['passed'] else 'FAIL'} "
        f"{release_gate.passed_count}/{release_gate.total} "
        f"report={paths['report_md']}",
        flush=True,
    )
    _emit(
        on_event,
        {
            "type": "run_cancelled" if cancelled else "run_finished",
            "run_id": resolved_run_id,
            "payload": payload,
            "message": (
                "评测已停止"
                if cancelled
                else (
                    f"评测结束：{'通过' if payload['gate']['passed'] else '失败'} "
                    f"{release_gate.passed_count}/{release_gate.total}"
                )
            ),
        },
    )
    return payload


def _run_one_suite(
    *,
    suite: SuiteSpec,
    gate: GateSpec,
    run_id: str,
    base_url: str,
    api_key: str | None,
    dry_run: bool,
    write: bool,
    skip_health: bool = False,
    on_event: ProgressFn | None = None,
    cancel_event: Event | None = None,
) -> dict[str, Any]:
    validate_runner_inputs(suite)
    if dry_run:
        payload = {
            "run_id": run_id,
            "suite": suite.name,
            "component": suite.component,
            "kind": suite.kind,
            "runner": suite.runner,
            "suite_path": str(suite.path),
            "gate_path": str(gate.path),
            "case_count": len(suite.cases),
            "dry_run": True,
            "gate": {"passed": True, "reasons": []},
            "thresholds": gate.thresholds,
        }
        _emit(
            on_event,
            {
                "type": "run_finished",
                "run_id": run_id,
                "payload": payload,
                "message": f"校验完成 {suite.name} · {len(suite.cases)} 条",
            },
        )
        return payload

    _check_cancel(cancel_event)
    if suite.runner == "chat":
        if gate.require_health and not skip_health:
            _maybe_health(gate, base_url, api_key)
        case_rows, scores = _run_chat_cases(
            suite,
            gate=gate,
            run_id=run_id,
            base_url=base_url,
            api_key=api_key,
            on_event=on_event,
            cancel_event=cancel_event,
        )
        metrics = aggregate_chat_metrics(suite, case_rows)
    else:
        _emit(
            on_event,
            {
                "type": "suite_running",
                "run_id": run_id,
                "suite": suite.name,
                "runner": suite.runner,
                "message": f"正在运行 {suite.name} 组件评测，完成后回写逐条结果",
            },
        )
        case_rows, scores, metrics = run_component_suite(
            suite,
            run_id=run_id,
            tenant_id=gate.tenant_id,
            concurrency=gate.concurrency,
        )
        _check_cancel(cancel_event)
        for index, score in enumerate(scores, start=1):
            mark = "PASS" if score.passed else "FAIL"
            print(
                f"[{index}/{len(scores)}] {mark} {score.case_id}"
                + (f" reason={'; '.join(score.reasons)}" if score.reasons else ""),
                flush=True,
            )
            row = case_rows[index - 1] if index - 1 < len(case_rows) else {}
            _emit(
                on_event,
                {
                    "type": "case_finished",
                    "run_id": run_id,
                    "suite": suite.name,
                    "case_id": score.case_id,
                    "title": row.get("title") or score.case_id,
                    "passed": score.passed,
                    "index": index,
                    "total": len(scores),
                    "reasons": list(score.reasons),
                    "latency_ms": row.get("latency_ms") or 0,
                    "trace_id": row.get("trace_id") or "",
                    "preview": row.get("assistant_preview") or "",
                    "row": row,
                    "message": (
                        f"[{index}/{len(scores)}] {mark} {score.case_id}"
                        + (f" · {_routing_brief(row)}" if _routing_brief(row) else "")
                        + (f" · {'; '.join(score.reasons)}" if score.reasons else "")
                    ),
                },
            )

    gate_result = evaluate_gate(scores, gate, metrics=metrics)
    payload = {
        "run_id": run_id,
        "suite": suite.name,
        "component": suite.component,
        "kind": suite.kind,
        "runner": suite.runner,
        "suite_version": suite.version,
        "suite_path": str(suite.path),
        "gate_path": str(gate.path),
        "base_url": base_url,
        "tenant_id": gate.tenant_id,
        "engine": gate.engine,
        "repeat": gate.repeat,
        "max_steps": gate.max_steps,
        "started_at": run_id,
        "metrics": metrics,
        "gate": {
            "passed": gate_result.passed,
            "pass_rate": gate_result.pass_rate,
            "passed_count": gate_result.passed_count,
            "total": gate_result.total,
            "min_pass_rate": gate.min_pass_rate,
            "failed_ids": gate_result.failed_ids,
            "failed_blockers": gate_result.failed_blockers,
            "reasons": gate_result.reasons,
            "metrics": gate_result.metrics,
            "thresholds": gate_result.threshold_results,
        },
        "cases": case_rows,
    }
    if write:
        paths = write_reports(RESULTS_DIR / run_id, payload)
        payload["report_paths"] = paths
        print(
            f"gate={'PASS' if gate_result.passed else 'FAIL'} "
            f"{gate_result.passed_count}/{gate_result.total} "
            f"report={paths['report_md']}",
            flush=True,
        )
    else:
        print(
            f"suite={suite.name} gate={'PASS' if gate_result.passed else 'FAIL'} "
            f"{gate_result.passed_count}/{gate_result.total}",
            flush=True,
        )
    return payload


def _maybe_health(gate: GateSpec, base_url: str, api_key: str | None) -> None:
    if not gate.require_health:
        return
    client = ChatApiClient(base_url, api_key=api_key, timeout_sec=gate.timeout_sec)
    health = client.health()
    status = str(health.get("status") or "")
    if status and status not in {"ok", "healthy", "ready"}:
        print(
            f"warning: Chat API health status={status}，继续评测",
            flush=True,
        )


def _run_chat_case_job(
    client: ChatApiClient,
    case: CaseSpec,
    *,
    gate: GateSpec,
    run_id: str,
    index: int,
    total: int,
    suite_name: str,
    on_event: ProgressFn | None,
    cancel_event: Event | None,
    io_lock: Lock,
) -> tuple[int, dict[str, Any], CaseScore]:
    _check_cancel(cancel_event)
    with io_lock:
        _emit(
            on_event,
            {
                "type": "case_started",
                "run_id": run_id,
                "suite": suite_name,
                "case_id": case.id,
                "title": case.title,
                "index": index,
                "total": total,
                "message": f"[{index}/{total}] 正在跑 {case.id} {case.title}",
            },
        )
    repeats = max(1, int(case.repeat or gate.repeat or 1))
    repeat_rows: list[dict[str, Any]] = []
    repeat_scores: list[CaseScore] = []
    for repeat_index in range(1, repeats + 1):
        _check_cancel(cancel_event)
        row, score = _run_case(
            client,
            case,
            gate=gate,
            run_id=f"{run_id}-r{repeat_index}" if repeats > 1 else run_id,
            index=index,
        )
        row["repeat_index"] = repeat_index
        repeat_rows.append(row)
        repeat_scores.append(score)
    row, score = _collapse_repeats(case, repeat_rows, repeat_scores)
    mark = "PASS" if score.passed else "FAIL"
    with io_lock:
        print(
            f"[{index}/{total}] {mark} {case.id} "
            f"{row['latency_ms']:.0f}ms repeats={repeats} trace={row['trace_id']}"
            + (f" reason={'; '.join(score.reasons)}" if score.reasons else ""),
            flush=True,
        )
        _emit(
            on_event,
            {
                "type": "case_finished",
                "run_id": run_id,
                "suite": suite_name,
                "case_id": case.id,
                "title": case.title,
                "passed": score.passed,
                "index": index,
                "total": total,
                "reasons": list(score.reasons),
                "latency_ms": row.get("latency_ms") or 0,
                "trace_id": row.get("trace_id") or "",
                "preview": row.get("assistant_preview") or "",
                "row": row,
                "message": (
                    f"[{index}/{total}] {mark} {case.id} "
                    f"{float(row.get('latency_ms') or 0):.0f}ms"
                    + (f" · {_routing_brief(row)}" if _routing_brief(row) else "")
                    + (f" · {'; '.join(score.reasons)}" if score.reasons else "")
                ),
            },
        )
    return index, row, score


def _run_chat_cases(
    suite: SuiteSpec,
    *,
    gate: GateSpec,
    run_id: str,
    base_url: str,
    api_key: str | None,
    on_event: ProgressFn | None = None,
    cancel_event: Event | None = None,
) -> tuple[list[dict[str, Any]], list[CaseScore]]:
    client = ChatApiClient(base_url, api_key=api_key, timeout_sec=gate.timeout_sec)
    total = len(suite.cases)
    workers = max(1, min(int(gate.concurrency or 1), total or 1))
    io_lock = Lock()
    ordered: list[tuple[dict[str, Any], CaseScore] | None] = [None] * total

    def _store(index: int, row: dict[str, Any], score: CaseScore) -> None:
        ordered[index - 1] = (row, score)

    if workers == 1:
        for index, case in enumerate(suite.cases, start=1):
            _, row, score = _run_chat_case_job(
                client,
                case,
                gate=gate,
                run_id=run_id,
                index=index,
                total=total,
                suite_name=suite.name,
                on_event=on_event,
                cancel_event=cancel_event,
                io_lock=io_lock,
            )
            _store(index, row, score)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    _run_chat_case_job,
                    client,
                    case,
                    gate=gate,
                    run_id=run_id,
                    index=index,
                    total=total,
                    suite_name=suite.name,
                    on_event=on_event,
                    cancel_event=cancel_event,
                    io_lock=io_lock,
                )
                for index, case in enumerate(suite.cases, start=1)
            ]
            try:
                for future in as_completed(futures):
                    _check_cancel(cancel_event)
                    index, row, score = future.result()
                    _store(index, row, score)
            except EvalCancelled:
                for future in futures:
                    future.cancel()
                raise

    case_rows: list[dict[str, Any]] = []
    scores: list[CaseScore] = []
    for item in ordered:
        if item is None:
            raise RuntimeError("并发评测结果不完整")
        row, score = item
        case_rows.append(row)
        scores.append(score)
    return case_rows, scores


def _run_case(
    client: ChatApiClient,
    case: CaseSpec,
    *,
    gate: GateSpec,
    run_id: str,
    index: int,
) -> tuple[dict[str, Any], Any]:
    default_user_id = (case.user_id or f"ae-{run_id}-{case.id}")[:64]
    default_tenant_id = case.tenant_id or gate.tenant_id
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
    last_tenant_id = default_tenant_id
    last_user_id = default_user_id
    sessions: list[tuple[str, str, str]] = []
    started = time.perf_counter()

    for turn_index, turn in enumerate(case.turns, start=1):
        tenant_id = turn.tenant_id or default_tenant_id
        user_id = (turn.user_id or default_user_id)[:64]
        identity = (tenant_id, user_id)
        if sessions and identity != (last_tenant_id, last_user_id):
            session_id = f"ae-{run_id}-{index:02d}-{uuid.uuid4().hex[:6]}"
        last_tenant_id = tenant_id
        last_user_id = user_id
        sessions.append((tenant_id, user_id, session_id))
        trace_id = f"ae-{run_id}-{case.id}-{turn_index}-{uuid.uuid4().hex[:6]}"
        last_trace_id = trace_id
        last_turn = client.chat_turn(
            tenant_id=tenant_id,
            user_id=user_id,
            session_id=session_id,
            message=turn.message,
            engine=gate.engine,
            trace_id=trace_id,
            timeout_sec=timeout_sec,
        )
        turns_out.append(
            {
                "index": turn_index,
                "message": turn.message,
                "tenant_id": tenant_id,
                "user_id": user_id,
                "session_id": session_id,
                "trace_id": trace_id,
                "ok": last_turn.ok,
                "status_code": last_turn.status_code,
                "rag_empty": last_turn.rag_empty,
                "evidence_count": last_turn.evidence_count,
                "tools_used": list(last_turn.tools_used),
                "tool_calls": list(last_turn.tool_calls),
                "artifact_kinds": list(last_turn.artifact_kinds),
                "drawing": last_turn.drawing,
                "web_search_hit": last_turn.web_search_hit,
                "web_search_prefetch": last_turn.web_search_prefetch,
                "step_count": last_turn.step_count,
                "llm_steps": last_turn.llm_steps,
                "tool_steps": last_turn.tool_steps,
                "prompt_tokens": last_turn.prompt_tokens,
                "completion_tokens": last_turn.completion_tokens,
                "model_role": last_turn.model_role,
                "agent_events": list(last_turn.agent_events),
                "latency_ms": round(last_turn.latency_ms, 1),
                "error": last_turn.error,
                "assistant_text": last_turn.assistant_text,
                "assistant_preview": _preview(last_turn.assistant_text),
                "retrieval_intent": last_turn.retrieval_intent,
                "rag_grade": last_turn.rag_grade,
                "retrieval_plan": dict(last_turn.retrieval_plan or {}),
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
        max_steps=gate.max_steps,
    )
    score.metrics = case_chat_metrics(case, score, elapsed_sec=elapsed_sec)
    if gate.end_session:
        ended: set[tuple[str, str, str]] = set()
        for tenant_id, user_id, ended_session in sessions:
            key = (tenant_id, user_id, ended_session)
            if key in ended:
                continue
            ended.add(key)
            client.end_session(
                tenant_id=tenant_id,
                user_id=user_id,
                session_id=ended_session,
                trace_id=last_trace_id or ended_session,
            )

    row = {
        "id": case.id,
        "title": case.title,
        "component": case.component,
        "scenario": case.scenario,
        "tags": list(case.tags),
        "blocker": case.blocker,
        "passed": score.passed,
        "reasons": score.reasons,
        "checks": score.checks,
        "metrics": score.metrics,
        "expect": dict(case.expect),
        "tenant_id": last_tenant_id,
        "user_id": last_user_id,
        "session_id": session_id,
        "trace_id": last_trace_id,
        "latency_ms": round(elapsed_sec * 1000.0, 1),
        "assistant_text": last_turn.assistant_text,
        "assistant_preview": _preview(last_turn.assistant_text),
        "tools_used": list(last_turn.tools_used),
        "tool_calls": list(last_turn.tool_calls),
        "step_count": last_turn.step_count,
        "prompt_tokens": last_turn.prompt_tokens,
        "completion_tokens": last_turn.completion_tokens,
        "model_role": last_turn.model_role,
        "agent_events": list(last_turn.agent_events),
        "retrieval_intent": last_turn.retrieval_intent,
        "rag_grade": last_turn.rag_grade,
        "retrieval_plan": dict(last_turn.retrieval_plan or {}),
        "rag_empty": last_turn.rag_empty,
        "evidence_count": last_turn.evidence_count,
        "turns": turns_out,
        "inspect_hint": (
            f"python -m tools.langfuse_inspect fetch --trace-id {last_trace_id}"
            if last_trace_id
            else ""
        ),
    }
    return row, score


def _collapse_repeats(
    case: CaseSpec,
    rows: list[dict[str, Any]],
    scores: list[CaseScore],
) -> tuple[dict[str, Any], CaseScore]:
    last_row = dict(rows[-1])
    passed_count = sum(1 for item in scores if item.passed)
    total = len(scores) or 1
    reasons: list[str] = []
    for index, score in enumerate(scores, start=1):
        if score.passed:
            continue
        reasons.append(f"第{index}次: " + "; ".join(score.reasons or ["未通过"]))
    collapsed = CaseScore(
        case_id=case.id,
        passed=passed_count == total,
        blocker=case.blocker,
        reasons=reasons,
        checks=dict(scores[-1].checks),
        component=case.component,
        scenario=case.scenario,
        metrics=dict(scores[-1].metrics),
    )
    collapsed.metrics["repeat_pass_rate"] = passed_count / total
    collapsed.metrics["repeat_total"] = float(total)
    last_row["passed"] = collapsed.passed
    last_row["reasons"] = collapsed.reasons
    last_row["metrics"] = collapsed.metrics
    last_row["repeat_pass_rate"] = collapsed.metrics["repeat_pass_rate"]
    last_row["repeats"] = [
        {
            "repeat_index": row.get("repeat_index"),
            "passed": row.get("passed"),
            "reasons": row.get("reasons"),
            "trace_id": row.get("trace_id"),
            "latency_ms": row.get("latency_ms"),
            "assistant_text": row.get("assistant_text"),
            "tool_calls": row.get("tool_calls"),
            "step_count": row.get("step_count"),
        }
        for row in rows
    ]
    last_row["latency_ms"] = round(
        sum(float(row.get("latency_ms") or 0.0) for row in rows) / total,
        1,
    )
    return last_row, collapsed


def _preview(text: str, limit: int = 160) -> str:
    compact = (text or "").replace("\n", " ").strip()
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."
