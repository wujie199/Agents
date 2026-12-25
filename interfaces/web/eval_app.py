#!/usr/bin/env python3
"""Agent 自动化评测 Gradio 界面。

分三阶段：选择测试项、查看测试过程、查看最终结果。

启动（默认端口 7863，避免与对话 UI 7860、RAGAS 评测 7862 冲突）::

    python interfaces/web/eval_app.py
    python interfaces/web/eval_app.py --port 7863
"""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty, Queue
from typing import Any, Iterator

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import gradio as gr

from agent_eval.program.adapters import resolve_repo_path
from agent_eval.program.catalog import list_catalog, resolve_suite_ids
from agent_eval.program.loader import load_suite
from agent_eval.program.paths import RESULTS_DIR
from agent_eval.program.runner import run_selected_suites

DEFAULT_PORT = 7863
DEFAULT_BASE_URL = "http://127.0.0.1:8080"
STAGE_SELECT = 1
STAGE_PROCESS = 2
STAGE_RESULT = 3

_run_lock = threading.Lock()
_cancel_event = threading.Event()
_event_queue: Queue[dict[str, Any]] = Queue()
_worker: threading.Thread | None = None
_session_lock = threading.Lock()

_SKIP_METRICS = {"by_component", "by_kind", "source_report", "ragas_error"}
_JOB_SUFFIXES = ("_component_job", "_job")


def _empty_session() -> dict[str, Any]:
    return {
        "stage": STAGE_SELECT,
        "suite_ids": [],
        "points": [],
        "logs": [],
        "live_rows": [],
        "payload": None,
        "current": "等待开始",
        "current_case_id": "",
        "done": 0,
        "total": 0,
        "status": "就绪。先确认 Chat API 与知识库索引可用。",
        "running": False,
        "cancelled": False,
        "dry_run": False,
        "hint": "",
    }


_session: dict[str, Any] = _empty_session()


def _fmt_metric(value: Any, name: str = "") -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        rate_like = any(
            token in (name or "")
            for token in ("rate", "accuracy", "recall", "precision", "faithfulness", "correctness")
        )
        if rate_like and 0.0 <= value <= 1.0:
            return f"{value:.2%}"
        return f"{value:.4f}"
    return str(value)


def _fmt_rate(value: Any) -> str:
    try:
        return f"{float(value):.0%}"
    except (TypeError, ValueError):
        return "—"


def _yes_no(value: Any) -> str:
    if value is True:
        return "是"
    if value is False:
        return "否"
    return "—"


def _compact_json(value: Any) -> str:
    if value in (None, "", [], {}):
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False)
    except TypeError:
        return str(value)


def _is_job_id(case_id: str) -> bool:
    text = str(case_id or "")
    return text.endswith(_JOB_SUFFIXES)


def _case_rows(payload: dict[str, Any] | None, live_rows: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    rows_src = list(live_rows or [])
    if payload and not payload.get("dry_run"):
        rows_src = list(payload.get("cases") or rows_src)
    return rows_src


def extract_routing(row: dict[str, Any], turn: dict[str, Any] | None = None) -> dict[str, Any]:
    source = turn or row
    plan = source.get("retrieval_plan") if isinstance(source.get("retrieval_plan"), dict) else {}
    if not plan and isinstance(row.get("retrieval_plan"), dict):
        plan = row.get("retrieval_plan") or {}
    checks = row.get("checks") if isinstance(row.get("checks"), dict) else {}
    intent = str(
        plan.get("intent")
        or source.get("retrieval_intent")
        or checks.get("intent")
        or row.get("retrieval_intent")
        or ""
    ).strip()
    run_rag = plan["run_rag"] if "run_rag" in plan else checks.get("run_rag")
    session_search = (
        plan["run_session_search"] if "run_session_search" in plan else checks.get("run_session_search")
    )
    strategy = plan.get("recall_strategy") or checks.get("recall_strategy") or ""
    scope = plan.get("recall_scope") or checks.get("recall_scope") or ""
    origin = plan.get("intent_source") or checks.get("intent_source") or ""
    model_intent = str(checks.get("model_intent") or "").strip()
    model_confidence = checks.get("model_confidence")
    skip_rag = plan.get("skip_rag_reason") or checks.get("skip_rag_reason") or ""
    rag_grade = str(source.get("rag_grade") or row.get("rag_grade") or "").strip()
    rag_empty = source.get("rag_empty") if "rag_empty" in source else row.get("rag_empty")
    evidence_count = source.get("evidence_count") if "evidence_count" in source else row.get("evidence_count")
    rag_result_bits: list[str] = []
    if rag_grade:
        rag_result_bits.append(rag_grade)
    if rag_empty is True:
        rag_result_bits.append("空检索")
    elif rag_empty is False:
        rag_result_bits.append(f"命中{int(evidence_count or 0)}")
    elif skip_rag:
        rag_result_bits.append(str(skip_rag))
    query = str(
        (turn or {}).get("message")
        or checks.get("query")
        or row.get("title")
        or ""
    ).strip()
    return {
        "query": query,
        "intent": intent,
        "intent_source": str(origin or ""),
        "model_intent": model_intent,
        "model_confidence": model_confidence,
        "run_rag": run_rag,
        "run_session_search": session_search,
        "recall_strategy": str(strategy or ""),
        "recall_scope": str(scope or ""),
        "rag_result": " / ".join(rag_result_bits),
        "has_routing": bool(intent or run_rag is not None or strategy),
    }


def routing_brief(row: dict[str, Any], turn: dict[str, Any] | None = None) -> str:
    info = extract_routing(row, turn)
    if not info["has_routing"]:
        return ""
    bits = [info["intent"] or "—"]
    bits.append(f"RAG{_yes_no(info['run_rag'])}")
    if info["recall_strategy"]:
        bits.append(str(info["recall_strategy"]))
    if info.get("model_intent"):
        conf = info.get("model_confidence")
        conf_text = f"{float(conf):.2f}" if isinstance(conf, (int, float)) else ""
        bits.append(f"模型{info['model_intent']}" + (f"@{conf_text}" if conf_text else ""))
    if info["rag_result"]:
        bits.append(str(info["rag_result"]))
    return " · ".join(bits)


def catalog_choices() -> tuple[list[str], list[str]]:
    catalog = list_catalog()
    return (
        [item.label for item in catalog["components"]],
        [item.label for item in catalog["scenarios"]],
    )


def catalog_markdown() -> str:
    catalog = list_catalog()
    lines = ["勾选后点击开始，进入测试过程。组件评测走本地 runner，场景评测走 Chat API。", ""]
    lines.append("**组件**")
    for item in catalog["components"]:
        lines.append(
            f"- {item.label} · {item.case_count} 条 · `{item.runner}`"
            + (f" · {item.description}" if item.description else "")
        )
    lines.append("")
    lines.append("**场景**")
    for item in catalog["scenarios"]:
        lines.append(
            f"- {item.label} · 主责 `{item.component or '-'}` · {item.case_count} 条"
            + (f" · {item.description}" if item.description else "")
        )
    return "\n".join(lines)


def _query_from_turns(turns: Any) -> str:
    messages: list[str] = []
    for turn in turns or []:
        if isinstance(turn, dict):
            text = str(turn.get("message") or "").strip()
        else:
            text = str(getattr(turn, "message", "") or "").strip()
        if text:
            messages.append(text)
    return " / ".join(messages)


def list_selected_points(suite_ids: list[str] | None) -> list[dict[str, Any]]:
    points: list[dict[str, Any]] = []
    for suite_id in suite_ids or []:
        suite = load_suite(suite_id)
        if suite.runner == "routing":
            cfg = suite.runner_config or {}
            fixture = resolve_repo_path(
                str(cfg.get("fixture") or "agent_eval/datasets/golden/routing/routing_golden.yml")
            )
            payload = yaml.safe_load(fixture.read_text(encoding="utf-8")) or {}
            for scenario in payload.get("scenarios") or []:
                if not isinstance(scenario, dict):
                    continue
                case_id = str(scenario.get("id") or "").strip()
                query = str(scenario.get("query") or "").strip()
                if not case_id:
                    continue
                expect = {
                    key: scenario[key]
                    for key in scenario
                    if str(key).startswith("expect_")
                }
                points.append(
                    {
                        "suite": suite.name,
                        "suite_id": suite_id,
                        "id": case_id,
                        "title": query or case_id,
                        "query": query,
                        "expect": expect,
                        "turns": [{"message": query}] if query else [],
                    }
                )
            if "clarify_queries" in cfg:
                extra_clarify = list(cfg.get("clarify_queries") or [])
            else:
                extra_clarify = ["帮我查一下", "查一下"]
            for index, query in enumerate(extra_clarify, start=1):
                text = str(query or "").strip()
                points.append(
                    {
                        "suite": suite.name,
                        "suite_id": suite_id,
                        "id": f"clarify_extra_{index:02d}",
                        "title": text,
                        "query": text,
                        "expect": {"expect_intent": "clarify", "expect_rag": False},
                        "turns": [{"message": text}] if text else [],
                    }
                )
            continue
        for case in suite.cases:
            query = _query_from_turns(case.turns)
            points.append(
                {
                    "suite": suite.name,
                    "suite_id": suite_id,
                    "id": case.id,
                    "title": case.title or case.id,
                    "query": query,
                    "expect": dict(case.expect),
                    "turns": [{"message": turn.message} for turn in case.turns],
                    "placeholder": suite.runner in {"rag_eval", "memory_eval"},
                }
            )
    return points


def merge_points_with_results(
    points: list[dict[str, Any]] | None,
    live_rows: list[dict[str, Any]] | None = None,
    payload: dict[str, Any] | None = None,
    *,
    current_case_id: str = "",
    running: bool = False,
    cancelled: bool = False,
    finished: bool = False,
) -> list[dict[str, Any]]:
    planned = list(points or [])
    rows = _case_rows(payload, live_rows)
    by_id = {
        str(row.get("id") or row.get("case_id") or ""): row
        for row in rows
        if str(row.get("id") or row.get("case_id") or "")
    }
    suite_has_detail: dict[str, bool] = {}
    for row in rows:
        suite_name = str(row.get("suite") or "")
        case_id = str(row.get("id") or row.get("case_id") or "")
        if suite_name and case_id and not _is_job_id(case_id):
            suite_has_detail[suite_name] = True

    merged: list[dict[str, Any]] = []
    used: set[str] = set()
    for point in planned:
        case_id = str(point.get("id") or "")
        suite_name = str(point.get("suite") or "")
        if point.get("placeholder") and suite_has_detail.get(suite_name):
            continue
        row = by_id.get(case_id) or {}
        if row:
            used.add(case_id)
            status = "通过" if row.get("passed") else "失败"
        elif running and current_case_id and current_case_id == case_id:
            status = "进行中"
        elif cancelled:
            status = "已停止"
        elif finished and (payload or {}).get("dry_run"):
            status = "已校验"
        elif finished:
            status = "未执行"
        else:
            status = "待跑"
        merged.append({**point, "row": row, "status": status})

    planned_ids = {str(item.get("id") or "") for item in planned}
    for row in rows:
        case_id = str(row.get("id") or row.get("case_id") or "")
        if not case_id or case_id in used or case_id in planned_ids:
            continue
        if _is_job_id(case_id):
            continue
        used.add(case_id)
        query = extract_routing(row).get("query") or _query_from_turns(row.get("turns")) or row.get("title") or ""
        merged.append(
            {
                "suite": row.get("suite") or "",
                "suite_id": "",
                "id": case_id,
                "title": row.get("title") or case_id,
                "query": query,
                "expect": dict(row.get("expect") or {}),
                "turns": list(row.get("turns") or []),
                "row": row,
                "status": "通过" if row.get("passed") else "失败",
            }
        )
    return merged


def list_eval_runs() -> list[str]:
    if not RESULTS_DIR.is_dir():
        return []
    runs = [
        path.name
        for path in sorted(RESULTS_DIR.iterdir(), key=lambda item: item.stat().st_mtime, reverse=True)
        if path.is_dir() and (path / "report.json").is_file()
    ]
    return runs


def load_report(run_id: str) -> dict[str, Any] | None:
    path = RESULTS_DIR / run_id / "report.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def stage_header(stage: int) -> str:
    labels = [(STAGE_SELECT, "选择"), (STAGE_PROCESS, "过程"), (STAGE_RESULT, "结果")]
    parts = []
    for index, name in labels:
        text = f"{index} {name}"
        parts.append(f"**{text}**" if index == stage else text)
    return "当前阶段：" + " · ".join(parts)


def render_progress(logs: list[str], current: str, done: int, total: int) -> str:
    ratio = f"{done}/{total}" if total else "0/0"
    lines = [
        f"**当前**: {current or '等待开始'}",
        f"**进度**: {ratio}",
        "",
        "```",
        *(logs or ["尚未开始"]),
        "```",
    ]
    return "\n".join(lines)


def render_verdict(payload: dict[str, Any] | None) -> str:
    if not payload:
        return "尚未产生结果。"
    if payload.get("dry_run"):
        return (
            f"**校验通过** · run_id=`{payload.get('run_id', '')}` · "
            f"{len(payload.get('suites') or [])} 个套件 · "
            f"{payload.get('case_count', 0)} 条用例"
        )
    gate = payload.get("gate") or {}
    passed = bool(gate.get("passed"))
    mark = "通过" if passed else "失败"
    extra = " · 已停止" if payload.get("cancelled") else ""
    lines = [
        f"## 结论：{mark}{extra}",
        "",
        f"- run_id: `{payload.get('run_id', '')}`",
        f"- 套件通过: {gate.get('passed_count', 0)}/{gate.get('total', 0)}"
        f"（{_fmt_rate(gate.get('pass_rate'))}）",
        f"- 报告: `{(payload.get('report_paths') or {}).get('report_md') or '-'}`",
    ]
    reasons = gate.get("reasons") or []
    if reasons:
        lines.append("")
        lines.append("**门禁原因**")
        for reason in reasons:
            lines.append(f"- {reason}")
    return "\n".join(lines)


def suite_table(payload: dict[str, Any] | None) -> list[list[Any]]:
    if not payload:
        return []
    rows: list[list[Any]] = []
    if payload.get("dry_run"):
        for item in payload.get("suites") or []:
            rows.append(
                [
                    item.get("suite_id") or item.get("suite") or "",
                    item.get("component") or "-",
                    item.get("kind") or "-",
                    item.get("runner") or "-",
                    "已校验",
                    f"{item.get('case_count', 0)} 条",
                ]
            )
        return rows
    suites = payload.get("suites") or []
    if not suites and payload.get("suite"):
        suites = [payload]
    for item in suites:
        gate = item.get("gate") or {}
        rows.append(
            [
                item.get("suite_id") or item.get("suite") or "",
                item.get("component") or "-",
                item.get("kind") or "-",
                item.get("runner") or "-",
                "通过" if gate.get("passed") else "失败",
                f"{gate.get('passed_count', 0)}/{gate.get('total', 0)}",
            ]
        )
    return rows


def render_metrics(payload: dict[str, Any] | None) -> str:
    if not payload:
        return "跑完后在这里显示各项指标和门槛。"
    if payload.get("dry_run"):
        return "校验模式不产出指标。点击开始后会按套件展示通过率、门槛和分项指标。"

    blocks: list[str] = []
    suites = payload.get("suites") or ([payload] if payload.get("metrics") else [])
    for item in suites:
        title = item.get("suite_id") or item.get("suite") or "套件"
        gate = item.get("gate") or {}
        metrics = item.get("metrics") or gate.get("metrics") or {}
        lines = [f"### `{title}`", ""]
        if metrics:
            lines.append("| 指标 | 数值 |")
            lines.append("|---|---|")
            for name, value in metrics.items():
                if name in _SKIP_METRICS:
                    continue
                lines.append(f"| `{name}` | {_fmt_metric(value, name)} |")
            by_component = metrics.get("by_component") or {}
            if by_component:
                lines.append("")
                lines.append("按组件通过率：")
                for name, bucket in by_component.items():
                    lines.append(
                        f"- `{name}`: {bucket.get('passed', 0)}/{bucket.get('total', 0)}"
                        f"（{_fmt_rate(bucket.get('pass_rate'))}）"
                    )
        thresholds = gate.get("thresholds") or []
        if thresholds:
            lines.extend(["", "| 门槛 | 实际 | 要求 | 结论 |", "|---|---|---|---|"])
            for row in thresholds:
                bound = []
                if row.get("min") is not None:
                    bound.append(f">= {row['min']}")
                if row.get("max") is not None:
                    bound.append(f"<= {row['max']}")
                actual = row.get("actual")
                actual_text = "—" if actual is None else _fmt_metric(actual, str(row.get("name") or ""))
                lines.append(
                    f"| `{row.get('name')}` | {actual_text} | {' '.join(bound) or '—'} | "
                    f"{'通过' if row.get('passed') else '失败'} |"
                )
        if metrics.get("ragas_error"):
            lines.append("")
            lines.append(f"- RAGAS: {metrics['ragas_error']}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) if blocks else "本次运行没有指标。"


def case_table(payload: dict[str, Any] | None, live_rows: list[dict[str, Any]] | None = None) -> list[list[Any]]:
    table: list[list[Any]] = []
    for row in _case_rows(payload, live_rows):
        table.append(
            [
                row.get("suite") or "",
                row.get("id") or row.get("case_id") or "",
                row.get("title") or "",
                "PASS" if row.get("passed") else "FAIL",
                f"{float(row.get('latency_ms') or 0):.0f}",
                "; ".join(row.get("reasons") or []),
                row.get("trace_id") or "",
                (row.get("assistant_preview") or row.get("preview") or "")[:80],
                routing_brief(row),
            ]
        )
    return table


def process_point_table(session: dict[str, Any] | None = None) -> list[list[Any]]:
    data = session or _session
    finished = bool(data.get("payload")) and not data.get("running")
    merged = merge_points_with_results(
        data.get("points") or [],
        data.get("live_rows") or [],
        data.get("payload"),
        current_case_id=str(data.get("current_case_id") or ""),
        running=bool(data.get("running")),
        cancelled=bool(data.get("cancelled") or (data.get("payload") or {}).get("cancelled")),
        finished=finished,
    )
    table: list[list[Any]] = []
    for item in merged:
        row = item.get("row") or {}
        table.append(
            [
                item.get("suite") or "",
                item.get("id") or "",
                item.get("title") or "",
                item.get("query") or "",
                item.get("status") or "",
                f"{float(row.get('latency_ms') or 0):.0f}" if row else "—",
                "; ".join(row.get("reasons") or []),
                routing_brief(row) if row else "",
                str(row.get("assistant_preview") or row.get("preview") or ""),
            ]
        )
    return table


def live_detail_markdown(session: dict[str, Any] | None = None) -> str:
    data = session or _session
    rows = list(data.get("live_rows") or [])
    current_id = str(data.get("current_case_id") or "")
    target = None
    if current_id:
        target = next((row for row in reversed(rows) if str(row.get("id") or "") == current_id), None)
    if target is None and rows:
        target = rows[-1]
    if not target:
        points = data.get("points") or []
        if not points:
            return "开始评测后，这里显示当前测试点、路由和回答摘要。"
        first = points[0]
        return (
            f"**待跑测试点**: {len(points)} 个\n\n"
            f"- 首条: `{first.get('id')}` {first.get('title') or ''}\n"
            f"- 问题: {first.get('query') or '—'}"
        )
    lines = [
        f"### `{target.get('id')}` {target.get('title') or ''}".rstrip(),
        "",
        f"- 套件: `{target.get('suite') or '-'}`",
        f"- 结果: {'通过' if target.get('passed') else '失败'}",
        f"- 耗时: {float(target.get('latency_ms') or 0):.0f} ms",
    ]
    query = extract_routing(target).get("query") or _query_from_turns(target.get("turns"))
    if query:
        lines.append(f"- 问题: {query}")
    brief = routing_brief(target)
    if brief:
        lines.append(f"- 路由: {brief}")
    if target.get("reasons"):
        lines.append("- 原因: " + "; ".join(target.get("reasons") or []))
    preview = str(target.get("assistant_text") or target.get("assistant_preview") or "").strip()
    if preview:
        lines.append(f"- 回答: {preview}")
    return "\n".join(lines)


def routing_table(payload: dict[str, Any] | None, live_rows: list[dict[str, Any]] | None = None) -> list[list[Any]]:
    table: list[list[Any]] = []
    for row in _case_rows(payload, live_rows):
        turns = [item for item in (row.get("turns") or []) if isinstance(item, dict)]
        sources: list[tuple[dict[str, Any] | None, dict[str, Any]]] = (
            [(turn, row) for turn in turns] if turns else [(None, row)]
        )
        for turn, case_row in sources:
            info = extract_routing(case_row, turn)
            if not info["has_routing"]:
                continue
            case_id = str(case_row.get("id") or case_row.get("case_id") or "")
            if turn and turn.get("index"):
                case_id = f"{case_id}#{turn.get('index')}"
            table.append(
                [
                    case_row.get("suite") or "",
                    case_id,
                    info["query"] or case_row.get("title") or "",
                    info["intent"] or "—",
                    info["intent_source"] or "—",
                    _yes_no(info["run_rag"]),
                    _yes_no(info["run_session_search"]),
                    info["recall_strategy"] or "—",
                    info["recall_scope"] or "—",
                    info["rag_result"] or "—",
                    "PASS" if case_row.get("passed") else "FAIL",
                    info.get("model_intent") or "—",
                    (
                        f"{float(info['model_confidence']):.2f}"
                        if isinstance(info.get("model_confidence"), (int, float))
                        else "—"
                    ),
                ]
            )
    return table


def full_case_table(
    payload: dict[str, Any] | None,
    live_rows: list[dict[str, Any]] | None = None,
    points: list[dict[str, Any]] | None = None,
    *,
    cancelled: bool = False,
) -> list[list[Any]]:
    merged = merge_points_with_results(
        points or [],
        live_rows,
        payload,
        cancelled=cancelled or bool((payload or {}).get("cancelled")),
        finished=bool(payload),
    )
    table: list[list[Any]] = []
    for item in merged:
        row = item.get("row") or {}
        tools = row.get("tools_used") or []
        token_text = ""
        if row.get("prompt_tokens") or row.get("completion_tokens"):
            token_text = f"{int(row.get('prompt_tokens') or 0)}/{int(row.get('completion_tokens') or 0)}"
        table.append(
            [
                item.get("suite") or "",
                item.get("id") or "",
                item.get("title") or "",
                item.get("query") or "",
                item.get("status") or "",
                f"{float(row.get('latency_ms') or 0):.0f}" if row else "—",
                "; ".join(row.get("reasons") or []),
                _compact_json(item.get("expect") or row.get("expect") or {}),
                _compact_json(row.get("checks") or {}),
                ", ".join(str(name) for name in tools) if tools else "",
                token_text,
                row.get("trace_id") or "",
                routing_brief(row) if row else "",
                str(row.get("assistant_text") or row.get("assistant_preview") or row.get("preview") or ""),
            ]
        )
    return table


def render_case_details(
    payload: dict[str, Any] | None,
    live_rows: list[dict[str, Any]] | None = None,
    points: list[dict[str, Any]] | None = None,
    *,
    cancelled: bool = False,
) -> str:
    merged = merge_points_with_results(
        points or [],
        live_rows,
        payload,
        cancelled=cancelled or bool((payload or {}).get("cancelled")),
        finished=bool(payload),
    )
    if not merged:
        return "跑完后在这里显示当前勾选项的全部测试点和完整信息。"
    lines = [f"共 {len(merged)} 个测试点", ""]
    for item in merged:
        row = item.get("row") or {}
        lines.append(f"### `{item.get('id')}` {item.get('title') or ''}".rstrip())
        lines.append(f"- 套件: `{item.get('suite') or '-'}`")
        lines.append(f"- 状态: {item.get('status') or '-'}")
        if item.get("query"):
            lines.append(f"- 问题: {item.get('query')}")
        expect = item.get("expect") or row.get("expect")
        if expect:
            lines.append(f"- 期望: `{_compact_json(expect)}`")
        if row.get("checks"):
            lines.append(f"- 检查项: `{_compact_json(row.get('checks'))}`")
        if row.get("reasons"):
            lines.append("- 原因: " + "; ".join(row.get("reasons") or []))
        if row:
            lines.append(f"- 耗时: {float(row.get('latency_ms') or 0):.0f} ms")
        if row.get("trace_id"):
            lines.append(f"- trace_id: `{row.get('trace_id')}`")
            lines.append(
                f"- 查 Trace: `python -m tools.langfuse_inspect fetch --trace-id {row.get('trace_id')}`"
            )
        if row.get("tools_used"):
            lines.append("- 工具: " + ", ".join(str(name) for name in row.get("tools_used") or []))
        if row.get("prompt_tokens") or row.get("completion_tokens"):
            lines.append(
                f"- token: prompt={row.get('prompt_tokens') or 0} "
                f"completion={row.get('completion_tokens') or 0}"
            )
        brief = routing_brief(row) if row else ""
        if brief:
            lines.append(f"- 路由结果: {brief}")
        answer = str(row.get("assistant_text") or row.get("assistant_preview") or "").strip()
        if answer:
            lines.append(f"- 完整回答: {answer}")
        turns = [turn for turn in (row.get("turns") or item.get("turns") or []) if isinstance(turn, dict)]
        if len(turns) > 1:
            for turn in turns:
                turn_brief = routing_brief(row, turn)
                lines.append(
                    f"- 第{turn.get('index') or '?'}轮 `{turn.get('message') or ''}`"
                    + (f" · {turn_brief}" if turn_brief else "")
                )
        lines.append("")
    return "\n".join(lines)


def render_failures(payload: dict[str, Any] | None, live_rows: list[dict[str, Any]] | None = None) -> str:
    rows = list(live_rows or [])
    if payload and payload.get("cases"):
        rows = list(payload.get("cases") or [])
    failed = [row for row in rows if not row.get("passed") and not _is_job_id(str(row.get("id") or ""))]
    if not failed:
        failed = [row for row in rows if not row.get("passed")]
    if not failed:
        if payload and not payload.get("dry_run"):
            return "本次没有失败用例。"
        return "失败用例会显示在这里。"
    lines = [f"共 {len(failed)} 条失败", ""]
    for row in failed:
        lines.append(f"### `{row.get('id') or row.get('case_id')}` {row.get('title') or ''}".rstrip())
        if row.get("suite"):
            lines.append(f"- 套件: `{row.get('suite')}`")
        if row.get("reasons"):
            lines.append("- 原因: " + "; ".join(row.get("reasons") or []))
        if row.get("trace_id"):
            lines.append(f"- trace_id: `{row.get('trace_id')}`")
            lines.append(
                f"- 查 Trace: `python -m tools.langfuse_inspect fetch --trace-id {row.get('trace_id')}`"
            )
        answer = str(row.get("assistant_text") or row.get("assistant_preview") or row.get("preview") or "").strip()
        if answer:
            lines.append(f"- 完整回答: {answer}")
        brief = routing_brief(row)
        if brief:
            lines.append(f"- 路由结果: {brief}")
        lines.append("")
    return "\n".join(lines)


def _session_copy() -> dict[str, Any]:
    with _session_lock:
        copied = dict(_session)
        copied["logs"] = list(_session.get("logs") or [])
        copied["live_rows"] = list(_session.get("live_rows") or [])
        copied["points"] = list(_session.get("points") or [])
        copied["suite_ids"] = list(_session.get("suite_ids") or [])
        return copied


def _update_session(**kwargs: Any) -> dict[str, Any]:
    with _session_lock:
        _session.update(kwargs)
        copied = dict(_session)
        copied["logs"] = list(_session.get("logs") or [])
        copied["live_rows"] = list(_session.get("live_rows") or [])
        copied["points"] = list(_session.get("points") or [])
        copied["suite_ids"] = list(_session.get("suite_ids") or [])
        return copied


def render_ui(session: dict[str, Any] | None = None) -> tuple[Any, ...]:
    data = session or _session_copy()
    stage = int(data.get("stage") or STAGE_SELECT)
    payload = data.get("payload")
    live_rows = list(data.get("live_rows") or [])
    hint = str(data.get("hint") or "")
    status = str(data.get("status") or "")
    if hint:
        status = f"{status}\n\n{hint}" if status else hint
    result_ready = bool(payload) and not data.get("running")
    verdict = render_verdict(payload) if payload else (
        "评测仍在进行，完成后会显示最终结果。" if data.get("running") else "尚未产生结果。"
    )
    return (
        stage_header(stage),
        gr.update(visible=stage == STAGE_SELECT),
        gr.update(visible=stage == STAGE_PROCESS),
        gr.update(visible=stage == STAGE_RESULT),
        status,
        status,
        hint or status,
        render_progress(
            list(data.get("logs") or []),
            str(data.get("current") or "等待开始"),
            int(data.get("done") or 0),
            int(data.get("total") or 0),
        ),
        process_point_table(data),
        case_table(payload, live_rows) if (payload or live_rows) else [],
        routing_table(payload, live_rows) if (payload or live_rows) else [],
        live_detail_markdown(data),
        verdict,
        suite_table(payload) if payload else [],
        render_metrics(payload) if result_ready or payload else "跑完后在这里显示各项指标和门槛。",
        full_case_table(payload, live_rows, data.get("points") or [], cancelled=bool(data.get("cancelled"))),
        routing_table(payload, live_rows),
        render_case_details(payload, live_rows, data.get("points") or [], cancelled=bool(data.get("cancelled"))),
        render_failures(payload, live_rows),
    )


def request_stop() -> tuple[Any, ...]:
    _cancel_event.set()
    session = _update_session(
        hint="已请求停止。当前用例或组件评测结束后会停下。",
        status="已请求停止。当前用例或组件评测结束后会停下。",
    )
    return render_ui(session)


def go_prev_stage() -> tuple[Any, ...]:
    session = _session_copy()
    stage = int(session.get("stage") or STAGE_SELECT)
    hint = ""
    if stage <= STAGE_SELECT:
        hint = "当前已是第一阶段。"
        stage = STAGE_SELECT
    else:
        stage -= 1
    session = _update_session(stage=stage, hint=hint)
    return render_ui(session)


def go_next_stage() -> tuple[Any, ...]:
    session = _session_copy()
    stage = int(session.get("stage") or STAGE_SELECT)
    hint = ""
    if stage == STAGE_SELECT:
        if session.get("running") or session.get("payload") or session.get("logs"):
            stage = STAGE_PROCESS
        else:
            hint = "请先勾选测试项并点击开始或仅校验。"
    elif stage == STAGE_PROCESS:
        if session.get("running"):
            hint = "评测仍在进行，完成后会进入结果阶段。"
        elif not session.get("payload"):
            hint = "还没有评测结果，请先开始评测。"
        else:
            stage = STAGE_RESULT
    else:
        hint = "当前已是结果阶段。可回到过程，或直接回到选择。"
    session = _update_session(stage=stage, hint=hint)
    return render_ui(session)


def go_select_stage() -> tuple[Any, ...]:
    session = _update_session(stage=STAGE_SELECT, hint="")
    return render_ui(session)


def start_evaluation(
    component_labels: list[str],
    scenario_labels: list[str],
    base_url: str,
    quick_mode: bool,
    dry_run: bool,
) -> Iterator[tuple[Any, ...]]:
    global _worker
    try:
        suite_ids = resolve_suite_ids(component_labels, scenario_labels)
    except ValueError as exc:
        yield render_ui(_update_session(stage=STAGE_SELECT, status=f"❌ {exc}", hint=""))
        return
    if not suite_ids:
        yield render_ui(
            _update_session(stage=STAGE_SELECT, status="❌ 请至少勾选一个组件或场景。", hint="")
        )
        return
    if not _run_lock.acquire(blocking=False):
        yield render_ui(
            _update_session(status="⚠️ 已有评测在运行，请等待完成或先停止。", hint="")
        )
        return

    _cancel_event.clear()
    while True:
        try:
            _event_queue.get_nowait()
        except Empty:
            break

    run_id = datetime.now(timezone.utc).strftime("web-%Y%m%d-%H%M%S")
    points = list_selected_points(suite_ids)
    logs: list[str] = []
    live_rows: list[dict[str, Any]] = []
    payload: dict[str, Any] | None = None
    current = "准备启动"
    current_case_id = ""
    done = 0
    total = len(points)
    status = f"正在启动 `{run_id}` …"
    error_text = ""
    cancelled = False

    def _on_event(event: dict[str, Any]) -> None:
        _event_queue.put(event)

    def _worker_main() -> None:
        nonlocal error_text
        try:
            run_selected_suites(
                suite_ids,
                run_id=run_id,
                base_url=(base_url or DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL,
                dry_run=bool(dry_run),
                batch_name="selected",
                on_event=_on_event,
                cancel_event=_cancel_event,
                repeat_override=1 if quick_mode else None,
            )
        except Exception as exc:
            error_text = f"{type(exc).__name__}: {exc}"
            _event_queue.put(
                {
                    "type": "run_failed",
                    "message": f"评测失败: {error_text}",
                    "error": error_text,
                }
            )

    _update_session(
        stage=STAGE_PROCESS,
        suite_ids=suite_ids,
        points=points,
        logs=logs,
        live_rows=live_rows,
        payload=None,
        current=current,
        current_case_id="",
        done=0,
        total=total,
        status=status,
        running=True,
        cancelled=False,
        dry_run=bool(dry_run),
        hint="",
    )
    _worker = threading.Thread(target=_worker_main, name="agent-eval-web", daemon=True)
    _worker.start()
    yield render_ui()

    try:
        while _worker.is_alive() or not _event_queue.empty():
            drained = False
            while True:
                try:
                    event = _event_queue.get_nowait()
                except Empty:
                    break
                drained = True
                message = str(event.get("message") or event.get("type") or "")
                if message:
                    logs.append(message)
                event_type = event.get("type")
                if event_type == "run_started":
                    current = "评测已开始"
                    status = f"运行中 · `{run_id}` · {len(suite_ids)} 个套件"
                elif event_type == "suite_started":
                    current = str(event.get("message") or event.get("suite") or "")
                elif event_type == "case_started":
                    current = str(event.get("message") or "")
                    current_case_id = str(event.get("case_id") or "")
                    total = max(total, int(event.get("total") or 0), len(points))
                elif event_type == "case_finished":
                    done = max(done, len(live_rows) + 1)
                    current = str(event.get("message") or "")
                    current_case_id = str(event.get("case_id") or current_case_id)
                    row = dict(event.get("row") or {})
                    row.setdefault("id", event.get("case_id"))
                    row.setdefault("title", event.get("title"))
                    row.setdefault("passed", event.get("passed"))
                    row.setdefault("reasons", event.get("reasons") or [])
                    row.setdefault("latency_ms", event.get("latency_ms") or 0)
                    row.setdefault("trace_id", event.get("trace_id") or "")
                    row.setdefault("assistant_preview", event.get("preview") or "")
                    row["suite"] = event.get("suite") or row.get("suite") or ""
                    live_rows.append(row)
                    total = max(total, len(points), len([item for item in live_rows if not _is_job_id(str(item.get("id") or ""))]))
                    done = len([item for item in live_rows if not _is_job_id(str(item.get("id") or ""))])
                elif event_type == "suite_finished":
                    current = str(event.get("message") or "")
                    suite_payload = event.get("payload")
                    if isinstance(suite_payload, dict):
                        payload = {
                            "run_id": run_id,
                            "suites": [suite_payload],
                            "cases": live_rows,
                            "gate": suite_payload.get("gate") or {},
                            "dry_run": False,
                        }
                elif event_type in {"run_finished", "run_cancelled"}:
                    maybe_payload = event.get("payload")
                    if isinstance(maybe_payload, dict):
                        payload = maybe_payload
                    cancelled = event_type == "run_cancelled" or bool((payload or {}).get("cancelled"))
                    current = str(event.get("message") or "评测结束")
                    status = current
                    current_case_id = ""
                elif event_type == "run_failed":
                    current = str(event.get("message") or "评测失败")
                    status = f"❌ {current}"
            if drained or _worker.is_alive():
                _update_session(
                    logs=list(logs),
                    live_rows=list(live_rows),
                    payload=payload,
                    current=current,
                    current_case_id=current_case_id,
                    done=done,
                    total=total,
                    status=status,
                    running=True,
                    cancelled=cancelled,
                    hint="",
                )
                yield render_ui()
            if _worker.is_alive():
                time.sleep(0.4)
        if error_text and payload is None:
            status = f"❌ 评测失败: `{error_text}`"
        elif payload is not None:
            status = render_verdict(payload).splitlines()[0]
        finished_points = list_selected_points(suite_ids)
        if payload and payload.get("cases"):
            total = max(
                len(finished_points),
                len([row for row in payload.get("cases") or [] if not _is_job_id(str(row.get("id") or ""))]),
            )
            done = total if not cancelled else done
        _update_session(
            stage=STAGE_RESULT if payload is not None or error_text else STAGE_PROCESS,
            points=finished_points,
            logs=list(logs),
            live_rows=list(live_rows),
            payload=payload,
            current=current,
            current_case_id="",
            done=done,
            total=total,
            status=status,
            running=False,
            cancelled=cancelled,
            hint="",
        )
        yield render_ui()
    finally:
        _update_session(running=False)
        if _run_lock.locked():
            _run_lock.release()


def load_history(run_id: str) -> tuple[Any, ...]:
    payload = load_report(run_id) if run_id else None
    if not payload:
        return render_ui(
            _update_session(stage=STAGE_SELECT, status="请选择一次历史 run。", hint="")
        )
    suite_ids = [str(item) for item in (payload.get("suite_ids") or []) if str(item).strip()]
    if not suite_ids:
        suite_ids = [
            str(item.get("suite_id") or "")
            for item in (payload.get("suites") or [])
            if str(item.get("suite_id") or "").strip()
        ]
    points = list_selected_points(suite_ids) if suite_ids else []
    logs = [f"已加载历史 run `{run_id}`"]
    session = _update_session(
        stage=STAGE_RESULT,
        suite_ids=suite_ids,
        points=points,
        logs=logs,
        live_rows=list(payload.get("cases") or []),
        payload=payload,
        current="历史结果",
        current_case_id="",
        done=len(payload.get("cases") or []),
        total=len(payload.get("cases") or []),
        status=f"历史结果 · `{run_id}`",
        running=False,
        cancelled=bool(payload.get("cancelled")),
        dry_run=bool(payload.get("dry_run")),
        hint="",
    )
    return render_ui(session)


def refresh_history() -> Any:
    runs = list_eval_runs()
    return gr.Dropdown(choices=runs, value=runs[0] if runs else None)


def build_ui() -> gr.Blocks:
    component_labels, scenario_labels = catalog_choices()
    with gr.Blocks(title="Agent 自动化评测") as demo:
        gr.Markdown("# Agent 自动化评测台")
        stage_md = gr.Markdown(stage_header(STAGE_SELECT))
        with gr.Row():
            prev_btn = gr.Button("上一阶段")
            next_btn = gr.Button("下一阶段")
            back_select_btn = gr.Button("回到选择")

        with gr.Column(visible=True) as stage1:
            gr.Markdown("### 阶段 1 · 选择测试项")
            gr.Markdown(catalog_markdown())
            component_boxes = gr.CheckboxGroup(
                label="组件",
                choices=component_labels,
                value=[],
                show_select_all=True,
            )
            scenario_boxes = gr.CheckboxGroup(
                label="场景",
                choices=scenario_labels,
                value=[],
                show_select_all=True,
            )
            base_url = gr.Textbox(label="Chat API", value=DEFAULT_BASE_URL)
            quick_mode = gr.Checkbox(
                label="快速模式：chat 用例只跑 1 次",
                value=True,
                info="关闭后使用上线门禁的重复次数（默认 2 次）",
            )
            with gr.Row():
                start_btn = gr.Button("开始", variant="primary")
                dry_btn = gr.Button("仅校验")
            status_md = gr.Markdown("就绪。先确认 Chat API 与知识库索引可用。")
            with gr.Accordion("历史结果", open=False):
                with gr.Row():
                    history_dd = gr.Dropdown(
                        label="历史 run",
                        choices=list_eval_runs(),
                        value=None,
                        allow_custom_value=True,
                    )
                    refresh_btn = gr.Button("刷新列表")
                    load_btn = gr.Button("加载历史", variant="secondary")

        with gr.Column(visible=False) as stage2:
            gr.Markdown("### 阶段 2 · 测试过程")
            process_status_md = gr.Markdown("等待开始。")
            with gr.Row():
                stop_btn = gr.Button("停止", variant="stop")
            progress_md = gr.Markdown(render_progress([], "等待开始", 0, 0))
            points_df = gr.Dataframe(
                headers=["套件", "用例", "标题", "问题", "状态", "耗时ms", "原因", "路由", "摘要"],
                label="全部测试点",
                interactive=False,
                wrap=True,
            )
            live_cases_df = gr.Dataframe(
                headers=["套件", "用例", "标题", "结果", "耗时ms", "原因", "trace_id", "摘要", "路由"],
                label="已完成用例",
                interactive=False,
                wrap=True,
            )
            live_routing_df = gr.Dataframe(
                headers=["套件", "用例", "问题", "意图", "来源", "RAG", "会话检索", "召回策略", "范围", "RAG结果", "结果", "模型意图", "模型置信度"],
                label="已完成路由结果",
                interactive=False,
                wrap=True,
            )
            current_detail_md = gr.Markdown("开始评测后，这里显示当前测试点、路由和回答摘要。")

        with gr.Column(visible=False) as stage3:
            gr.Markdown("### 阶段 3 · 最终结果")
            result_status_md = gr.Markdown("尚未产生结果。")
            verdict_md = gr.Markdown("尚未产生结果。")
            suite_df = gr.Dataframe(
                headers=["套件", "组件", "类型", "运行器", "结论", "通过"],
                label="分套件结果",
                interactive=False,
                wrap=True,
            )
            metrics_md = gr.Markdown("跑完后在这里显示各项指标和门槛。")
            cases_df = gr.Dataframe(
                headers=[
                    "套件",
                    "用例",
                    "标题",
                    "问题",
                    "状态",
                    "耗时ms",
                    "原因",
                    "期望",
                    "检查项",
                    "工具",
                    "token",
                    "trace_id",
                    "路由",
                    "完整回答",
                ],
                label="全部测试点与完整信息",
                interactive=False,
                wrap=True,
            )
            routing_df = gr.Dataframe(
                headers=["套件", "用例", "问题", "意图", "来源", "RAG", "会话检索", "召回策略", "范围", "RAG结果", "结果", "模型意图", "模型置信度"],
                label="逐题路由结果",
                interactive=False,
                wrap=True,
            )
            details_md = gr.Markdown("跑完后在这里显示当前勾选项的全部测试点和完整信息。")
            fail_md = gr.Markdown("失败用例会显示在这里。")

        outputs = [
            stage_md,
            stage1,
            stage2,
            stage3,
            status_md,
            process_status_md,
            result_status_md,
            progress_md,
            points_df,
            live_cases_df,
            live_routing_df,
            current_detail_md,
            verdict_md,
            suite_df,
            metrics_md,
            cases_df,
            routing_df,
            details_md,
            fail_md,
        ]
        process_outputs = outputs

        def _start_live(components, scenarios, url, quick):
            yield from start_evaluation(components, scenarios, url, quick, False)

        def _start_dry(components, scenarios, url, quick):
            yield from start_evaluation(components, scenarios, url, quick, True)

        start_btn.click(
            fn=_start_live,
            inputs=[component_boxes, scenario_boxes, base_url, quick_mode],
            outputs=process_outputs,
        )
        dry_btn.click(
            fn=_start_dry,
            inputs=[component_boxes, scenario_boxes, base_url, quick_mode],
            outputs=process_outputs,
        )
        stop_btn.click(fn=request_stop, outputs=process_outputs)
        prev_btn.click(fn=go_prev_stage, outputs=process_outputs)
        next_btn.click(fn=go_next_stage, outputs=process_outputs)
        back_select_btn.click(fn=go_select_stage, outputs=process_outputs)
        refresh_btn.click(fn=refresh_history, outputs=[history_dd])
        load_btn.click(
            fn=load_history,
            inputs=[history_dd],
            outputs=process_outputs,
        )

        gr.Markdown(
            "---\n"
            "含 Chat 套件时请先启动 `uvicorn interfaces.api.chat_server:app --port 8080`。"
            f" 默认端口 {DEFAULT_PORT}。"
        )
    return demo


def _find_free_port(start: int, *, attempts: int = 20) -> int:
    for port in range(start, start + attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("0.0.0.0", port))
                return port
            except OSError:
                continue
    return start


def _resolve_server_port(cli_port: int | None) -> int:
    if cli_port is not None:
        return cli_port
    env_port = os.environ.get("EVAL_GRADIO_PORT") or os.environ.get("GRADIO_SERVER_PORT")
    if env_port:
        return int(env_port)
    preferred = DEFAULT_PORT
    free = _find_free_port(preferred)
    if free != preferred:
        print(
            f"端口 {preferred} 已被占用，改用 {free}。可设置 EVAL_GRADIO_PORT 或 --port。",
            file=sys.stderr,
        )
    return free


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Agent 自动化评测 Gradio UI")
    parser.add_argument("--port", type=int, default=None, help=f"默认 {DEFAULT_PORT}")
    args = parser.parse_args()

    _local_bypass = "localhost,127.0.0.1,0.0.0.0,::1"
    os.environ["no_proxy"] = f"{_local_bypass},{os.environ.get('no_proxy', '')}"
    os.environ["NO_PROXY"] = f"{_local_bypass},{os.environ.get('NO_PROXY', '')}"

    demo = build_ui()
    port = _resolve_server_port(args.port)
    print(f"Agent Eval UI: http://localhost:{port}", file=sys.stderr)
    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False,
        show_error=True,
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    main()
