#!/usr/bin/env python3
"""Agent 自动化评测 Gradio 界面。

勾选组件和场景后开始评测，分区展示过程和结果。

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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import gradio as gr

from agent_eval.program.catalog import list_catalog, resolve_suite_ids
from agent_eval.program.paths import RESULTS_DIR
from agent_eval.program.runner import run_selected_suites

DEFAULT_PORT = 7863
DEFAULT_BASE_URL = "http://127.0.0.1:8080"

_run_lock = threading.Lock()
_cancel_event = threading.Event()
_event_queue: Queue[dict[str, Any]] = Queue()
_worker: threading.Thread | None = None

_SKIP_METRICS = {"by_component", "by_kind", "source_report", "ragas_error"}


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
    lines = ["勾选后点击开始。组件评测走本地 runner，场景评测走 Chat API。", ""]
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


def render_progress(logs: list[str], current: str, done: int, total: int) -> str:
    ratio = f"{done}/{total}" if total else "0/0"
    lines = [
        f"**当前**: {current or '等待开始'}",
        f"**进度**: {ratio}",
        "",
        "```",
        *(logs[-80:] or ["尚未开始"]),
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
                ]
            )
    return table


def render_failures(payload: dict[str, Any] | None, live_rows: list[dict[str, Any]] | None = None) -> str:
    rows = list(live_rows or [])
    if payload and payload.get("cases"):
        rows = list(payload.get("cases") or [])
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
        preview = str(row.get("assistant_preview") or row.get("preview") or "").strip()
        if preview:
            lines.append(f"- 回答摘要: {preview}")
        brief = routing_brief(row)
        if brief:
            lines.append(f"- 路由结果: {brief}")
        lines.append("")
    return "\n".join(lines)


def _empty_outputs(message: str) -> tuple[Any, ...]:
    return (
        message,
        render_progress([], "未开始", 0, 0),
        "尚未产生结果。",
        [],
        "跑完后在这里显示各项指标和门槛。",
        [],
        [],
        "失败用例会显示在这里。",
    )


def request_stop() -> str:
    _cancel_event.set()
    return "已请求停止。当前用例或组件评测结束后会停下。"


def _snapshot(
    *,
    status: str,
    logs: list[str],
    current: str,
    done: int,
    total: int,
    payload: dict[str, Any] | None,
    live_rows: list[dict[str, Any]],
) -> tuple[Any, ...]:
    return (
        status,
        render_progress(logs, current, done, total),
        render_verdict(payload),
        suite_table(payload) if payload else [],
        render_metrics(payload),
        case_table(payload, live_rows),
        routing_table(payload, live_rows),
        render_failures(payload, live_rows),
    )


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
        yield _empty_outputs(f"❌ {exc}")
        return
    if not suite_ids:
        yield _empty_outputs("❌ 请至少勾选一个组件或场景。")
        return
    if not _run_lock.acquire(blocking=False):
        yield _empty_outputs("⚠️ 已有评测在运行，请等待完成或先停止。")
        return

    _cancel_event.clear()
    while True:
        try:
            _event_queue.get_nowait()
        except Empty:
            break

    run_id = datetime.now(timezone.utc).strftime("web-%Y%m%d-%H%M%S")
    logs: list[str] = []
    live_rows: list[dict[str, Any]] = []
    payload: dict[str, Any] | None = None
    current = "准备启动"
    done = 0
    total = 0
    status = f"正在启动 `{run_id}` …"
    error_text = ""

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

    _worker = threading.Thread(target=_worker_main, name="agent-eval-web", daemon=True)
    _worker.start()
    yield _snapshot(
        status=status,
        logs=logs,
        current=current,
        done=done,
        total=total,
        payload=payload,
        live_rows=live_rows,
    )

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
                    total = int(event.get("total") or total or 0)
                elif event_type == "case_started":
                    current = str(event.get("message") or "")
                    total = int(event.get("total") or total or 0)
                elif event_type == "case_finished":
                    done = int(event.get("index") or done)
                    total = int(event.get("total") or total or 0)
                    current = str(event.get("message") or "")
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
                    current = str(event.get("message") or "评测结束")
                    status = current
                elif event_type == "run_failed":
                    current = str(event.get("message") or "评测失败")
                    status = f"❌ {current}"
            if drained or _worker.is_alive():
                yield _snapshot(
                    status=status,
                    logs=logs,
                    current=current,
                    done=done,
                    total=total,
                    payload=payload,
                    live_rows=live_rows,
                )
            if _worker.is_alive():
                time.sleep(0.4)
        if error_text and payload is None:
            status = f"❌ 评测失败: `{error_text}`"
        elif payload is not None:
            status = render_verdict(payload).splitlines()[0]
        yield _snapshot(
            status=status,
            logs=logs,
            current=current,
            done=done,
            total=total,
            payload=payload,
            live_rows=live_rows,
        )
    finally:
        if _run_lock.locked():
            _run_lock.release()


def load_history(run_id: str) -> tuple[Any, ...]:
    payload = load_report(run_id) if run_id else None
    if not payload:
        return (
            "请选择一次历史 run。",
            render_progress([], "历史结果", 0, 0),
            "尚未产生结果。",
            [],
            "跑完后在这里显示各项指标和门槛。",
            [],
            [],
            "失败用例会显示在这里。",
        )
    logs = [f"已加载历史 run `{run_id}`"]
    return (
        f"历史结果 · `{run_id}`",
        render_progress(logs, "历史结果", 0, 0),
        render_verdict(payload),
        suite_table(payload),
        render_metrics(payload),
        case_table(payload),
        routing_table(payload),
        render_failures(payload),
    )


def refresh_history() -> Any:
    runs = list_eval_runs()
    return gr.Dropdown(choices=runs, value=runs[0] if runs else None)


def build_ui() -> gr.Blocks:
    component_labels, scenario_labels = catalog_choices()
    with gr.Blocks(title="Agent 自动化评测") as demo:
        gr.Markdown(
            "# Agent 自动化评测台\n"
            "勾选组件和场景后开始。左侧选测试项，中间看过程，右侧看结论、指标和失败用例。"
        )
        with gr.Row():
            with gr.Column(scale=2, min_width=280):
                gr.Markdown("### 选择区")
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
                    stop_btn = gr.Button("停止", variant="stop")
                status_md = gr.Markdown("就绪。先确认 Chat API 与知识库索引可用。")

            with gr.Column(scale=3):
                gr.Markdown("### 过程区")
                progress_md = gr.Markdown(render_progress([], "等待开始", 0, 0))

            with gr.Column(scale=3):
                gr.Markdown("### 结果区")
                verdict_md = gr.Markdown("尚未产生结果。")
                suite_df = gr.Dataframe(
                    headers=["套件", "组件", "类型", "运行器", "结论", "通过"],
                    label="分套件结果",
                    interactive=False,
                    wrap=True,
                )
                metrics_md = gr.Markdown("跑完后在这里显示各项指标和门槛。")
                cases_df = gr.Dataframe(
                    headers=["套件", "用例", "标题", "结果", "耗时ms", "原因", "trace_id", "摘要", "路由"],
                    label="用例明细",
                    interactive=False,
                    wrap=True,
                )
                routing_df = gr.Dataframe(
                    headers=["套件", "用例", "问题", "意图", "来源", "RAG", "会话检索", "召回策略", "范围", "RAG结果", "结果"],
                    label="逐题路由结果",
                    interactive=False,
                    wrap=True,
                )
                fail_md = gr.Markdown("失败用例会显示在这里。")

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

        outputs = [
            status_md,
            progress_md,
            verdict_md,
            suite_df,
            metrics_md,
            cases_df,
            routing_df,
            fail_md,
        ]
        def _start_live(components, scenarios, url, quick):
            yield from start_evaluation(components, scenarios, url, quick, False)

        def _start_dry(components, scenarios, url, quick):
            yield from start_evaluation(components, scenarios, url, quick, True)

        start_btn.click(
            fn=_start_live,
            inputs=[component_boxes, scenario_boxes, base_url, quick_mode],
            outputs=outputs,
        )
        dry_btn.click(
            fn=_start_dry,
            inputs=[component_boxes, scenario_boxes, base_url, quick_mode],
            outputs=outputs,
        )
        stop_btn.click(fn=request_stop, outputs=[status_md])
        refresh_btn.click(fn=refresh_history, outputs=[history_dd])
        load_btn.click(
            fn=load_history,
            inputs=[history_dd],
            outputs=outputs,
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
