"""把评测结果写成 JSON / Markdown，供上线判断和失败排查。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_reports(output_dir: Path, payload: dict[str, Any]) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_json = output_dir / "report.json"
    report_md = output_dir / "report.md"
    details_jsonl = output_dir / "details.jsonl"

    report_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report_md.write_text(_render_markdown(payload), encoding="utf-8")

    with details_jsonl.open("w", encoding="utf-8") as handle:
        for row in payload.get("cases") or []:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "report_json": str(report_json),
        "report_md": str(report_md),
        "details_jsonl": str(details_jsonl),
    }


def _render_markdown(payload: dict[str, Any]) -> str:
    gate = payload.get("gate") or {}
    lines = [
        f"# Agent 评测报告 `{payload.get('run_id', '')}`",
        "",
        f"- 测试集: `{payload.get('suite', '')}`",
        f"- 组件: `{payload.get('component') or '-'}`",
        f"- 运行器: `{payload.get('runner') or '-'}`",
        f"- 结论: {'通过' if gate.get('passed') else '失败'}",
        f"- 通过率: {gate.get('passed_count', 0)}/{gate.get('total', 0)}"
        f" ({float(gate.get('pass_rate') or 0):.0%})",
        f"- 接口: `{payload.get('base_url', '')}`",
        f"- 引擎: `{payload.get('engine') or '-'}`",
        f"- 套件版本: `{payload.get('suite_version') or '-'}`",
        f"- 重复次数: `{payload.get('repeat') or 1}`",
        f"- 步数上限: `{payload.get('max_steps') or '-'}`",
        "",
    ]
    reasons = gate.get("reasons") or []
    if reasons:
        lines.append("## 门禁原因")
        lines.append("")
        for reason in reasons:
            lines.append(f"- {reason}")
        lines.append("")

    suites = payload.get("suites") or []
    if suites:
        lines.append("## 分套件结果")
        lines.append("")
        lines.append("| 套件 | 组件 | 运行器 | 结论 | 通过 |")
        lines.append("|---|---|---|---|---|")
        for item in suites:
            item_gate = item.get("gate") or {}
            mark = "通过" if item_gate.get("passed") else "失败"
            lines.append(
                f"| `{item.get('suite')}` | {item.get('component') or '-'} | "
                f"{item.get('runner') or '-'} | {mark} | "
                f"{item_gate.get('passed_count', 0)}/{item_gate.get('total', 0)} |"
            )
        lines.append("")
        for item in suites:
            lines.extend(_render_metrics_block(item, heading=f"套件 `{item.get('suite')}` 指标"))
    else:
        lines.extend(_render_metrics_block(payload, heading="指标"))

    lines.append("## 用例")
    lines.append("")
    for row in payload.get("cases") or []:
        mark = "PASS" if row.get("passed") else "FAIL"
        title = row.get("title") or ""
        suite_name = row.get("suite")
        prefix = f"`{suite_name}` " if suite_name else ""
        lines.append(f"### {mark} {prefix}`{row.get('id')}` {title}".rstrip())
        lines.append("")
        if row.get("component") or row.get("scenario"):
            lines.append(
                f"- 归因: `{row.get('component') or '-'}` / `{row.get('scenario') or '-'}`"
            )
        lines.append(f"- trace_id: `{row.get('trace_id') or '-'}`")
        lines.append(f"- session_id: `{row.get('session_id') or '-'}`")
        if row.get("model_role"):
            lines.append(f"- 模型角色: `{row.get('model_role')}`")
        if row.get("repeat_pass_rate") is not None:
            lines.append(f"- 重复通过率: {float(row.get('repeat_pass_rate') or 0):.0%}")
        if row.get("step_count"):
            lines.append(f"- 步数: {row.get('step_count')}")
        if row.get("prompt_tokens") or row.get("completion_tokens"):
            lines.append(
                f"- token: prompt={row.get('prompt_tokens') or 0} "
                f"completion={row.get('completion_tokens') or 0}"
            )
        tool_calls = row.get("tool_calls") or []
        if tool_calls:
            rendered = []
            for item in tool_calls:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "").strip()
                if not name:
                    continue
                args = item.get("args") if isinstance(item.get("args"), dict) else {}
                rendered.append(f"{name}{args}" if args else name)
            if rendered:
                lines.append("- 工具调用: " + ", ".join(rendered))
        if row.get("inspect_hint"):
            lines.append(f"- 查 Trace: `{row.get('inspect_hint')}`")
        if row.get("reasons"):
            lines.append("- 失败原因: " + "; ".join(row["reasons"]))
        routing_line = _routing_line(row)
        if routing_line:
            lines.append(f"- 路由结果: {routing_line}")
        preview = str(row.get("assistant_preview") or "").strip()
        if preview:
            lines.append(f"- 回答摘要: {preview}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _routing_line(row: dict[str, Any]) -> str:
    checks = row.get("checks") if isinstance(row.get("checks"), dict) else {}
    plan = row.get("retrieval_plan") if isinstance(row.get("retrieval_plan"), dict) else {}
    intent = str(
        plan.get("intent") or checks.get("intent") or row.get("retrieval_intent") or ""
    ).strip()
    if not intent:
        return ""
    bits = [f"intent=`{intent}`"]
    source = str(plan.get("intent_source") or checks.get("intent_source") or "").strip()
    if source:
        bits.append(f"source=`{source}`")
    run_rag = plan["run_rag"] if "run_rag" in plan else checks.get("run_rag")
    if run_rag is True:
        bits.append("RAG=是")
    elif run_rag is False:
        bits.append("RAG=否")
    strategy = plan.get("recall_strategy") or checks.get("recall_strategy")
    if strategy:
        bits.append(f"recall=`{strategy}`")
    model_intent = str(checks.get("model_intent") or "").strip()
    if model_intent:
        conf = checks.get("model_confidence")
        conf_text = f"{float(conf):.2f}" if isinstance(conf, (int, float)) else ""
        bits.append(f"model=`{model_intent}`" + (f"@{conf_text}" if conf_text else ""))
    if row.get("rag_grade"):
        bits.append(f"grade=`{row.get('rag_grade')}`")
    return " · ".join(bits)


def _render_metrics_block(payload: dict[str, Any], *, heading: str) -> list[str]:
    metrics = payload.get("metrics") or (payload.get("gate") or {}).get("metrics") or {}
    thresholds = (payload.get("gate") or {}).get("thresholds") or []
    if not metrics and not thresholds:
        return []
    lines = [f"## {heading}", ""]
    skip = {"by_component", "by_kind", "source_report", "ragas_error"}
    for name, value in metrics.items():
        if name in skip:
            continue
        if isinstance(value, float):
            lines.append(f"- `{name}`: {value:.4f}")
        else:
            lines.append(f"- `{name}`: {value}")
    by_component = metrics.get("by_component") or {}
    if by_component:
        lines.append("")
        lines.append("按组件通过率:")
        for name, bucket in by_component.items():
            lines.append(
                f"- `{name}`: {bucket.get('passed', 0)}/{bucket.get('total', 0)}"
                f" ({float(bucket.get('pass_rate') or 0):.0%})"
            )
    if thresholds:
        lines.append("")
        lines.append("| 指标 | 实际 | 门槛 | 结论 |")
        lines.append("|---|---|---|---|")
        for item in thresholds:
            bound = []
            if item.get("min") is not None:
                bound.append(f">= {item['min']}")
            if item.get("max") is not None:
                bound.append(f"<= {item['max']}")
            actual = item.get("actual")
            actual_text = "-" if actual is None else (
                f"{float(actual):.4f}" if isinstance(actual, (int, float)) else str(actual)
            )
            lines.append(
                f"| `{item.get('name')}` | {actual_text} | {' '.join(bound) or '-'} | "
                f"{'通过' if item.get('passed') else '失败'} |"
            )
    source = metrics.get("source_report")
    if source:
        lines.append("")
        lines.append(f"- 原始报告: `{source}`")
    if metrics.get("ragas_error"):
        lines.append(f"- RAGAS: {metrics['ragas_error']}")
    lines.append("")
    return lines
