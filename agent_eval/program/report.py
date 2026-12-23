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
        f"- 结论: {'通过' if gate.get('passed') else '失败'}",
        f"- 通过率: {gate.get('passed_count', 0)}/{gate.get('total', 0)}"
        f" ({float(gate.get('pass_rate') or 0):.0%})",
        f"- 接口: `{payload.get('base_url', '')}`",
        "",
    ]
    reasons = gate.get("reasons") or []
    if reasons:
        lines.append("## 门禁原因")
        lines.append("")
        for reason in reasons:
            lines.append(f"- {reason}")
        lines.append("")

    lines.append("## 用例")
    lines.append("")
    for row in payload.get("cases") or []:
        mark = "PASS" if row.get("passed") else "FAIL"
        lines.append(f"### {mark} `{row.get('id')}` {row.get('title') or ''}".rstrip())
        lines.append("")
        lines.append(f"- trace_id: `{row.get('trace_id') or '-'}`")
        lines.append(f"- session_id: `{row.get('session_id') or '-'}`")
        if row.get("reasons"):
            lines.append("- 失败原因: " + "; ".join(row["reasons"]))
        preview = str(row.get("assistant_preview") or "").strip()
        if preview:
            lines.append(f"- 回答摘要: {preview}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
