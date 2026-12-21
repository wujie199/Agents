# -*- coding: utf-8 -*-
"""汇总 Langfuse 拉取结果，定位低分 trace。"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Optional


def _score_value(score: dict[str, Any]) -> Optional[float]:
    raw = score.get("value")
    if raw is None:
        raw = score.get("stringValue") or score.get("string_value")
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def summarize_batch(bundles: list[dict[str, Any]]) -> dict[str, Any]:
    """统计各评价器分数分布与低分样本。"""
    by_evaluator: dict[str, list[float]] = defaultdict(list)
    low_scores: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    span_names: dict[str, int] = defaultdict(int)

    for bundle in bundles:
        if bundle.get("error"):
            errors.append({"trace_id": bundle.get("trace_id"), "error": bundle["error"]})
            continue

        tid = bundle.get("trace_id")
        for obs in bundle.get("observations") or []:
            name = str(obs.get("name") or obs.get("type") or "unknown")
            span_names[name] += 1

        for score in bundle.get("scores") or []:
            name = str(score.get("name") or "unknown")
            val = _score_value(score)
            if val is None:
                continue
            by_evaluator[name].append(val)
            if val <= 0.3:
                low_scores.append(
                    {
                        "trace_id": tid,
                        "evaluator": name,
                        "value": val,
                        "comment_preview": score.get("comment_preview")
                        or (str(score.get("comment") or "")[:200]),
                    }
                )

    stats: dict[str, Any] = {}
    for name, values in sorted(by_evaluator.items()):
        stats[name] = {
            "count": len(values),
            "min": round(min(values), 3),
            "max": round(max(values), 3),
            "avg": round(sum(values) / len(values), 3),
            "zero_or_low": sum(1 for v in values if v <= 0.3),
        }

    return {
        "trace_count": len(bundles),
        "ok_count": len(bundles) - len(errors),
        "error_count": len(errors),
        "evaluator_stats": stats,
        "low_scores": sorted(low_scores, key=lambda x: (x["evaluator"], x["value"])),
        "span_name_counts": dict(sorted(span_names.items())),
        "errors": errors,
    }


def format_report_text(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(
        f"Traces: {summary.get('ok_count', 0)}/{summary.get('trace_count', 0)} ok"
    )
    if summary.get("error_count"):
        lines.append(f"Errors: {summary['error_count']}")

    lines.append("")
    lines.append("Evaluator stats:")
    for name, st in (summary.get("evaluator_stats") or {}).items():
        lines.append(
            f"  {name}: n={st['count']} avg={st['avg']} min={st['min']} "
            f"max={st['max']} low<={0.3}: {st['zero_or_low']}"
        )

    low = summary.get("low_scores") or []
    if low:
        lines.append("")
        lines.append("Low scores (<= 0.3):")
        for item in low[:30]:
            lines.append(
                f"  [{item['evaluator']}] {item['value']:.2f} "
                f"trace={item['trace_id']} — {item.get('comment_preview') or ''}"
            )

    spans = summary.get("span_name_counts") or {}
    if spans:
        lines.append("")
        lines.append("Observation names:")
        for name, count in spans.items():
            lines.append(f"  {name}: {count}")

    return "\n".join(lines)
