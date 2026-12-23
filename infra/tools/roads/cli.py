"""CLI entry point: python -m infra.tools.roads.cli draw --type straight --params '{...}'.

Prints one JSON object to stdout: {ok, road_type, svg, summary, meta}.
No file is ever written; the SVG is meant to be rendered directly by the UI.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from .registry import build, list_types


def _emit(payload: dict[str, Any]) -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except Exception:  # noqa: BLE001 - best effort on exotic stdouts
        pass
    sys.stdout.write(json.dumps(payload, ensure_ascii=False))
    sys.stdout.write("\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m infra.tools.roads.cli",
        description="道路 CAD 平面图引擎：在内存中生成 SVG（不落盘）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_draw = sub.add_parser("draw", help="绘制道路平面图，返回 SVG 字符串")
    p_draw.add_argument("--type", required=True, help="straight / curve / intersection / roundabout / highway")
    p_draw.add_argument("--params", default="{}", help="JSON 参数对象，例如 '{\"length\": 120}'")

    sub.add_parser("list", help="列出支持的道路类型")

    args = parser.parse_args(argv)
    if args.command == "list":
        _emit({"ok": True, "types": list_types()})
        return 0

    try:
        params = json.loads(args.params) if isinstance(args.params, str) else (args.params or {})
    except json.JSONDecodeError as exc:
        _emit({"ok": False, "error": f"--params 不是合法 JSON：{exc}"})
        return 2
    if not isinstance(params, dict):
        _emit({"ok": False, "error": "--params 必须是 JSON 对象，例如 {\"length\": 120}"})
        return 2

    try:
        drawing = build(args.type, params)
        svg = drawing.to_svg()
    except ValueError as exc:
        _emit({"ok": False, "error": str(exc), "road_type": args.type})
        return 1
    except Exception as exc:  # noqa: BLE001 - report every failure as JSON
        _emit({"ok": False, "error": f"绘制失败：{type(exc).__name__}: {exc}", "road_type": args.type})
        return 1

    meta = dict(drawing.meta) if isinstance(drawing.meta, dict) else {}
    _emit(
        {
            "ok": True,
            "road_type": meta.get("road_type", args.type),
            "svg": svg,
            "summary": drawing.summary,
            "meta": meta,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
