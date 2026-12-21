#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 Langfuse 拉取 trace / observations / scores，用于评测分析。

示例::

    # 单条 trace（stdout JSON）
    python -m tools.langfuse_inspect fetch --trace-id a4f83cea215a43fa9417be7250a4a852

    # 从 synthetic results 批量拉取 + 汇总报告
    python -m tools.langfuse_inspect fetch \\
        --results-file var/langfuse_synthetic/results-batch5.jsonl \\
        --out-dir var/langfuse_inspect/batch5

    python -m tools.langfuse_inspect report \\
        --bundles-file var/langfuse_inspect/batch5/bundles.json

    # 列出最近 chat.turn
    python -m tools.langfuse_inspect list --name chat.turn --limit 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.langfuse_inspect.client import create_client, repo_root
from tools.langfuse_inspect.fetch import (
    fetch_batch,
    fetch_trace_bundle,
    iter_trace_ids_from_results,
    list_traces,
)
from tools.langfuse_inspect.report import format_report_text, summarize_batch


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def _cmd_fetch(args: argparse.Namespace) -> int:
    client = create_client(args.repo_root)

    trace_ids: list[str] = []
    if args.trace_id:
        trace_ids.extend(args.trace_id)
    if args.results_file:
        trace_ids.extend(iter_trace_ids_from_results(args.results_file))
    trace_ids = list(dict.fromkeys(t for t in trace_ids if t))

    if not trace_ids:
        print("请指定 --trace-id 或 --results-file", file=sys.stderr)
        return 2

    if len(trace_ids) == 1 and not args.out_dir and args.stdout:
        bundle = fetch_trace_bundle(
            client,
            trace_ids[0],
            include_observations=not args.no_observations,
        )
        print(json.dumps(bundle, ensure_ascii=False, indent=2, default=str))
        return 0

    bundles = fetch_batch(
        client,
        trace_ids,
        delay_ms=args.delay_ms,
        include_observations=not args.no_observations,
    )

    out_dir = Path(args.out_dir) if args.out_dir else repo_root() / "var/langfuse_inspect/run"
    out_dir.mkdir(parents=True, exist_ok=True)
    bundles_path = out_dir / "bundles.json"
    _write_json(bundles_path, bundles)

    summary = summarize_batch(bundles)
    summary_path = out_dir / "summary.json"
    _write_json(summary_path, summary)
    report_path = out_dir / "report.txt"
    report_path.write_text(format_report_text(summary) + "\n", encoding="utf-8")

    print(f"Fetched {len(bundles)} traces → {out_dir}")
    print(format_report_text(summary))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    path = Path(args.bundles_file)
    if not path.is_file():
        print(f"文件不存在: {path}", file=sys.stderr)
        return 2
    bundles = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(bundles, list):
        print("bundles 文件应为 JSON 数组", file=sys.stderr)
        return 2
    summary = summarize_batch(bundles)
    text = format_report_text(summary)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        _write_json(out.with_suffix(".json"), summary)
        out.write_text(text + "\n", encoding="utf-8")
        print(f"Report → {out}")
    else:
        print(text)
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    client = create_client(args.repo_root)
    rows = list_traces(
        client,
        name=args.name,
        session_id=args.session_id,
        user_id=args.user_id,
        limit=args.limit,
        enrich_scores=not args.no_enrich_scores,
    )
    if args.out:
        _write_json(Path(args.out), rows)
        print(f"Listed {len(rows)} traces → {args.out}")
    else:
        print(json.dumps(rows, ensure_ascii=False, indent=2, default=str))
    return 0


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Langfuse trace 拉取与分析")
    p.add_argument(
        "--repo-root",
        default=str(repo_root()),
        help="项目根目录（加载 config/langfuse.env）",
    )
    sub = p.add_subparsers(dest="command", required=True)

    fetch_p = sub.add_parser("fetch", help="拉取 trace 详情")
    fetch_p.add_argument("--trace-id", action="append", help="Langfuse trace id，可重复")
    fetch_p.add_argument(
        "--results-file",
        help="langfuse_synthetic 的 results-*.jsonl",
    )
    fetch_p.add_argument(
        "--out-dir",
        help="批量输出目录（默认 var/langfuse_inspect/run）",
    )
    fetch_p.add_argument(
        "--delay-ms",
        type=int,
        default=200,
        help="批量请求间隔，避免 API 限流",
    )
    fetch_p.add_argument(
        "--no-observations",
        action="store_true",
        help="不拉 observations（仅 trace + scores）",
    )
    fetch_p.add_argument(
        "--stdout",
        action="store_true",
        default=True,
        help="单条 trace 时打印到 stdout（默认开启）",
    )
    fetch_p.set_defaults(func=_cmd_fetch)

    report_p = sub.add_parser("report", help="从已保存 bundles.json 生成汇总")
    report_p.add_argument("--bundles-file", required=True)
    report_p.add_argument("--out", help="输出 report.txt（同时写 summary.json）")
    report_p.set_defaults(func=_cmd_report)

    list_p = sub.add_parser("list", help="列出最近 trace")
    list_p.add_argument("--name", default="chat.turn")
    list_p.add_argument("--session-id")
    list_p.add_argument("--user-id")
    list_p.add_argument("--limit", type=int, default=20)
    list_p.add_argument(
        "--no-enrich-scores",
        action="store_true",
        help="不额外拉取 scores 详情（list API 仅返回 score id）",
    )
    list_p.add_argument("--out", help="写入 JSON 文件")
    list_p.set_defaults(func=_cmd_list)

    return p.parse_args()


def main() -> int:
    args = _parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
