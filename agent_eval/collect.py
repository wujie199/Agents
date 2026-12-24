#!/usr/bin/env python3
"""从审计 jsonl / Langfuse 拉取最近 N 天对话，输出待标注候选集。

示例::

    python -m agent_eval.collect --days 7 --source both --limit 100
    python -m agent_eval.collect --days 3 --source audit --audit-dir var/data/audit
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agent_eval.program.collect import (
    collect_candidates,
    default_output_dir,
    write_candidate_set,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="收集线上对话，生成待标注候选集")
    parser.add_argument("--days", type=int, default=7, help="最近 N 天，默认 7")
    parser.add_argument(
        "--source",
        default="both",
        choices=["audit", "langfuse", "both"],
        help="数据来源，默认 both",
    )
    parser.add_argument(
        "--audit-dir",
        default=None,
        help="审计目录，默认 var/data/audit",
    )
    parser.add_argument("--limit", type=int, default=100, help="最多输出多少条候选")
    parser.add_argument(
        "--langfuse-max",
        type=int,
        default=300,
        help="Langfuse 最多拉取多少条 trace",
    )
    parser.add_argument("--out", default=None, help="输出目录，默认 agent_eval/results/candidates/{时间}")
    parser.add_argument("--run-id", default=None, help="输出子目录名")
    parser.add_argument(
        "--include-eval",
        action="store_true",
        help="保留评测流量（trace_id 以 ae- 开头）",
    )
    args = parser.parse_args(argv)

    try:
        payload = collect_candidates(
            days=args.days,
            source=args.source,
            audit_dir=args.audit_dir,
            limit=args.limit,
            include_eval=args.include_eval,
            langfuse_max=args.langfuse_max,
        )
        output_dir = Path(args.out) if args.out else default_output_dir(args.run_id)
        paths = write_candidate_set(output_dir, payload)
    except Exception as exc:
        print(f"收集失败: {exc}", file=sys.stderr)
        return 2

    stats = payload.get("stats") or {}
    print(
        f"candidates={stats.get('selected', 0)} usable={stats.get('usable', 0)} "
        f"source={payload.get('source')} days={payload.get('days')} "
        f"out={paths['candidates_jsonl']}"
    )
    for warning in payload.get("warnings") or []:
        print(f"warning: {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
