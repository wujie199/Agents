#!/usr/bin/env python3
"""Agent 上线前评测入口。

示例::

    uvicorn interfaces.api.chat_server:app --port 8080
    python -m agent_eval.program --dry-run
    python -m agent_eval.program --suite components/rag --dry-run
    python -m agent_eval.program --suite min10 --run-id min10
    python -m agent_eval.program --suite gates/release --run-id release
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from infra.infrastructure.observability.langfuse_config import init_langfuse_from_files

init_langfuse_from_files(str(_REPO_ROOT))

from agent_eval.program.runner import run_suite


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="按组件和场景运行 Agent 评测")
    parser.add_argument(
        "--suite",
        default=None,
        help="测试集名称或路径，例如 min10、components/rag、scenarios/recall；gates/release 跑上线总门禁",
    )
    parser.add_argument(
        "--gate",
        default=None,
        help="门禁 YAML 路径，默认 datasets/gates/release.yaml",
    )
    parser.add_argument("--base-url", default=None, help="Chat API 地址")
    parser.add_argument("--run-id", default=None, help="本次运行 ID")
    parser.add_argument("--api-key", default=None, help="可选，默认读 CHAT_API_KEY")
    parser.add_argument("--dry-run", action="store_true", help="只校验测试集和门禁，不调用 Agent")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="覆盖 Chat/RAG 评测并发数，默认读 runtime.yaml",
    )
    args = parser.parse_args(argv)

    try:
        payload = run_suite(
            suite_name=args.suite,
            gate_path=args.gate,
            base_url=args.base_url,
            run_id=args.run_id,
            api_key=args.api_key,
            dry_run=args.dry_run,
            concurrency_override=args.concurrency,
        )
    except Exception as exc:
        print(f"agent_eval 失败: {exc}", file=sys.stderr)
        return 2

    if payload.get("dry_run"):
        extra = ""
        if payload.get("suites"):
            extra = " suites=" + ",".join(
                str(item.get("suite")) for item in payload["suites"]
            )
        print(
            f"dry-run ok suite={payload['suite']} cases={payload['case_count']} "
            f"path={payload['suite_path']}{extra}"
        )
        return 0
    return 0 if payload.get("gate", {}).get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
