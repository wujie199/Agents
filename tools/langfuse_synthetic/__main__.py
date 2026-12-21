#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HTTP 压测 Chat API，批量生成 Langfuse trace。

示例::

    # 1. 启动 API（另开终端，需已配置 langfuse.env）
    uvicorn interfaces.api.chat_server:app --port 8080

    # 2. 生成 500 条（LLM 出题 + HTTP 调用）
    python -m tools.langfuse_synthetic \\
        --base-url http://127.0.0.1:8080 \\
        --count 500 \\
        --generate llm \\
        --concurrency 2 \\
        --delay-ms 1000

    # 3. 复用已保存问题集
    python -m tools.langfuse_synthetic \\
        --base-url http://127.0.0.1:8080 \\
        --queries-file var/langfuse_synthetic/queries-abc.jsonl \\
        --count 500 \\
        --no-generate
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import uuid
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.langfuse_synthetic.http_runner import ChatHttpRunner
from tools.langfuse_synthetic.query_generator import iter_queries


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="HTTP 批量调用 Chat API，生成 Langfuse trace 数据集",
    )
    p.add_argument(
        "--base-url",
        default=os.environ.get("CHAT_API_BASE_URL", "http://127.0.0.1:8080"),
        help="Chat API 根地址",
    )
    p.add_argument(
        "--api-key",
        default=os.environ.get("CHAT_API_KEY", ""),
        help="CHAT_API_KEY（若服务端启用了鉴权）",
    )
    p.add_argument("--count", type=int, default=500, help="目标 trace 条数")
    p.add_argument(
        "--concurrency",
        type=int,
        default=2,
        help="并发请求数（建议 2-3，避免 LLM/限流）",
    )
    p.add_argument(
        "--delay-ms",
        type=float,
        default=1000.0,
        help="每条请求启动间隔（毫秒），默认约 60 req/min",
    )
    p.add_argument(
        "--tenant-id",
        default=os.environ.get("LF_SYNTH_TENANT_ID", "tenant1"),
    )
    p.add_argument(
        "--user-prefix",
        default=os.environ.get("LF_SYNTH_USER_PREFIX", "lf-synth"),
    )
    p.add_argument("--engine", default="langgraph", choices=["langgraph", "direct"])
    p.add_argument(
        "--enable-rag",
        default="default",
        choices=["default", "true", "false"],
        help="是否启用 RAG；default=跟随服务端配置",
    )
    p.add_argument(
        "--generate",
        default="llm",
        choices=["llm", "seed", "none"],
        help="问题来源：llm=大模型生成，seed=本地模板，none=仅读文件",
    )
    p.add_argument(
        "--no-generate",
        action="store_true",
        help="等同 --generate none（必须提供 --queries-file）",
    )
    p.add_argument(
        "--queries-file",
        type=Path,
        default=None,
        help="问题 JSONL（每行 query/category/id）",
    )
    p.add_argument(
        "--save-queries",
        type=Path,
        default=None,
        help="保存生成的问题到 JSONL",
    )
    p.add_argument(
        "--llm-role",
        default="eval_generation_llm",
        help="出题使用的 models.yml role",
    )
    p.add_argument("--config-dir", default="config")
    p.add_argument("--seed", type=int, default=None, help="随机种子（seed 模式）")
    p.add_argument(
        "--run-id",
        default="",
        help="运行 ID（默认随机）；用于结果文件名",
    )
    p.add_argument(
        "--results-file",
        type=Path,
        default=None,
        help="结果 JSONL 路径",
    )
    p.add_argument(
        "--resume-from",
        type=int,
        default=0,
        help="从第 N 条开始（0-based，用于断点续跑）",
    )
    p.add_argument(
        "--end-session",
        action="store_true",
        help="每轮结束后调用 /v1/chat/end 释放 session",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="只生成/加载问题，不调用 HTTP",
    )
    return p.parse_args()


async def _async_main(args: argparse.Namespace) -> int:
    generate_mode = "none" if args.no_generate else args.generate
    if generate_mode == "none" and not args.queries_file:
        print("错误: --no-generate 时必须指定 --queries-file", file=sys.stderr)
        return 2

    run_id = args.run_id.strip() or uuid.uuid4().hex[:8]
    default_queries_path = (
        _REPO_ROOT / "var" / "langfuse_synthetic" / f"queries-{run_id}.jsonl"
    )
    save_queries = args.save_queries
    if save_queries is None and generate_mode != "none":
        save_queries = default_queries_path

    use_llm = generate_mode == "llm"
    if use_llm:
        print(f"正在用 LLM 生成 {args.count} 条问题（约需 10–20 分钟）...", flush=True)
    queries = iter_queries(
        count=args.count,
        queries_file=args.queries_file,
        use_llm=use_llm,
        llm_role=args.llm_role,
        config_dir=str(_REPO_ROOT / args.config_dir),
        seed=args.seed,
        save_to=save_queries,
    )
    print(f"已准备 {len(queries)} 条问题", flush=True)
    if save_queries:
        print(f"问题集: {save_queries}", flush=True)

    if args.dry_run:
        for i, q in enumerate(queries[:5]):
            print(f"  [{i}] ({q.category}) {q.query[:60]}")
        if len(queries) > 5:
            print(f"  ... 共 {len(queries)} 条")
        return 0

    enable_rag: bool | None
    if args.enable_rag == "true":
        enable_rag = True
    elif args.enable_rag == "false":
        enable_rag = False
    else:
        enable_rag = None

    results_path = args.results_file or (
        _REPO_ROOT / "var" / "langfuse_synthetic" / f"results-{run_id}.jsonl"
    )
    if args.resume_from == 0 and results_path.exists():
        results_path.unlink()
    elif args.resume_from > 0 and not results_path.exists():
        print(
            f"警告: --resume-from {args.resume_from} 但结果文件不存在，将新建",
            file=sys.stderr,
        )

    runner = ChatHttpRunner(
        base_url=args.base_url,
        api_key=args.api_key or None,
        tenant_id=args.tenant_id,
        user_id_prefix=args.user_prefix,
        engine=args.engine,
        enable_rag=enable_rag,
        end_session=args.end_session,
    )

    print(
        f"开始 HTTP 压测: {args.base_url} "
        f"count={len(queries)} concurrency={args.concurrency} run_id={run_id}",
        flush=True,
    )
    summary = await runner.run_batch(
        queries,
        concurrency=args.concurrency,
        delay_ms=args.delay_ms,
        run_id=run_id,
        results_path=results_path,
        resume_from=args.resume_from,
    )

    print("\n" + "=" * 60)
    print(f"完成: 成功 {summary.success}/{summary.total}, 失败 {summary.failed}")
    print(f"耗时: {summary.elapsed_s:.1f}s")
    print(f"结果: {summary.results_path}")
    print("Langfuse 面板可在数秒后查看新 trace（每条独立 session_id）")
    print("=" * 60)
    return 0 if summary.failed == 0 else 1


def main() -> None:
    args = _parse_args()
    raise SystemExit(asyncio.run(_async_main(args)))


if __name__ == "__main__":
    main()
