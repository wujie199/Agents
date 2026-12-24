#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RAGAS / RAG 评测独立 Gradio UI（与 Agent 对话界面分离）。

启动（默认端口 7862，避免与对话 UI 7860 冲突）::

    python knowledge/run_ragas_web.py
    # 或
    python knowledge/run_ragas_web.py --port 7862

依赖::

    pip install -e '.[eval]'
"""

from __future__ import annotations

import json
import logging
import os
import socket
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# 保证仓库根在 path 中
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import gradio as gr

logger = logging.getLogger("ragas_web")

DEFAULT_PORT = 7862
DEFAULT_DATASET = "agent_eval/datasets/golden/rag/test_docs_merged.jsonl"
DEFAULT_RESULTS_DIR = "agent_eval/results/rag"

_run_lock = threading.Lock()


def _repo_path(*parts: str) -> Path:
    return (_ROOT.joinpath(*parts)).resolve()


def _results_root() -> Path:
    return _repo_path(*DEFAULT_RESULTS_DIR.split("/"))


def _list_datasets() -> list[str]:
    golden = _repo_path("var", "data", "rag_eval", "golden")
    if not golden.is_dir():
        return [DEFAULT_DATASET]
    found = sorted(str(p.relative_to(_ROOT)) for p in golden.glob("*.jsonl"))
    return found or [DEFAULT_DATASET]


def _list_runs() -> list[str]:
    root = _results_root()
    if not root.is_dir():
        return []
    runs = [
        p.name
        for p in sorted(root.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True)
        if p.is_dir() and (p / "summary.json").is_file()
    ]
    return runs


def _load_summary(run_id: str) -> dict[str, Any] | None:
    path = _results_root() / run_id / "summary.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("load summary failed %s: %s", path, exc)
        return None


def _load_jsonl(path: Path, *, limit: int = 50) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
            if len(rows) >= limit:
                break
    return rows


def _fmt_score(v: Any) -> str:
    if v is None:
        return "—"
    try:
        return f"{float(v):.4f}"
    except (TypeError, ValueError):
        return str(v)


def summary_to_markdown(summary: dict[str, Any] | None, *, ragas_error: str | None = None) -> str:
    if not summary:
        return "_暂无 summary。_"

    lines = [
        f"## Run `{summary.get('run_id', '')}`",
        "",
        f"- **时间**: {summary.get('created_at', '—')}",
        f"- **Mode**: `{summary.get('mode', '—')}`",
        f"- **Profile**: `{summary.get('profile', '—')}`",
        f"- **数据集**: `{summary.get('dataset', '—')}`",
        f"- **样本数**: {summary.get('sample_count', '—')}",
        "",
    ]

    err = ragas_error or (summary.get("config") or {}).get("ragas_error")
    if err:
        lines.extend([f"> ⚠️ RAGAS 错误: `{err}`", ""])

    cfg = summary.get("config") or {}
    eval_tenant = cfg.get("eval_tenant_id")
    ds_tenant = cfg.get("dataset_tenant_id")
    if eval_tenant:
        remapped = (
            f"（数据集 preferred=`{ds_tenant}`）"
            if ds_tenant and ds_tenant != eval_tenant
            else ""
        )
        lines.extend([f"- **检索 tenant**: `{eval_tenant}`{remapped}", ""])

    metrics = summary.get("metrics") or {}
    lines.append("### RAGAS metrics (mean)")
    lines.append("")
    if metrics:
        lines.append("| Metric | Score |")
        lines.append("| --- | --- |")
        for name, score in sorted(metrics.items()):
            lines.append(f"| `{name}` | {_fmt_score(score)} |")
    else:
        lines.append("_无 RAGAS 指标（retrieval-only / 未安装 eval 依赖 / 无可用样本）。_")

    ir_metrics = summary.get("ir_metrics") or {}
    if ir_metrics:
        lines.extend(["", "### IR metrics", ""])
        lines.append("| Metric | Score |")
        lines.append("| --- | --- |")
        for name, score in sorted(ir_metrics.items()):
            lines.append(f"| `{name}` | {_fmt_score(score)} |")

    failures = summary.get("failures") or {}
    lines.extend(["", "### Failures", ""])
    if failures:
        for key, count in failures.items():
            lines.append(f"- **{key}**: {count}")
    else:
        lines.append("_无失败统计。_")

    latency = summary.get("latency") or {}
    if latency:
        lines.extend(["", "### Latency (ms)", ""])
        for key, val in latency.items():
            lines.append(f"- **{key}**: {val}")

    return "\n".join(lines)


def failures_to_markdown(run_id: str, *, limit: int = 20) -> str:
    rows = _load_jsonl(_results_root() / run_id / "failures.jsonl", limit=limit)
    if not rows:
        return "_无 failure 记录（或文件不存在）。_"
    parts = [f"共展示 {len(rows)} 条（上限 {limit}）", ""]
    for i, row in enumerate(rows, 1):
        q = (row.get("question") or "")[:120]
        parts.append(
            f"### {i}. `{row.get('id', '?')}` · `{row.get('failure_type', '?')}`\n"
            f"- Q: {q}\n"
            f"- error: `{row.get('error') or '—'}`\n"
        )
    return "\n".join(parts)


def details_to_table(run_id: str, *, limit: int = 30) -> list[list[Any]]:
    rows = _load_jsonl(_results_root() / run_id / "details.jsonl", limit=limit)
    table: list[list[Any]] = []
    for row in rows:
        scores = row.get("metric_scores") or {}
        score_s = ", ".join(f"{k}={_fmt_score(v)}" for k, v in sorted(scores.items())[:4])
        table.append(
            [
                row.get("id", ""),
                (row.get("question") or "")[:80],
                (row.get("answer") or "")[:80],
                "Y" if row.get("retrieval_empty") else "",
                "Y" if row.get("error") else "",
                score_s or "—",
            ]
        )
    return table


def _refresh_run_choices() -> gr.Dropdown:
    runs = _list_runs()
    return gr.Dropdown(choices=runs, value=runs[0] if runs else None)


async def run_evaluation(
    dataset: str,
    mode: str,
    profile: str,
    limit: float,
    config_dir: str,
    data_dir: str,
    tenant_id: str,
) -> tuple[str, str, str, str, list[list[Any]], gr.Dropdown]:
    """执行一次评测并刷新历史列表。"""
    if not _run_lock.acquire(blocking=False):
        msg = "⚠️ 已有评测在运行，请等待完成后再试。"
        return msg, msg, "", "", [], _refresh_run_choices()

    try:
        from knowledge.rag.evaluation.run import run_rag_eval

        lim = int(limit) if limit and float(limit) > 0 else None
        dataset_path = dataset.strip() or DEFAULT_DATASET
        if not Path(dataset_path).is_absolute():
            dataset_path = str(_repo_path(*Path(dataset_path).parts))

        if not Path(dataset_path).is_file():
            err = f"❌ 数据集不存在: {dataset_path}"
            return err, err, "", "", [], _refresh_run_choices()

        mode_norm = "retrieval_only" if mode == "retrieval_only" else "full"
        profile_norm = "production" if profile == "production" else "dev"
        run_id = datetime.now(timezone.utc).strftime("eval-%Y%m%d-%H%M%S")
        tenant_override = (tenant_id or "").strip() or None

        logger.info(
            "start rag eval dataset=%s mode=%s profile=%s limit=%s run_id=%s tenant=%s",
            dataset_path,
            mode_norm,
            profile_norm,
            lim,
            run_id,
            tenant_override or "(auto)",
        )
        started = datetime.now(timezone.utc)

        # run_rag_eval 本身是 async；在 Gradio 事件循环中直接 await
        result = await run_rag_eval(
            dataset_path=dataset_path,
            mode=mode_norm,  # type: ignore[arg-type]
            profile=profile_norm,  # type: ignore[arg-type]
            run_id=run_id,
            sample_limit=lim,
            config_dir=config_dir.strip() or "config",
            data_dir=data_dir.strip() or "var/data",
            tenant_id=tenant_override,
        )

        elapsed = (datetime.now(timezone.utc) - started).total_seconds()
        summary = result.get("summary") or {}
        run_id = str(result.get("run_id") or summary.get("run_id") or "")
        out_dir = result.get("output_dir") or ""
        ragas_error = result.get("ragas_error")
        used_tenant = result.get("eval_tenant_id") or (summary.get("config") or {}).get(
            "eval_tenant_id"
        )

        status_md = (
            f"✅ **完成** · run_id=`{run_id}` · 耗时 {elapsed:.1f}s\n\n"
            f"- 输出目录: `{out_dir}`\n"
            f"- 检索 tenant: `{used_tenant or '—'}`\n"
            f"- 可到「历史结果」查看同次 run（列表已刷新）\n"
        )
        if ragas_error:
            status_md += f"- RAGAS 警告: `{ragas_error}`\n"

        summary_md = summary_to_markdown(summary, ragas_error=ragas_error)
        fail_md = failures_to_markdown(run_id) if run_id else "_无 run_id_"
        details = details_to_table(run_id) if run_id else []
        report_md = ""
        report_path = _results_root() / run_id / "report.md"
        if report_path.is_file():
            report_md = report_path.read_text(encoding="utf-8")

        return (
            status_md,
            summary_md,
            fail_md,
            report_md or summary_md,
            details,
            _refresh_run_choices(),
        )
    except Exception as exc:
        logger.exception("rag eval UI failed")
        err = f"❌ 评测失败: `{type(exc).__name__}: {exc}`"
        return err, err, "", "", [], _refresh_run_choices()
    finally:
        # 仅在本协程持有锁时释放（acquire 失败时不得 release）
        if _run_lock.locked():
            _run_lock.release()


def load_history_run(run_id: str) -> tuple[str, str, str, list[list[Any]]]:
    if not run_id:
        empty = "_请选择一次历史 run。_"
        return empty, empty, "", []
    summary = _load_summary(run_id)
    return (
        summary_to_markdown(summary),
        failures_to_markdown(run_id),
        (
            (_results_root() / run_id / "report.md").read_text(encoding="utf-8")
            if (_results_root() / run_id / "report.md").is_file()
            else summary_to_markdown(summary)
        ),
        details_to_table(run_id),
    )


def build_ui() -> gr.Blocks:
    datasets = _list_datasets()
    default_ds = DEFAULT_DATASET if DEFAULT_DATASET in datasets else (datasets[0] if datasets else "")

    with gr.Blocks(title="RAGAS Eval") as demo:
        gr.Markdown(
            "# RAG / RAGAS 评测\n"
            "独立于 Agent 对话界面。默认跑 pipeline + 可选 RAGAS 指标，"
            "结果写入 `agent_eval/results/rag/<run_id>/`。"
        )

        with gr.Tab("运行评测"):
            with gr.Row():
                dataset_dd = gr.Dropdown(
                    label="数据集 (golden JSONL)",
                    choices=datasets,
                    value=default_ds,
                    allow_custom_value=True,
                )
                mode_dd = gr.Dropdown(
                    label="Mode",
                    choices=["full", "retrieval_only"],
                    value="full",
                    info="full=检索+生成+RAGAS；retrieval_only=仅检索指标",
                )
                profile_dd = gr.Dropdown(
                    label="Chat profile",
                    choices=["dev", "production"],
                    value="dev",
                )
                limit_num = gr.Number(
                    label="样本上限 (0=全部)",
                    value=5,
                    precision=0,
                    minimum=0,
                )
            with gr.Row():
                config_tb = gr.Textbox(label="config_dir", value="config")
                data_tb = gr.Textbox(label="data_dir", value="var/data")
                tenant_tb = gr.Textbox(
                    label="tenant_id（空=自动）",
                    value="",
                    info="golden 的 default 若无索引，会自动 remap 到清单中有文档的租户",
                )
            run_btn = gr.Button("开始评测", variant="primary")
            status_md = gr.Markdown("就绪。建议首次用小 limit（如 3–5）验证。")

            with gr.Accordion("Summary", open=True):
                summary_md = gr.Markdown()
            with gr.Accordion("Failures", open=False):
                fail_md = gr.Markdown()
            with gr.Accordion("Report (markdown)", open=False):
                report_md = gr.Markdown()
            details_df = gr.Dataframe(
                headers=["id", "question", "answer", "empty", "error", "scores"],
                label="Details (preview)",
                interactive=False,
                wrap=True,
            )

        with gr.Tab("历史结果"):
            with gr.Row():
                run_dd = gr.Dropdown(
                    label="Run ID",
                    choices=_list_runs(),
                    value=None,
                    interactive=True,
                )
                refresh_btn = gr.Button("刷新列表")
                load_btn = gr.Button("加载", variant="primary")

            hist_summary = gr.Markdown()
            with gr.Accordion("Failures", open=False):
                hist_fail = gr.Markdown()
            with gr.Accordion("Report", open=False):
                hist_report = gr.Markdown()
            hist_details = gr.Dataframe(
                headers=["id", "question", "answer", "empty", "error", "scores"],
                label="Details (preview)",
                interactive=False,
                wrap=True,
            )

            def _do_refresh():
                runs = _list_runs()
                return gr.Dropdown(choices=runs, value=runs[0] if runs else None)

            refresh_btn.click(fn=_do_refresh, outputs=[run_dd])
            load_btn.click(
                fn=load_history_run,
                inputs=[run_dd],
                outputs=[hist_summary, hist_fail, hist_report, hist_details],
            )
            run_dd.change(
                fn=load_history_run,
                inputs=[run_dd],
                outputs=[hist_summary, hist_fail, hist_report, hist_details],
            )

        run_btn.click(
            fn=run_evaluation,
            inputs=[
                dataset_dd,
                mode_dd,
                profile_dd,
                limit_num,
                config_tb,
                data_tb,
                tenant_tb,
            ],
            outputs=[
                status_md,
                summary_md,
                fail_md,
                report_md,
                details_df,
                run_dd,
            ],
        )

        gr.Markdown(
            "---\n"
            "CLI 等价可调用 `knowledge/run_rag_eval.py` · "
            "依赖: `pip install -e '.[eval]'` · "
            f"默认端口 {DEFAULT_PORT}（对话 UI 一般为 7860）"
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
    env_port = os.environ.get("RAGAS_GRADIO_PORT") or os.environ.get("GRADIO_SERVER_PORT")
    if env_port:
        return int(env_port)
    preferred = DEFAULT_PORT
    free = _find_free_port(preferred)
    if free != preferred:
        print(
            f"端口 {preferred} 已被占用，改用 {free}。"
            f"可设置 RAGAS_GRADIO_PORT 或 --port。",
            file=sys.stderr,
        )
    return free


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="RAGAS Eval Gradio UI")
    parser.add_argument("--port", type=int, default=None, help=f"默认 {DEFAULT_PORT}")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
        stream=sys.stderr,
        force=True,
    )

    _local_bypass = "localhost,127.0.0.1,0.0.0.0,::1"
    os.environ["no_proxy"] = f"{_local_bypass},{os.environ.get('no_proxy', '')}"
    os.environ["NO_PROXY"] = f"{_local_bypass},{os.environ.get('NO_PROXY', '')}"

    demo = build_ui()
    port = _resolve_server_port(args.port)
    print(f"RAGAS Eval UI: http://localhost:{port}", file=sys.stderr)
    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False,
        show_error=True,
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    main()
