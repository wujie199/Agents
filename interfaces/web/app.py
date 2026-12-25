#!/usr/bin/env python3
"""Gradio 前端 — 对话 + 知识库上传 + 用户切换。

启动:
  cd /path/to/Agents
  pip install "gradio>=4.44" "huggingface-hub>=0.34.0,<1.0"
  python interfaces/web/app.py
  python interfaces/web/app.py --port 7861
  python interfaces/web/app.py --debug          # 详细日志（thinking / httpx 等）
  GRADIO_SERVER_PORT=7861 python interfaces/web/app.py

访问:
  http://localhost:7860（默认；若被占用会自动尝试下一端口）
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import tempfile
import uuid
import logging
from dataclasses import replace
from pathlib import Path
from typing import AsyncGenerator, Optional

_think_dbg = logging.getLogger("thinking_debug")

# ── 确保项目根在 sys.path ──
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from infra.infrastructure.observability.langfuse_config import init_langfuse_from_files

init_langfuse_from_files(str(REPO_ROOT))

_langfuse_log = logging.getLogger(__name__)
try:
    from infra.infrastructure.observability.langfuse_llm import langfuse_diagnostics

    _langfuse_log.info(langfuse_diagnostics())
except Exception:
    pass

# ── 页面加载性能埋点（写入 .cursor/debug-b68651.log） ──
_PERF_LOG_PATH = REPO_ROOT / ".cursor" / "debug-b68651.log"


def _web_perf_log(event: str, timings: dict, **extra) -> None:
    import time

    entry = {
        "sessionId": "b68651",
        "runId": "page-load",
        "location": "interfaces.web",
        "message": event,
        "data": {**timings, **extra},
        "timestamp": int(time.time() * 1000),
    }
    try:
        _PERF_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(_PERF_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


import gradio as gr

# ── 后端核心模块直调 ──
from contracts.domain.context import RequestContext
from agents.acl_resolve import resolve_request_acl
from agents.context_factory import (
    dev_stack_is_initialized,
    get_or_build_shared_dev_context,
    refresh_shared_dev_vector_port,
)
from memory.application.memory_bootstrap import bootstrap_memory_runtime
from orchestration.chat.chat_config import load_chat_config
from orchestration.chat.chat_service import (
    ChatSessionHandle,
    execute_chat_turn,
    stream_chat_turn_events,
)
from orchestration.chat.chat_langgraph import create_chat_langgraph_session_async
from agents.roles.react_loop import end_agent_session
from interfaces.web.memory_commands import try_handle_memory_slash_command
from interfaces.web.observability_panel import (
    begin_turn_observability,
    collect_turn_observability,
    format_observability_markdown,
)

# ── RAG 建库（懒加载，仅在上传文件时才 import） ──


# ── 全局配置 ──
CONFIG_DIR = str(REPO_ROOT / "config")
DATA_DIR = str(REPO_ROOT / "var" / "data")
DEFAULT_DATA_DIR = str(REPO_ROOT / "var" / "data" / "rag_offline")
PROFILE = "dev"
ENGINE = "langgraph"


# ══════════════════════════════════════════════════════════
# RAG 检索结果格式化
# ══════════════════════════════════════════════════════════

def _format_perf_waterfall(perf: dict) -> str:
    """将 perf 事件格式化为 Markdown waterfall 图。"""
    total = perf.get("total_ms") or 0
    if total <= 0:
        return ""

    max_bar = 40  # 最大条形长度

    def bar(ms: float | None) -> str:
        if ms is None:
            return "─"
        ratio = min(ms / max(total, 1), 1.0)
        return "█" * max(1, int(ratio * max_bar))

    def fmt(ms: float | None) -> str:
        if ms is None:
            return "  N/A"
        if ms < 1000:
            return f"{ms:6.0f}ms"
        return f"{ms/1000:5.1f}s "

    rows = [
        ("会话获取", perf.get("session_ms")),
        ("Prepare", perf.get("prepare_ms")),
        ("首thinking", perf.get("thinking_first_ms")),
        ("TTFT", perf.get("ttft_ms")),
        ("思考持续", perf.get("thinking_duration_ms")),
        ("LLM流式", perf.get("llm_stream_ms")),
        ("流式总", perf.get("stream_total_ms")),
        ("端到端", perf.get("total_ms")),
    ]

    lines = ["\n\n---\n**⏱ 性能分析**\n"]
    lines.append("| 阶段 | 耗时 | 可视化 |")
    lines.append("|------|------|--------|")
    for label, ms in rows:
        lines.append(f"| {label} | {fmt(ms)} | {bar(ms)} |")

    # 摘要指标
    extras = []
    tc = perf.get("token_count")
    if tc:
        extras.append(f"{tc} tokens")
    tps = perf.get("tokens_per_sec")
    if tps:
        extras.append(f"{tps} tok/s")
    tchars = perf.get("thinking_chars")
    if tchars:
        extras.append(f"思考 {tchars} 字")
    cchars = perf.get("content_chars")
    if cchars:
        extras.append(f"输出 {cchars} 字")
    if extras:
        lines.append(f"\n📊 {' · '.join(extras)}")

    return "\n".join(lines)


def _format_rag_markdown(evidences: list[dict]) -> str:
    """将 evidences_summary 列表格式化为 Markdown（区分知识库 / 联网）。"""
    if not evidences:
        return ""
    rag_items = [ev for ev in evidences if ev.get("source", "rag") != "web"]
    web_items = [ev for ev in evidences if ev.get("source") == "web"]
    parts: list[str] = []
    if rag_items:
        lines = ["#### 📚 RAG 知识库\n"]
        for i, ev in enumerate(rag_items, 1):
            score = float(ev.get("score") or 0)
            citation = ev.get("citation", "")
            preview = ev.get("content_preview", "")
            score_bar = "█" * int(score * 10) + "░" * (10 - int(score * 10))
            lines.append(f"**{i}.** [{score_bar}] `{score:.2f}`")
            if citation:
                lines.append(f"　来源: {citation}")
            if preview:
                lines.append(f"　> {preview}")
            lines.append("")
        parts.append("\n".join(lines))
    if web_items:
        lines = ["#### 🌐 联网检索\n"]
        for i, ev in enumerate(web_items, 1):
            citation = ev.get("citation", "")
            preview = ev.get("content_preview", "")
            lines.append(f"**{i}.**")
            if citation:
                lines.append(f"　链接: {citation}")
            if preview:
                lines.append(f"　> {preview}")
            lines.append("")
        parts.append("\n".join(lines))
    return "\n".join(parts)


async def poll_stream_task(task: asyncio.Task, timeout: float) -> tuple[str, Any]:
    """等待下一条流事件。脉冲超时只返回 pending，不取消正在进行的生成。"""
    done, _pending = await asyncio.wait({task}, timeout=timeout)
    if not done:
        return "pending", None
    try:
        return "event", task.result()
    except StopAsyncIteration:
        return "stop", None


def _format_recall_preview_lines(preview: str, strategy: str) -> list[str]:
    """格式化会话回忆预览（meta 策略按行倒序展示）。"""
    text = (preview or "").strip()
    if not text:
        return []
    lines = text.splitlines()
    if lines and lines[0].startswith("【") and lines[0].endswith("】"):
        lines = lines[1:]
    body_lines = [ln.strip() for ln in lines if ln.strip()]
    if strategy in ("meta_recent", "browse"):
        return body_lines
    return body_lines[:3]


def _format_memory_markdown(memory_summary: dict) -> str:
    """将记忆组件命中摘要格式化为 Markdown。"""
    if not memory_summary:
        return ""
    recall_hit = memory_summary.get("recall_hit")
    skill_hit = memory_summary.get("skill_hit")
    l4_hit = memory_summary.get("l4_hit")
    recall_strategy = str(memory_summary.get("recall_strategy") or "")
    lines = ["#### 🧠 记忆组件\n"]
    if recall_hit:
        lines.append("- ✅ 会话回忆")
        if recall_strategy in ("meta_recent", "browse"):
            lines.append(f"  - 策略: `{recall_strategy}` · 按时间倒序")
        preview = memory_summary.get("recall_preview", "")
        for row in _format_recall_preview_lines(preview, recall_strategy):
            lines.append(f"  - `{row}`")
    else:
        lines.append("- ⬜ 会话回忆")
    if skill_hit:
        lines.append("- ✅ 技能检索")
        preview = memory_summary.get("skill_preview", "")
        if preview:
            lines.append(f"  > {preview[:200]}")
    else:
        lines.append("- ⬜ 技能检索")
    if l4_hit:
        lines.append("- ✅ 用户画像")
        preview = memory_summary.get("l4_preview", "")
        if preview:
            lines.append(f"  > {preview[:200]}")
    else:
        lines.append("- ⬜ 用户画像")

    # GraphState / Hermes 工作记忆（merge_memory_summary_with_state 并入）
    hermes_bits: list[str] = []
    intent = memory_summary.get("retrieval_intent")
    if intent:
        hermes_bits.append(f"- **检索意图**: `{intent}`")
    task_kind = str(memory_summary.get("task_kind") or "").strip()
    if task_kind:
        one_step = "能一步做完" if memory_summary.get("one_step", True) else "需要分步"
        hermes_bits.append(f"- **任务类型**: `{task_kind}` · {one_step}")
    complexity_reason = str(memory_summary.get("complexity_reason") or "").strip()
    if complexity_reason and task_kind == "complex":
        hermes_bits.append(f"- **复杂原因**: `{complexity_reason}`")
    task_steps = memory_summary.get("task_steps") or []
    if task_kind == "complex" and task_steps:
        step_text = " → ".join(
            str(step.get("action") or "") for step in task_steps if isinstance(step, dict)
        )
        if step_text:
            hermes_bits.append(f"- **任务计划**: {step_text}")
    rag_grade = memory_summary.get("rag_grade")
    if rag_grade:
        hermes_bits.append(f"- **RAG 分级**: `{rag_grade}`")
    web_reason = memory_summary.get("web_trigger_reason")
    if web_reason and web_reason not in ("not_considered",):
        hermes_bits.append(f"- **外搜触发**: `{web_reason}`")
    if recall_strategy and recall_strategy != "none":
        hermes_bits.append(f"- **回忆策略**: `{recall_strategy}`")
    recall_scope = memory_summary.get("recall_scope")
    if recall_scope and recall_strategy in ("meta_recent", "browse", "semantic"):
        hermes_bits.append(f"- **回忆范围**: `{recall_scope}`")
    path = memory_summary.get("memory_path")
    gen_mode = str(memory_summary.get("generation_mode") or "").strip()
    if gen_mode == "react":
        hermes_bits.append("- **生成模式**: `react` · 按计划调用工具")
    elif gen_mode == "pipeline" or intent in (
        "knowledge",
        "recall",
        "chitchat",
    ):
        hermes_bits.append("- **生成模式**: `pipeline` · 简单任务直接完成")
    elif path:
        path_label = (
            "工具已注册（仅行动意图使用）"
            if path == "path_b"
            else "无记忆工具"
        )
        hermes_bits.append(f"- **记忆路径**: `{path}` · {path_label}")
    if path and gen_mode:
        hermes_bits.append(f"- **工具注册**: `{path}`")
    if "l0_applied" in memory_summary:
        hermes_bits.append(
            "- **L0 压缩**: "
            + ("✅ 已触发" if memory_summary.get("l0_applied") else "⬜ 未触发")
        )
    pending = memory_summary.get("pending_remember")
    if pending:
        hermes_bits.append(f"- **待写入 L1**: {str(pending)[:200]}")
    deltas = memory_summary.get("pending_memory_delta")
    if isinstance(deltas, list) and deltas:
        hermes_bits.append(f"- **pending delta 数**: {len(deltas)}")
        for d in deltas[:3]:
            if isinstance(d, dict):
                hermes_bits.append(
                    f"  - `{d.get('key')}` = {str(d.get('value', ''))[:80]}"
                    + (" (HITL)" if d.get("require_hitl") else "")
                )
    hermes_mode = memory_summary.get("session_search_default_hermes_mode")
    if hermes_mode:
        hermes_bits.append(f"- **session_search 默认模式**: `{hermes_mode}`")
    if hermes_bits:
        lines.append("\n#### 🔗 Hermes 工作记忆\n")
        lines.extend(hermes_bits)

    lines.append("")
    return "\n".join(lines)


def _format_retrieval_markdown(
    evidences: list[dict], memory_summary: dict | None = None,
) -> str:
    """合并 RAG + 记忆组件的检索结果为统一 Markdown。"""
    rag_md = _format_rag_markdown(evidences)
    mem_md = _format_memory_markdown(memory_summary or {})
    if not rag_md and not mem_md:
        return ""
    parts = ["### 🔍 检索结果\n"]
    if rag_md:
        parts.append(rag_md)
    if mem_md:
        parts.append(mem_md)
    return "\n".join(parts)


def _sanitize_road_svg(svg: str) -> str:
    """去掉 script / on* 事件，降低 SVG 注入风险。"""
    import re

    text = svg or ""
    text = re.sub(r"<script\b[^>]*>[\s\S]*?</script>", "", text, flags=re.I)
    text = re.sub(r"\son[a-z]+\s*=\s*(\"[^\"]*\"|'[^']*'|[^\s>]+)", "", text, flags=re.I)
    return text.strip()


def _chat_stream_drawing_json(event: dict) -> str:
    """把后端 drawing 事件转成 on_chat 能识别的 JSON，避免图纸在流里被丢掉。"""
    return json.dumps(
        {
            "type": "drawing",
            "svg": event.get("svg") or "",
            "summary": event.get("summary") or "",
            "road_type": event.get("road_type") or "",
        },
        ensure_ascii=False,
    )


def _format_road_drawing_html(drawing: dict) -> str:
    """将 draw_road 事件渲染为可滚动 CAD 图纸卡片（HTML）。"""
    svg = _sanitize_road_svg(str(drawing.get("svg") or ""))
    if "<svg" not in svg.lower():
        return ""
    summary = str(drawing.get("summary") or "").strip()
    road_type = str(drawing.get("road_type") or "").strip()
    title = summary or (f"道路平面图（{road_type}）" if road_type else "道路平面图")
    # Chatbot 会剥掉 SVG 的 viewBox，内联图纸会被裁成默认 300×150。
    # 改成 data URI 图片，浏览器按原始 viewBox 完整绘制。
    import base64
    from html import escape

    safe_title = escape(title)
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return (
        f'<details open><summary>🛣️ {safe_title}</summary>'
        f'<div style="max-width:100%;overflow:auto;border:1px solid #ddd;'
        f'border-radius:8px;padding:8px;background:#0b1220;margin:8px 0;">'
        f'<img alt="{safe_title}" src="data:image/svg+xml;base64,{encoded}" '
        f'style="display:block;width:100%;height:auto;" />'
        f"</div></details>"
    )


def _format_sidebar_markdown(
    evidences: list[dict],
    memory_summary: dict | None,
    *,
    perf_waterfall: str = "",
    observability_md: str = "",
) -> str:
    """检索结果 + 性能 + 运行监控（同屏）。"""
    base = _format_retrieval_markdown(evidences, memory_summary)
    return base + (perf_waterfall or "") + (observability_md or "")


def _collect_web_observability_md(
    handle: ChatSessionHandle,
    session_id: str,
) -> str:
    try:
        snap = collect_turn_observability(handle.run_ctx, session_id)
        return format_observability_markdown(snap)
    except Exception:
        return ""


# ══════════════════════════════════════════════════════════
# 会话管理：每个 (tenant, user, session) 对应一个 ChatSessionHandle
# ══════════════════════════════════════════════════════════

_sessions: dict[str, ChatSessionHandle] = {}
_session_chat_locks: dict[str, asyncio.Lock] = {}
_chat_cfg = None
_archive_db = None
_MESSAGE_COLS = [
    "message_id",
    "session_id",
    "role",
    "content",
    "ts",
    "token_count",
    "metadata_json",
]


def _get_archive_db():
    """历史加载专用：只开 L2 SQLite，不走 LangGraph / 向量 reindex。"""
    global _archive_db
    if _archive_db is None:
        from memory.adapters.config_loader import load_memory_config
        from memory.adapters.archive_factory import build_archive_db

        mem_cfg = load_memory_config(f"{CONFIG_DIR}/memory.yml")
        _archive_db = build_archive_db(mem_cfg, data_dir=DATA_DIR)
    return _archive_db


async def _session_belongs_to(
    session_id: str, tenant_id: str, user_id: str
) -> bool:
    """会话是否归属当前租户+用户；不存在则 False。"""
    state = await _session_access_state(session_id, tenant_id, user_id)
    return state == "owned"


async def _session_access_state(
    session_id: str, tenant_id: str, user_id: str
) -> str:
    """返回 missing | owned | foreign。"""
    sid = (session_id or "").strip()
    tid = (tenant_id or "").strip()
    uid = (user_id or "").strip()
    if not sid or not tid or not uid:
        return "foreign"
    db = _get_archive_db()
    rows = await db.select_many(
        "sessions",
        ["session_id", "tenant_id", "user_id"],
        where={"session_id": sid},
        limit=1,
    )
    if not rows:
        return "missing"
    row = rows[0]
    if (
        str(row.get("tenant_id") or "") == tid
        and str(row.get("user_id") or "") == uid
    ):
        return "owned"
    return "foreign"


async def _reject_foreign_session_message(
    tenant_id: str, user_id: str, session_id: str
) -> str | None:
    """他人会话不可发消息；返回面向用户的错误文案，允许则 None。"""
    tid = (tenant_id or "").strip()
    uid = (user_id or "").strip()
    sid = (session_id or "").strip()
    if not tid or not uid or not sid:
        return "请填写完整的租户 ID / 用户 ID / 会话 ID"
    state = await _session_access_state(sid, tid, uid)
    if state != "foreign":
        return None
    db = _get_archive_db()
    rows = await db.select_many(
        "sessions",
        ["tenant_id", "user_id"],
        where={"session_id": sid},
        limit=1,
    )
    owner = ""
    if rows:
        owner = f"{rows[0].get('tenant_id')}/{rows[0].get('user_id')}"
    return (
        f"会话 `{sid}` 属于其他用户"
        + (f"（{owner}）" if owner else "")
        + "，请新建会话 ID 后再对话（勿共用他人 session_id）。"
    )


async def _fetch_recent_session_messages(
    session_id: str,
    *,
    tenant_id: str,
    user_id: str,
    fetch_limit: int = 500,
) -> list[dict]:
    """按 session + 租户 + 用户加载历史；身份不匹配或无会话 → 空列表。"""
    if not await _session_belongs_to(session_id, tenant_id, user_id):
        return []
    db = _get_archive_db()
    rows = await db.select_many(
        "messages",
        _MESSAGE_COLS,
        where={"session_id": session_id},
        order_by="ts DESC",
        limit=fetch_limit,
    )
    rows.reverse()
    return rows


def _rows_to_chatbot_history(rows: list[dict]) -> list[dict]:
    history: list[dict] = []
    for row in rows:
        role = row.get("role")
        content = row.get("content", "")
        if role in ("user", "assistant") and content:
            history.append({"role": role, "content": content})
    return history


def _session_chat_lock(tenant_id: str, user_id: str, session_id: str) -> asyncio.Lock:
    key = f"{tenant_id}:{user_id}:{session_id}"
    if key not in _session_chat_locks:
        _session_chat_locks[key] = asyncio.Lock()
    return _session_chat_locks[key]


import time


async def _background_vector_reindex(handle: ChatSessionHandle) -> None:
    """首屏预热后后台补跑向量 reindex，避免阻塞 session_status 更新。"""
    from memory.adapters.config_loader import load_memory_config
    from memory.application.memory_bootstrap import bootstrap_session_vectors
    # #region agent log
    from utils.debug_session_log import agent_dbg

    agent_dbg(
        "E",
        "interfaces/web/app.py:_background_vector_reindex",
        "reindex_start",
        {"session_id": handle.run_ctx.request.session_id},
    )
    # #endregion

    t0 = time.perf_counter()
    try:
        mem_cfg = load_memory_config(f"{CONFIG_DIR}/memory.yml")
        memory = handle.run_ctx.require_memory()
        result = await bootstrap_session_vectors(memory, handle.run_ctx.request, mem_cfg)
        handle._vector_reindex_done = True
        _elapsed = round((time.perf_counter() - t0) * 1000, 1)
        # #region agent log
        agent_dbg(
            "E",
            "interfaces/web/app.py:_background_vector_reindex",
            "reindex_done",
            {"elapsed_ms": _elapsed, "result_keys": list((result or {}).keys())[:8]},
        )
        # #endregion
        _web_perf_log(
            "vector_reindex_background",
            {"elapsed_ms": _elapsed},
            session_id=handle.run_ctx.request.session_id,
            result=result,
        )
    except Exception as exc:
        _elapsed = round((time.perf_counter() - t0) * 1000, 1)
        # #region agent log
        agent_dbg(
            "E",
            "interfaces/web/app.py:_background_vector_reindex",
            "reindex_error",
            {"elapsed_ms": _elapsed, "error": str(exc)[:120]},
        )
        # #endregion
        _web_perf_log(
            "vector_reindex_background_error",
            {"elapsed_ms": _elapsed},
            session_id=handle.run_ctx.request.session_id,
            error=str(exc)[:200],
        )


async def _get_or_create_session(
    tenant_id: str,
    user_id: str,
    session_id: str,
    *,
    skip_vector_reindex: bool = False,
) -> ChatSessionHandle:
    """获取或创建 ChatSessionHandle（复用 chat_server.py 的 ChatSessionRegistry 逻辑）。"""
    global _chat_cfg
    key = f"{tenant_id}:{user_id}:{session_id}"
    if key in _sessions:
        return _sessions[key]

    t0 = time.perf_counter()
    timings: dict[str, float] = {}

    t_cfg = time.perf_counter()
    if _chat_cfg is None:
        _chat_cfg = load_chat_config(CONFIG_DIR, profile=PROFILE)
    timings["load_chat_config_ms"] = round((time.perf_counter() - t_cfg) * 1000, 1)

    t_ctx = time.perf_counter()
    stack_reused = dev_stack_is_initialized()
    request = RequestContext(
        tenant_id=tenant_id,
        user_id=user_id,
        session_id=session_id,
        trace_id=uuid.uuid4().hex,
        channel="web",
        acl=resolve_request_acl(
            tenant_id, user_id, "web", config_dir=CONFIG_DIR
        ),
    )
    run_ctx = get_or_build_shared_dev_context(
        request, config_dir=CONFIG_DIR, data_dir=DATA_DIR
    )
    timings["build_run_context_ms"] = round((time.perf_counter() - t_ctx) * 1000, 1)
    timings["shared_dev_stack_reused"] = stack_reused

    t_boot = time.perf_counter()
    await bootstrap_memory_runtime(
        run_ctx,
        data_dir=DATA_DIR,
        config_dir=CONFIG_DIR,
        profile=PROFILE,
        skip_vector_reindex=skip_vector_reindex,
    )
    timings["bootstrap_ms"] = round((time.perf_counter() - t_boot) * 1000, 1)

    t_lg = time.perf_counter()
    handle = ChatSessionHandle(run_ctx=run_ctx, chat_cfg=_chat_cfg)
    handle.lg_session = await create_chat_langgraph_session_async(
        run_ctx, chat_cfg=_chat_cfg
    )
    handle._vector_reindex_done = not skip_vector_reindex
    timings["langgraph_session_ms"] = round((time.perf_counter() - t_lg) * 1000, 1)
    timings["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    _sessions[key] = handle
    _web_perf_log(
        "session_warmup",
        timings,
        session_id=session_id,
        skip_vector_reindex=skip_vector_reindex,
    )
    return handle


async def _end_session(tenant_id: str, user_id: str, session_id: str) -> None:
    """结束会话并释放资源。"""
    key = f"{tenant_id}:{user_id}:{session_id}"
    handle = _sessions.pop(key, None)
    if handle is None:
        return
    try:
        await end_agent_session(handle.run_ctx, chat_cfg=handle.chat_cfg)
    except Exception:
        pass


# ══════════════════════════════════════════════════════════
# 对话逻辑（流式 yield）
# ══════════════════════════════════════════════════════════

async def chat_stream(
    message: str,
    history: list,
    tenant_id: str,
    user_id: str,
    session_id: str,
) -> AsyncGenerator[tuple[str, str], None]:
    """流式对话：yield (accumulated_text, rag_markdown)，Gradio 自动追加到消息气泡。

    支持事件类型:
      - meta: RAG 检索元信息
      - thinking: 推理模型思考过程（渲染为可折叠块）
      - delta: 正式输出 token
      - done: 完成信号
      - perf: 全链路性能计时（waterfall）
    """
    if not message.strip():
        yield "请输入内容", ""
        return

    deny = await _reject_foreign_session_message(tenant_id, user_id, session_id)
    if deny:
        yield deny, ""
        return

    # ── 全链路计时起点 ──
    t_total_start = time.perf_counter()
    t_session_start = time.perf_counter()
    # #region agent log
    from utils.debug_session_log import agent_dbg

    _sess_key = f"{tenant_id}:{user_id}:{session_id}"
    _sess_hit = _sess_key in _sessions
    agent_dbg(
        "A",
        "interfaces/web/app.py:chat_stream",
        "turn_start",
        {
            "session_cache_hit": _sess_hit,
            "msg_chars": len(message.strip()),
        },
    )
    # #endregion
    try:
        handle = await _get_or_create_session(tenant_id, user_id, session_id)
    except PermissionError as exc:
        yield f"无法使用该会话：{exc}", ""
        return
    t_session_ms = (time.perf_counter() - t_session_start) * 1000
    # #region agent log
    agent_dbg(
        "A",
        "interfaces/web/app.py:chat_stream",
        "session_ready",
        {
            "session_ms": round(t_session_ms, 1),
            "session_cache_hit": _sess_hit,
            "vector_reindex_done": bool(
                getattr(handle, "_vector_reindex_done", False)
            ),
        },
    )
    # #endregion
    begin_turn_observability(handle.run_ctx)
    # 若用户在页面预热完成前就发问：在此等待同一把预热锁
    try:
        from knowledge.rag.application.retrieval.vector_warmup import (
            ensure_rag_vector_warm,
            get_rag_vector_warmup_status,
        )

        st = get_rag_vector_warmup_status()
        if st.get("phase") == "running" or st.get("task_running"):
            yield (
                json.dumps(
                    {
                        "type": "status",
                        "text": "⏳ 等待向量索引预热完成后检索…",
                    },
                    ensure_ascii=False,
                ),
                "",
            )
        await ensure_rag_vector_warm(handle.run_ctx, config_dir=CONFIG_DIR)
    except Exception:
        pass
    req = handle.run_ctx.request
    if req is not None and not getattr(req, "trace_id", None):
        req.trace_id = uuid.uuid4().hex

    slash_reply = await try_handle_memory_slash_command(handle.run_ctx, message)
    if slash_reply is not None:
        yield slash_reply, ""
        return

    # 会话就绪，通知前端
    yield json.dumps({"type": "status", "text": "🔍 会话就绪，内检知识库 / 记忆（按需联网）..."}, ensure_ascii=False), ""

    accumulated = ""
    thinking_acc = ""
    evidences_summary: list[dict] = []
    memory_summary: dict = {}

    # 计时标记
    t_stream_start = time.perf_counter()
    t_first_meta: float | None = None
    t_first_thinking: float | None = None
    t_first_delta: float | None = None
    t_last_event: float = t_stream_start
    t_done: float | None = None
    token_count = 0
    thinking_chunks = 0

    _ev_gen = None
    _event_task: asyncio.Task | None = None
    try:
        _ev_gen = stream_chat_turn_events(
            handle,
            message,
            engine=ENGINE,
            enable_rag=True,
            stream_mode="auto",
        )
        _LLM_EVENT_TIMEOUT = 120  # 秒，与 DashScope timeout 对齐
        _PULSE_INTERVAL = 3  # 秒，思考脉冲间隔
        _waiting_for_llm = False  # 等待首个 LLM 内容事件
        _pulse_dots = 0  # 脉冲动画阶段
        _idle_seconds = 0.0  # 累计等待秒数
        _pulse_label = "💭 正在推理"  # 可被 status 事件改写

        while True:
            # 等待 LLM 内容时用短超时刷脉冲。不能 wait_for 取消 __anext__，
            # 否则 ReAct 首轮非流式 tool_call 会被 3 秒脉冲掐断并卡死。
            timeout = _PULSE_INTERVAL if _waiting_for_llm else _LLM_EVENT_TIMEOUT
            if _event_task is None:
                _event_task = asyncio.create_task(_ev_gen.__anext__())
            state, payload = await poll_stream_task(_event_task, timeout)
            if state == "stop":
                _event_task = None
                break
            if state == "pending":
                if _waiting_for_llm:
                    _idle_seconds += _PULSE_INTERVAL
                    # 嵌套 ReAct 工具状态可能只写在 ctx 队列里，脉冲时顺带刷出
                    try:
                        from agents.observability.react_events import drain_ui_status_queue

                        for _st in drain_ui_status_queue(handle.run_ctx):
                            if _st:
                                _pulse_label = _st.rstrip("·.。…")
                    except Exception:
                        pass
                    if _idle_seconds >= _LLM_EVENT_TIMEOUT:
                        yield (
                            accumulated + "\n\n⏱️ LLM 响应超时（>120s 无事件），请检查网络或重试",
                            _format_retrieval_markdown(evidences_summary, memory_summary),
                        )
                        break
                    # yield 思考脉冲动画
                    _pulse_dots = (_pulse_dots % 3) + 1
                    dots = "·" * _pulse_dots
                    yield json.dumps(
                        {"type": "status", "text": f"{_pulse_label}{dots}"},
                        ensure_ascii=False,
                    ), ""
                    continue
                yield (
                    accumulated + "\n\n⏱️ LLM 响应超时（>120s 无事件），请检查网络或重试",
                    _format_retrieval_markdown(evidences_summary, memory_summary),
                )
                break
            _event_task = None
            _idle_seconds = 0.0  # 收到事件，重置

            event = json.loads(payload)
            etype = event.get("type")
            if etype == "status":
                status_text = str(event.get("text") or "").strip()
                if status_text:
                    _pulse_label = status_text.rstrip("·.。…")
                    _waiting_for_llm = True
                    _idle_seconds = 0.0
                    yield json.dumps(
                        {"type": "status", "text": status_text},
                        ensure_ascii=False,
                    ), ""
                continue
            if etype == "meta":
                t_first_meta = time.perf_counter()
                evidences_summary = event.get("evidences_summary") or []
                memory_summary = event.get("memory_summary") or {}
                # prepare 完成：按检索结果区分文案，避免姓名自述等也显示「RAG 检索完成」
                _waiting_for_llm = True
                _idle_seconds = 0.0
                ev_n = int(event.get("evidence_count") or 0)
                intent = str(
                    (memory_summary or {}).get("retrieval_intent")
                    or (handle.run_ctx.extra or {}).get("retrieval_intent")
                    or ""
                )
                if intent == "profile":
                    status_msg = "💬 已记录个人信息，正在回复..."
                    _pulse_label = "💬 正在回复"
                elif ev_n > 0:
                    status_msg = "📚 知识库检索完成，正在推理..."
                    _pulse_label = "💭 正在推理"
                else:
                    status_msg = "💭 准备完成，正在推理..."
                    _pulse_label = "💭 正在推理"
                yield json.dumps({"type": "status", "text": status_msg}, ensure_ascii=False), ""
            elif etype == "drawing":
                # LangGraph 已产出 SVG，必须原样交给 on_chat 插图纸卡片。
                # 后面的 status / delta / done 会由 on_chat 把图纸前缀拼回消息。
                _waiting_for_llm = True
                _idle_seconds = 0.0
                _pulse_label = "🛣️ 道路图已生成"
                yield _chat_stream_drawing_json(event), ""
            elif etype == "thinking":
                _waiting_for_llm = False
                if t_first_thinking is None:
                    t_first_thinking = time.perf_counter()
                    _think_dbg.debug(
                        "[THINK-6 Gradio] 收到首个 thinking 事件: text=%r",
                        event.get("text", "")[:50],
                    )
                thinking_chunks += 1
                thinking_acc += event.get("text", "")
                # 实时更新：thinking 折叠块 + 已有 content
                thinking_html = f"<thinking>\n{thinking_acc}\n</thinking>\n\n"
                yield thinking_html + accumulated, _format_retrieval_markdown(
                    evidences_summary, memory_summary
                )
            elif etype == "delta":
                _waiting_for_llm = False
                if t_first_delta is None:
                    t_first_delta = time.perf_counter()
                token_count += 1
                accumulated += event.get("text", "")
                # 如果有 thinking，在前面加折叠块
                if thinking_acc:
                    thinking_html = f"<thinking>\n{thinking_acc}\n</thinking>\n\n"
                    yield thinking_html + accumulated, _format_retrieval_markdown(
                        evidences_summary, memory_summary
                    )
                else:
                    yield accumulated, _format_retrieval_markdown(evidences_summary, memory_summary)
            elif etype == "done":
                t_done = time.perf_counter()
                # 确保最终文本完整
                final = event.get("assistant_text") or accumulated
                if thinking_acc:
                    thinking_html = f"<thinking>\n{thinking_acc}\n</thinking>\n\n"
                    final_display = thinking_html + final
                else:
                    final_display = final
                if len(final_display) > len(
                    (f"<thinking>\n{thinking_acc}\n</thinking>\n\n" if thinking_acc else "")
                    + accumulated
                ):
                    yield final_display, _format_retrieval_markdown(evidences_summary, memory_summary)
    except Exception as exc:
        t_done = time.perf_counter()
        yield accumulated + f"\n\n[错误] {exc}", _format_retrieval_markdown(evidences_summary, memory_summary)
    finally:
        if _event_task is not None and not _event_task.done():
            _event_task.cancel()
            try:
                await _event_task
            except (asyncio.CancelledError, StopAsyncIteration, Exception):
                pass
        if _ev_gen is not None:
            try:
                await _ev_gen.aclose()
                # #region agent log
                try:
                    import time as _t

                    payload = {
                        "sessionId": "2c1b27",
                        "hypothesisId": "H4",
                        "location": "web.app.chat_stream:aclose",
                        "message": "stream generator closed",
                        "data": {},
                        "timestamp": int(_t.time() * 1000),
                    }
                    with open(
                        "/Users/wujie/python/Agents/.cursor/debug-2c1b27.log",
                        "a",
                        encoding="utf-8",
                    ) as f:
                        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
                except Exception:
                    pass
                # #endregion
            except Exception:
                pass

    # ── 计算全链路 perf 指标 ──
    t_total_end = t_done or time.perf_counter()
    total_ms = (t_total_end - t_total_start) * 1000
    stream_total_ms = (t_total_end - t_stream_start) * 1000

    # 读取后端精确实测子阶段耗时
    _perf_stages: list[dict] = []
    try:
        _perf_stages = list(
            (handle.run_ctx.extra or {}).get("last_turn_perf_stages") or []
        )
    except Exception:
        pass
    # #region agent log
    try:
        from utils.debug_session_log import agent_dbg

        _extra = handle.run_ctx.extra or {}
        agent_dbg(
            "B",
            "interfaces/web/app.py:chat_stream",
            "turn_end",
            {
                "total_ms": round(total_ms, 1),
                "session_ms": round(t_session_ms, 1),
                "stream_ms": round(stream_total_ms, 1),
                "intent": str(_extra.get("retrieval_intent") or ""),
                "force_direct": bool(_extra.get("force_direct_llm")),
                "rag_grade": str(_extra.get("rag_grade") or ""),
                "web_hit": bool(_extra.get("web_search_hit")),
                "stages": [
                    {
                        "name": s.get("name") or s.get("stage") or s.get("phase"),
                        "ms": s.get("ms") or s.get("duration_ms"),
                    }
                    for s in (_perf_stages or [])[:20]
                ],
            },
        )
    except Exception:
        pass
    # #endregion

    # prepare 阶段（到 meta 事件）
    prepare_ms = None
    if t_first_meta is not None:
        prepare_ms = (t_first_meta - t_stream_start) * 1000

    # TTFT: 首 token 时间（优先 delta，其次 thinking）
    ttft_ms = None
    if t_first_delta is not None:
        ttft_ms = (t_first_delta - t_stream_start) * 1000
    elif t_first_thinking is not None:
        ttft_ms = (t_first_thinking - t_stream_start) * 1000

    # thinking 持续时间
    thinking_duration_ms = None
    if t_first_thinking is not None and t_first_delta is not None:
        thinking_duration_ms = (t_first_delta - t_first_thinking) * 1000

    # LLM 流式输出时间
    llm_stream_ms = None
    if t_first_delta is not None and t_done is not None:
        llm_stream_ms = (t_done - t_first_delta) * 1000

    # tokens/s
    tokens_per_sec = None
    if t_first_delta is not None and t_done is not None and token_count > 0:
        llm_dur = t_done - t_first_delta
        if llm_dur > 0:
            tokens_per_sec = round(token_count / llm_dur, 1)

    perf_data = {
        "type": "perf",
        "session_ms": round(t_session_ms, 1),
        "prepare_ms": round(prepare_ms, 1) if prepare_ms is not None else None,
        "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
        "thinking_first_ms": round((t_first_thinking - t_stream_start) * 1000, 1) if t_first_thinking is not None else None,
        "thinking_duration_ms": round(thinking_duration_ms, 1) if thinking_duration_ms is not None else None,
        "llm_stream_ms": round(llm_stream_ms, 1) if llm_stream_ms is not None else None,
        "stream_total_ms": round(stream_total_ms, 1),
        "total_ms": round(total_ms, 1),
        "token_count": token_count,
        "thinking_chars": len(thinking_acc),
        "thinking_chunks": thinking_chunks,
        "content_chars": len(accumulated),
        "tokens_per_sec": tokens_per_sec,
        "stages": [
            {
                "stage": s.get("stage"),
                "duration_ms": s.get("duration_ms"),
                **{k: v for k, v in s.items() if k not in ("stage", "duration_ms")}
            }
            for s in _perf_stages
        ],
    }
    obs_md = _collect_web_observability_md(handle, session_id)
    perf_waterfall = _format_perf_waterfall(perf_data)
    sidebar = _format_sidebar_markdown(
        evidences_summary,
        memory_summary,
        perf_waterfall=perf_waterfall,
        observability_md=obs_md,
    )
    yield json.dumps(perf_data, ensure_ascii=False), sidebar


# ══════════════════════════════════════════════════════════
# 知识库上传逻辑
# ══════════════════════════════════════════════════════════

async def upload_and_index(
    files: list,
    tenant_id: str,
    user_id: str = "",
    *,
    force_reindex: bool = False,
) -> str:
    """上传文件 → 摄取 → 切块 → 向量入库（按租户+用户隔离）。"""
    # ── 懒加载 RAG 模块，避免启动时拖慢 ──
    from contracts.ports.index import IndexProfile
    from knowledge.rag.config import detect_rag_profile_for_path, resolve_rag_pipeline_config_path
    from knowledge.rag.bootstrap.offline import (
        build_offline_ingest_port,
        create_offline_index_service,
        load_offline_config,
    )
    from knowledge.rag.application.indexing.index_manifest import (
        IndexManifest,
        doc_id_from_file_md5,
        file_md5_hex,
    )
    from knowledge.build_rag_index import build_one_document

    if not files:
        return "请选择文件"

    tid = (tenant_id or "").strip() or "default"
    uid = (user_id or "").strip()
    if not uid:
        return "请填写用户 ID 后再上传（文档按用户隔离）"

    data_dir = Path(DEFAULT_DATA_DIR)
    manifest = IndexManifest.for_data_dir(data_dir)

    profile_cache: dict = {}
    results = []
    wrote_any = False
    for f in files:
        file_path = Path(f.name if hasattr(f, "name") else f)
        if not file_path.exists():
            results.append(f"❌ {file_path.name}: 文件不存在")
            continue
        try:
            profile = detect_rag_profile_for_path(file_path)
            if profile not in profile_cache:
                config_path = resolve_rag_pipeline_config_path(CONFIG_DIR, profile=profile)
                cfg = load_offline_config(
                    CONFIG_DIR, config_path=config_path, profile=profile
                )
                ingest_port = build_offline_ingest_port(cfg)
                index_service, chroma_dir = create_offline_index_service(
                    data_dir, cfg, config_dir=CONFIG_DIR, index_profile=IndexProfile.VECTOR_ONLY
                )
                profile_cache[profile] = (cfg, ingest_port, index_service, chroma_dir, config_path)

            cfg, ingest_port, index_service, chroma_dir, config_path = profile_cache[profile]
            fid = doc_id_from_file_md5(file_md5_hex(file_path), uid)
            report = await build_one_document(
                file_path,
                fid,
                tid,
                data_dir,
                CONFIG_DIR,
                IndexProfile.VECTOR_ONLY,
                cfg=cfg,
                ingest_port=ingest_port,
                index_service=index_service,
                chroma_dir=chroma_dir,
                manifest=manifest,
                skip_indexed=True,
                force_reindex=force_reindex,
                config_path=config_path,
                owner_user_id=uid,
            )
            if report.success:
                if report.skipped:
                    results.append(
                        f"⏭️ {file_path.name}: 已索引，跳过 "
                        f"(tenant={tid} user={uid} profile={profile})"
                    )
                else:
                    wrote_any = True
                    chunks = report.index.chunk_count if report.index else 0
                    vectors = report.index.vectors_written if report.index else 0
                    results.append(
                        f"✅ {file_path.name}: {chunks} 切块, {vectors} 向量入库 "
                        f"(tenant={tid} user={uid} profile={profile})"
                    )
            else:
                results.append(f"❌ {file_path.name}: {', '.join(report.errors)}")
        except Exception as exc:
            results.append(f"❌ {file_path.name}: {exc}")

    if wrote_any:
        refresh_note = _refresh_chat_vector_after_upload(tid, uid)
        if refresh_note:
            results.append(refresh_note)

    return "\n".join(results)


def _refresh_chat_vector_after_upload(tenant_id: str, user_id: str) -> str:
    """上传写入磁盘后：刷新对话侧 Chroma 客户端并强制重新预热。"""
    try:
        port = refresh_shared_dev_vector_port(data_dir=DATA_DIR)
        # 若某会话持有替换后的旧引用（无 reopen），一并写回
        if port is not None:
            for handle in list(_sessions.values()):
                extra = getattr(handle.run_ctx, "extra", None)
                if isinstance(extra, dict):
                    extra["vector_port"] = port

        from knowledge.rag.application.retrieval.vector_warmup import (
            invalidate_rag_vector_warmup,
            schedule_rag_vector_warm,
        )

        invalidate_rag_vector_warmup()

        # 选一个已有会话或临时 context 做强制预热
        handle = None
        for h in _sessions.values():
            req = getattr(h.run_ctx, "request", None)
            if (
                req
                and str(getattr(req, "tenant_id", "")) == tenant_id
                and str(getattr(req, "user_id", "")) == user_id
            ):
                handle = h
                break
        if handle is None and _sessions:
            handle = next(iter(_sessions.values()))

        if handle is not None:
            schedule_rag_vector_warm(
                handle.run_ctx, config_dir=CONFIG_DIR, force=True
            )
        elif port is not None and dev_stack_is_initialized():
            # 尚无会话：用共享栈 bootstrap request 触发预热
            from contracts.domain.context import RequestContext

            boot = get_or_build_shared_dev_context(
                RequestContext(
                    tenant_id=tenant_id or "tenant1",
                    user_id=user_id or "user1",
                    session_id="__upload_warmup__",
                    trace_id="upload-warmup",
                    channel="web",
                ),
                config_dir=CONFIG_DIR,
                data_dir=DATA_DIR,
            )
            schedule_rag_vector_warm(boot, config_dir=CONFIG_DIR, force=True)

        return "🔄 已刷新对话向量客户端并重新预热（无需重启 Web）"
    except Exception as exc:
        return f"⚠ 入库成功，但刷新对话向量客户端失败：{exc}（可重启 Web）"



async def _build_one(
    file_path: Path,
    doc_id: str,
    tenant_id: str,
    data_dir: Path,
    cfg,
    ingest_port,
    index_service,
    chroma_dir: Optional[str],
    manifest,
    owner_user_id: str = "",
):
    """单文件建库（复用 build_rag_index.build_one_document 的六步流程）。"""
    from contracts.ports.index import IndexProfile
    from knowledge.build_rag_index import build_one_document

    return await build_one_document(
        file_path,
        doc_id,
        tenant_id,
        data_dir,
        CONFIG_DIR,
        IndexProfile.VECTOR_ONLY,
        cfg=cfg,
        ingest_port=ingest_port,
        index_service=index_service,
        chroma_dir=chroma_dir,
        manifest=manifest,
        skip_indexed=True,
        force_reindex=False,
        owner_user_id=owner_user_id or None,
    )


def list_indexed_docs(tenant_id: str, user_id: str = "") -> str:
    """列出当前租户下、当前用户可见的已索引文档。"""
    from knowledge.rag.application.indexing.index_manifest import IndexManifest
    from agents.acl_resolve import resolve_request_acl

    data_dir = Path(DEFAULT_DATA_DIR)
    manifest = IndexManifest.for_data_dir(data_dir)

    tid = (tenant_id or "").strip() or "default"
    uid = (user_id or "").strip()
    acl = resolve_request_acl(tid, uid or "anonymous", "web", config_dir=CONFIG_DIR)
    cross = bool(getattr(acl, "cross_user_docs", False))

    entries = manifest.list_entries(
        tid,
        owner_user_id=uid or None,
        include_shared=False,
        cross_user=cross,
    )
    if not entries:
        scope = "全部用户" if cross else f"用户 '{uid or '-'}'"
        return f"租户 '{tid}'（{scope}）暂无已索引文档"

    scope = "跨用户" if cross else f"用户 {uid}"
    lines = [f"**租户 {tid} · {scope}（{len(entries)} 个）：**\n"]
    for _key, entry in entries:
        doc_id = entry.get("doc_id", "?")
        source = entry.get("source_path", "?")
        chunks = entry.get("chunk_count", 0)
        vectors = entry.get("vectors_written", 0)
        ts = entry.get("indexed_at", "?")
        owner = entry.get("owner_user_id") or "（共享）"
        name = Path(source).name if source != "?" else "?"
        lines.append(
            f"- **{name}**  owner=`{owner}`  doc_id=`{doc_id}`  "
            f"切块={chunks}  向量={vectors}  时间={ts}"
        )
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════
# Gradio UI 构建
# ══════════════════════════════════════════════════════════

def build_ui() -> gr.Blocks:
    with gr.Blocks(
        title="Agents 对话平台",
    ) as demo:

        # ── 顶栏：用户信息 ──
        gr.Markdown("# 🤖 Agents 对话平台")

        with gr.Row():
            with gr.Column(scale=1, min_width=280):
                # ── 登录区 ──
                gr.Markdown("### 👤 用户设置")
                tenant_id = gr.Textbox(
                    label="租户 ID",
                    value="tenant1",
                    interactive=True,
                    info="修改后回车或点「应用身份」重载",
                )
                user_id = gr.Textbox(
                    label="用户 ID",
                    value="user1",
                    interactive=True,
                    info="文档按用户隔离；回车或点「应用身份」重载",
                )
                session_id = gr.Textbox(
                    label="会话 ID", value="chat1", interactive=True
                )
                apply_identity_btn = gr.Button("✓ 应用身份", variant="secondary")

                new_session_btn = gr.Button("🔄 新建会话", variant="secondary")
                end_session_btn = gr.Button("⏹️ 结束当前会话", variant="stop")

                session_status = gr.Textbox(
                    label="会话状态", value="⏳ 等待加载…", interactive=False
                )
                warmup_status = gr.Textbox(
                    label="向量索引", value="", interactive=False
                )

                gr.Markdown("---")
                gr.Markdown("### 📚 知识库管理")
                gr.Markdown("上传归属当前 **租户 + 用户**；列表与检索默认仅本人文档。")
                file_upload = gr.File(
                    label="上传文档",
                    file_types=[".pdf", ".txt", ".md", ".docx", ".html"],
                    file_count="multiple",
                )
                upload_btn = gr.Button("📤 上传入库", variant="primary")
                force_reindex = gr.Checkbox(
                    label="强制重建（覆盖同文件旧索引）",
                    value=False,
                )
                upload_result = gr.Textbox(label="上传结果", interactive=False, lines=5)

                list_docs_btn = gr.Button("📋 查看已索引文档")
                docs_list = gr.Markdown("")

            with gr.Column(scale=3):
                # ── 对话区 ──
                load_older_btn = gr.Button("⬆️ 加载更早的对话", visible=False, variant="secondary")
                chatbot = gr.Chatbot(
                    label="对话",
                    height=520,
                    allow_tags=["thinking"],
                    reasoning_tags=[("<thinking>", "</thinking>")],
                )
                chat_input = gr.Textbox(
                    label="输入消息",
                    placeholder="输入消息后按 Enter 发送；/pending 查看待确认记忆，/confirm 确认写入 L1",
                    lines=3,
                    show_label=False,
                )
                send_btn = gr.Button("发送", variant="primary")
                rag_result = gr.Markdown(
                    value="",
                    label="检索结果",
                    visible=True,
                )

        # ── 状态：历史消息缓存 + 分页索引 ──
        all_turns_cache = gr.State([])
        visible_start_idx = gr.State(0)

        # ════════════════════════════════════════════════════════
        # 事件绑定
        # ════════════════════════════════════════════════════════

        # ── 流式对话 ──
        async def on_chat(message, history, tid, uid, sid):
            if not message.strip():
                yield history, "", ""
                return
            chat_lock = _session_chat_lock(tid, uid, sid)
            if chat_lock.locked():
                _web_perf_log(
                    "chat_skipped_duplicate",
                    {},
                    session_id=sid,
                    reason="lock_busy",
                    message_preview=message.strip()[:40],
                )
                yield history, "", ""
                return
            async with chat_lock:
                handle = await _get_or_create_session(tid, uid, sid)
                # Gradio 6.x Chatbot 不会自动追加用户消息，需手动追加
                history = history + [{"role": "user", "content": message}]
                # 流式追加 assistant 消息
                partial_history = list(history)
                partial_history.append({"role": "assistant", "content": "⏳ 连接中..."})
                yield partial_history, "", ""
                first_chunk = True
                drawing_blocks: list[str] = []
                async for text, rag_md in chat_stream(message, history, tid, uid, sid):
                    # 处理 status 事件：更新占位状态文本
                    if text.startswith('{"type":"status"') or text.startswith('{"type": "status"'):
                        try:
                            status_event = json.loads(text)
                            status_text = status_event.get("text", "")
                            if status_text:
                                prefix = "".join(drawing_blocks)
                                partial_history[-1]["content"] = (
                                    f"{prefix}\n\n{status_text}" if prefix else status_text
                                )
                                yield partial_history, "", ""
                        except (json.JSONDecodeError, KeyError):
                            pass
                        continue
                    # draw_road SVG：插入可滚动图纸卡片，再继续流式正文
                    if text.startswith('{"type":"drawing"') or text.startswith('{"type": "drawing"'):
                        try:
                            drawing = json.loads(text)
                            block = _format_road_drawing_html(drawing)
                            if block:
                                drawing_blocks.append(block)
                                partial_history[-1]["content"] = "\n\n".join(drawing_blocks)
                                yield partial_history, "", ""
                        except (json.JSONDecodeError, KeyError, TypeError):
                            pass
                        continue
                    # 处理 perf 事件：sidebar 已含性能 waterfall + 运行监控
                    if text.startswith('{"type":"perf"') or text.startswith('{"type": "perf"'):
                        try:
                            json.loads(text)  # 校验 JSON
                            yield partial_history, "", rag_md
                        except (json.JSONDecodeError, KeyError):
                            pass
                        continue
                    prefix = "".join(drawing_blocks)
                    display = f"{prefix}\n\n{text}" if prefix else text
                    partial_history[-1]["content"] = display
                    # 首个真实内容到达时清除"思考中"占位
                    if first_chunk and text and "⏳" not in text:
                        first_chunk = False
                    yield partial_history, "", rag_md

        send_btn.click(
            on_chat,
            inputs=[chat_input, chatbot, tenant_id, user_id, session_id],
            outputs=[chatbot, chat_input, rag_result],
        )
        chat_input.submit(
            on_chat,
            inputs=[chat_input, chatbot, tenant_id, user_id, session_id],
            outputs=[chatbot, chat_input, rag_result],
        )

        # ── 新建会话 ──
        def on_new_session(tid, uid):
            new_sid = f"chat-{uuid.uuid4().hex[:8]}"
            return new_sid, f"新会话已创建: {new_sid}"

        new_session_btn.click(
            on_new_session,
            inputs=[tenant_id, user_id],
            outputs=[session_id, session_status],
        )

        # ── 结束会话 ──
        async def on_end_session(tid, uid, sid):
            await _end_session(tid, uid, sid)
            return "会话已结束（L4→L1 finalize 完成）"

        end_session_btn.click(
            on_end_session,
            inputs=[tenant_id, user_id, session_id],
            outputs=[session_status],
        )

        # ── 文件上传入库 ──
        async def on_upload(files, tid, uid, force):
            if files is None:
                return "请选择文件"
            return await upload_and_index(
                files, tid, uid, force_reindex=bool(force)
            )

        upload_btn.click(
            on_upload,
            inputs=[file_upload, tenant_id, user_id, force_reindex],
            outputs=[upload_result],
        )

        # ── 查看已索引文档 ──
        list_docs_btn.click(
            list_indexed_docs,
            inputs=[tenant_id, user_id],
            outputs=[docs_list],
        )

        # ── 页面加载时加载历史对话（轻量读 L2；初始显示最近 10 轮 ≈ 20 条） ──
        _HISTORY_FETCH_LIMIT = 500
        _INITIAL_VISIBLE_MESSAGES = 20

        async def load_session_history(tid, uid, sid):
            """切换身份/会话时：清空并按 tenant+user+session 重载；无则保持空。"""
            t_total = time.perf_counter()
            timings: dict[str, float] = {}
            tid = (tid or "").strip()
            uid = (uid or "").strip()
            sid = (sid or "").strip()

            # 阶段 1：立刻清空界面（避免旧身份内容残留）
            yield (
                [],
                [],
                0,
                f"⏳ 正在加载 {tid}/{uid}/{sid} …",
                gr.update(visible=False),
                "",
                "",
                "",
            )

            try:
                if not tid or not uid or not sid:
                    yield (
                        [],
                        [],
                        0,
                        "请填写完整的租户 ID / 用户 ID / 会话 ID",
                        False,
                        "",
                        "请填写完整身份后再查看文档",
                        "",
                    )
                    return

                # 阶段 2：按身份读 L2（不匹配则空）
                t_hist = time.perf_counter()
                t_db = time.perf_counter()
                rows = await _fetch_recent_session_messages(
                    sid,
                    tenant_id=tid,
                    user_id=uid,
                    fetch_limit=_HISTORY_FETCH_LIMIT,
                )
                timings["archive_open_and_query_ms"] = round(
                    (time.perf_counter() - t_db) * 1000, 1
                )
                all_history = _rows_to_chatbot_history(rows)
                total = len(all_history)
                timings["history_ms"] = round((time.perf_counter() - t_hist) * 1000, 1)
                docs_md = list_indexed_docs(tid, uid)

                if total == 0:
                    yield (
                        [],
                        [],
                        0,
                        f"⏳ 正在预热会话… | 身份 {tid}/{uid}/{sid} · 无历史",
                        gr.update(visible=False),
                        "",
                        docs_md,
                        "",
                    )
                else:
                    start_idx = max(0, total - _INITIAL_VISIBLE_MESSAGES)
                    visible_history = all_history[start_idx:]
                    has_more = start_idx > 0
                    hist_status = (
                        f"✓ 历史 {len(visible_history)}/{total} 条"
                        f"（{timings['history_ms']:.0f}ms）"
                    )
                    yield (
                        visible_history,
                        all_history,
                        start_idx,
                        f"⏳ 正在预热会话… | {hist_status}",
                        has_more,
                        "",
                        docs_md,
                        "",
                    )

                # 阶段 3：预热对话引擎（跳过向量 reindex，后台补跑）
                key = f"{tid}:{uid}:{sid}"
                t_warm = time.perf_counter()
                if key not in _sessions:
                    handle = await _get_or_create_session(
                        tid, uid, sid, skip_vector_reindex=True
                    )
                    if not getattr(handle, "_vector_reindex_done", False):
                        asyncio.create_task(_background_vector_reindex(handle))
                else:
                    handle = _sessions[key]
                timings["warmup_ms"] = round((time.perf_counter() - t_warm) * 1000, 1)

                # 阶段 3b：Chroma HNSW 后台预热
                from knowledge.rag.application.retrieval.vector_warmup import (
                    schedule_rag_vector_warm,
                )

                sched = schedule_rag_vector_warm(
                    handle.run_ctx, config_dir=CONFIG_DIR
                )
                warm_msg = str(sched.get("message") or "")
                timings["chroma_warmup"] = {
                    "scheduled": bool(sched.get("scheduled")),
                    "already_running": bool(sched.get("already_running")),
                    "already_warm": bool(sched.get("already_warm")),
                }
                timings["total_ms"] = round((time.perf_counter() - t_total) * 1000, 1)

                start_idx = max(0, total - _INITIAL_VISIBLE_MESSAGES) if total else 0
                visible_history = all_history[start_idx:] if total else []
                has_more = bool(total and start_idx > 0)

                user_msgs = [m["content"] for m in all_history if m["role"] == "user"]
                _web_perf_log(
                    "page_load_complete",
                    timings,
                    session_id=sid,
                    history_count=total,
                    last_user_preview=user_msgs[-1][:40] if user_msgs else "",
                )

                if total == 0:
                    status = (
                        f"会话已就绪（无历史）| 身份 {tid}/{uid}/{sid}"
                        f" | 预热 {timings['warmup_ms']:.0f}ms"
                        f" · 合计 {timings['total_ms']:.0f}ms"
                    )
                    yield [], [], 0, status, False, warm_msg, docs_md, ""
                else:
                    status = (
                        f"会话已就绪 | 身份 {tid}/{uid}/{sid}"
                        f" | 历史 {timings['history_ms']:.0f}ms"
                        f" + 预热 {timings['warmup_ms']:.0f}ms"
                        f" = {timings['total_ms']:.0f}ms"
                        + (f" · 共 {total} 条" if has_more else "")
                    )
                    yield (
                        visible_history,
                        all_history,
                        start_idx,
                        status,
                        has_more,
                        warm_msg,
                        docs_md,
                        "",
                    )

            except Exception as exc:
                timings["total_ms"] = round((time.perf_counter() - t_total) * 1000, 1)
                _web_perf_log(
                    "page_load_error",
                    timings,
                    session_id=sid,
                    error=str(exc)[:300],
                )
                yield [], [], 0, f"加载失败: {exc}", False, "", "", ""

        async def load_older_turns(current_history, all_cache, start_idx):
            """点击"加载更早对话"按钮时：从缓存中再取前 20 条，prepend 到 Chatbot。"""
            if not all_cache or start_idx <= 0:
                return current_history, all_cache, start_idx, gr.update(visible=False)

            new_start = max(0, start_idx - _INITIAL_VISIBLE_MESSAGES)
            older_turns = all_cache[new_start:start_idx]
            # prepend 到当前 history 前面
            updated_history = older_turns + current_history
            has_more = new_start > 0
            return updated_history, all_cache, new_start, gr.update(visible=has_more)

        demo.load(
            load_session_history,
            inputs=[tenant_id, user_id, session_id],
            outputs=[
                chatbot,
                all_turns_cache,
                visible_start_idx,
                session_status,
                load_older_btn,
                warmup_status,
                docs_list,
                rag_result,
            ],
        )

        # ── 切换租户 / 用户 / 会话：重载历史+文档列表；无则清空 ──
        _history_outputs = [
            chatbot,
            all_turns_cache,
            visible_start_idx,
            session_status,
            load_older_btn,
            warmup_status,
            docs_list,
            rag_result,
        ]
        session_id.submit(
            load_session_history,
            inputs=[tenant_id, user_id, session_id],
            outputs=_history_outputs,
        )
        session_id.change(
            load_session_history,
            inputs=[tenant_id, user_id, session_id],
            outputs=_history_outputs,
        )
        # 租户/用户：回车或「应用身份」（避免 blur 重复触发刷屏）
        for _ev in (tenant_id.submit, user_id.submit):
            _ev(
                load_session_history,
                inputs=[tenant_id, user_id, session_id],
                outputs=_history_outputs,
            )
        apply_identity_btn.click(
            load_session_history,
            inputs=[tenant_id, user_id, session_id],
            outputs=_history_outputs,
        )

        # ── 向量预热状态轮询（后台完成后刷新文案）──
        def _poll_warmup_status():
            from knowledge.rag.application.retrieval.vector_warmup import (
                get_rag_vector_warmup_ui_text,
            )

            return get_rag_vector_warmup_ui_text()

        warmup_timer = gr.Timer(value=2.0, active=True)
        warmup_timer.tick(_poll_warmup_status, outputs=[warmup_status])

        # ── 加载更早对话 ──
        load_older_btn.click(
            load_older_turns,
            inputs=[chatbot, all_turns_cache, visible_start_idx],
            outputs=[chatbot, all_turns_cache, visible_start_idx, load_older_btn],
        )

    return demo


# ══════════════════════════════════════════════════════════
# 启动入口
# ══════════════════════════════════════════════════════════

def _find_free_port(start: int, attempts: int = 20) -> int:
    import socket

    for port in range(start, start + attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("0.0.0.0", port))
                return port
            except OSError:
                continue
    raise OSError(f"无法在 {start}-{start + attempts - 1} 范围内找到可用端口")


def _resolve_server_port(cli_port: int | None) -> int:
    if cli_port is not None:
        return cli_port
    env_port = os.environ.get("GRADIO_SERVER_PORT")
    if env_port:
        return int(env_port)
    preferred = 7860
    free = _find_free_port(preferred)
    if free != preferred:
        print(
            f"端口 {preferred} 已被占用，改用 {free}。"
            f"可设置 GRADIO_SERVER_PORT 或 --port 指定端口。",
            file=sys.stderr,
        )
    return free


def _configure_logging(*, debug: bool) -> None:
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
        stream=sys.stderr,
        force=True,
    )
    _think_dbg.setLevel(logging.DEBUG if debug else logging.WARNING)
    if not debug:
        for name in (
            "asyncio",
            "httpcore",
            "httpx",
            "urllib3",
            "huggingface",
            "agents.middleware",
            "agents.middleware.timing",
            "rag.router",
            "knowledge.rag",
        ):
            logging.getLogger(name).setLevel(logging.WARNING)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Agents Gradio Web UI")
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="监听端口（默认 7860；被占用时自动递增）",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="输出详细调试日志",
    )
    args = parser.parse_args()
    debug = args.debug or os.environ.get("WEB_DEBUG", "").lower() in (
        "1",
        "true",
        "yes",
    )

    _configure_logging(debug=debug)

    # ── 绕过系统代理访问 localhost（Clash/V2Ray 等会拦截导致 502） ──
    _local_bypass = "localhost,127.0.0.1,0.0.0.0,::1"
    os.environ["no_proxy"] = f"{_local_bypass},{os.environ.get('no_proxy', '')}"
    os.environ["NO_PROXY"] = f"{_local_bypass},{os.environ.get('NO_PROXY', '')}"

    demo = build_ui()
    server_port = _resolve_server_port(args.port)
    print(f"Web UI: http://localhost:{server_port}", file=sys.stderr)
    demo.launch(
        server_name="0.0.0.0",
        server_port=server_port,
        share=False,
        show_error=True,
        theme=gr.themes.Soft(),
        css="""
        .sidebar {max-width: 280px;}
        .chat-area {min-height: 500px;}
        """,
    )


if __name__ == "__main__":
    main()
