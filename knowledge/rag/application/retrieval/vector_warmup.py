# -*- coding: utf-8 -*-
"""RAG 向量库预热：首次 similarity_search 触发 Chroma HNSW 冷加载。"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Optional

from contracts.composition.run_context import RunContext

_log = logging.getLogger(__name__)

_warmup_lock = asyncio.Lock()
_warmed_keys: set[str] = set()

# idle | running | done | error
_warmup_phase: str = "idle"
_warmup_last: dict[str, Any] = {}
_warmup_task: Optional[asyncio.Task] = None

# 这些 skip 原因不应记入「已热」终态（上传后需可再预热）
_TRANSIENT_SKIP_REASONS = frozenset(
    {"empty_collection", "no_vector_port", "no_models", "empty_embedding"}
)


def _warmup_key(ctx: RunContext, collection: str) -> str:
    extra = getattr(ctx, "extra", None) or {}
    chroma = str(extra.get("rag_chroma_dir") or "")
    return f"{chroma}::{collection}"


def get_rag_vector_warmup_status() -> dict[str, Any]:
    """供 UI 轮询：phase / last report / 可读文案。"""
    return {
        "phase": _warmup_phase,
        "report": dict(_warmup_last),
        "message": get_rag_vector_warmup_ui_text(),
        "task_running": bool(_warmup_task is not None and not _warmup_task.done()),
    }


def get_rag_vector_warmup_ui_text() -> str:
    """状态栏文案；idle 时为空串。"""
    phase = _warmup_phase
    report = _warmup_last or {}
    if phase == "idle":
        return ""
    if phase == "running":
        return "⏳ 向量索引后台预热中（首次可能较慢）…"
    if phase == "error":
        err = str(report.get("error") or "")[:80]
        suffix = f"：{err}" if err else ""
        return f"⚠ 向量预热失败（可继续对话，首问可能较慢）{suffix}"
    # done
    if report.get("ok"):
        ms = report.get("elapsed_ms")
        if ms is not None:
            return f"✓ 向量索引已热（{float(ms):.0f}ms）"
        return "✓ 向量索引已热"
    if report.get("skipped"):
        reason = str(report.get("reason") or "")
        if reason == "already_warm":
            return "✓ 向量索引已热"
        if reason == "empty_collection":
            return "⏳ 向量库暂空（上传入库后会自动刷新预热）"
        if reason:
            return f"✓ 向量索引跳过（{reason}）"
        return "✓ 向量索引已热"
    if report.get("error"):
        return "⚠ 向量预热失败（可继续对话，首问可能较慢）"
    return "✓ 向量索引已热"


def invalidate_rag_vector_warmup() -> None:
    """清空已预热标记，允许上传后重新预热。"""
    reset_rag_vector_warmup_state()


def schedule_rag_vector_warm(
    ctx: RunContext,
    *,
    config_dir: str = "config",
    force: bool = False,
) -> dict[str, Any]:
    """后台调度预热（不阻塞调用方）。并发多次调用会复用同一 task。"""
    global _warmup_task, _warmup_phase, _warmup_last, _warmed_keys

    if force:
        # 取消进行中的旧任务并清标记，强制再跑
        task = _warmup_task
        _warmup_task = None
        if task is not None and not task.done():
            task.cancel()
        _warmed_keys.clear()
        _warmup_phase = "idle"
        _warmup_last = {}

    if _warmup_task is not None and not _warmup_task.done():
        return {
            "scheduled": True,
            "already_running": True,
            "message": get_rag_vector_warmup_ui_text(),
        }

    last = _warmup_last or {}
    if (
        not force
        and _warmup_phase == "done"
        and _warmed_keys
        and not (
            last.get("skipped")
            and last.get("reason") in _TRANSIENT_SKIP_REASONS
        )
    ):
        return {
            "scheduled": False,
            "already_warm": True,
            "message": get_rag_vector_warmup_ui_text(),
        }

    async def _runner() -> None:
        global _warmup_phase, _warmup_last
        _warmup_phase = "running"
        _warmup_last = {}
        try:
            report = await ensure_rag_vector_warm(
                ctx, config_dir=config_dir, force=force
            )
            _warmup_last = dict(report or {})
            reason = str(report.get("reason") or "")
            if report.get("ok"):
                _warmup_phase = "done"
            elif report.get("skipped") and reason in _TRANSIENT_SKIP_REASONS:
                # 空库等：不锁死，便于上传后再次 schedule
                _warmup_phase = "idle"
            elif report.get("skipped"):
                _warmup_phase = "done"
            else:
                _warmup_phase = "error"
        except asyncio.CancelledError:
            _warmup_phase = "idle"
            raise
        except Exception as exc:
            _log.warning("RAG vector warmup background failed: %s", exc)
            _warmup_last = {"ok": False, "error": str(exc)[:200]}
            _warmup_phase = "error"

    _warmup_phase = "running"
    _warmup_last = {}
    _warmup_task = asyncio.create_task(_runner())
    return {
        "scheduled": True,
        "already_running": False,
        "forced": bool(force),
        "message": get_rag_vector_warmup_ui_text(),
    }


async def ensure_rag_vector_warm(
    ctx: RunContext,
    *,
    config_dir: str = "config",
    force: bool = False,
) -> dict[str, Any]:
    """对当前 RAG collection 做一次 dummy query，消除嵌入式 Chroma 首查冷加载。

    进程内按 ``chroma_dir::collection`` 去重；并发调用会串行等待同一次预热。
    ``empty_collection`` 等瞬时 skip **不会**写入已热集合。
    """
    from knowledge.rag.application.embedding.collection import effective_collection_name
    from knowledge.rag.bootstrap.model_bridge import apply_models_to_rag_config
    from knowledge.rag.config import load_rag_pipeline_config

    vector_port = (getattr(ctx, "extra", None) or {}).get("vector_port")
    if vector_port is None:
        return {"skipped": True, "reason": "no_vector_port"}

    cfg = load_rag_pipeline_config(config_dir)
    if ctx.models is not None:
        applied = apply_models_to_rag_config(cfg, ctx.models)
        if isinstance(applied, tuple) and applied:
            cfg = applied[0]
    collection = effective_collection_name(cfg)
    key = _warmup_key(ctx, collection)

    if not force and key in _warmed_keys:
        return {"skipped": True, "reason": "already_warm", "collection": collection}

    async with _warmup_lock:
        if not force and key in _warmed_keys:
            return {
                "skipped": True,
                "reason": "already_warm",
                "collection": collection,
            }

        t0 = time.perf_counter()
        try:
            count_fn = getattr(vector_port, "count", None)
            if callable(count_fn):
                n = await asyncio.to_thread(count_fn, collection)
                if int(n or 0) <= 0:
                    # 不写入 _warmed_keys：上传后可再次预热
                    return {
                        "skipped": True,
                        "reason": "empty_collection",
                        "collection": collection,
                    }

            models = ctx.models
            if models is None:
                return {"skipped": True, "reason": "no_models"}
            emb = models.get_embedding_port("embedding")
            if hasattr(emb, "aembed"):
                vectors = await emb.aembed(["向量索引预热"])
            else:
                vectors = await asyncio.to_thread(emb.embed, ["向量索引预热"])
            query_vec = vectors[0] if vectors else None
            if not query_vec:
                return {"skipped": True, "reason": "empty_embedding"}

            hits = await asyncio.to_thread(
                vector_port.similarity_search,
                collection,
                query_vec,
                1,
                None,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
            _warmed_keys.add(key)
            report = {
                "ok": True,
                "collection": collection,
                "elapsed_ms": elapsed_ms,
                "hits": len(hits or []),
            }
            _log.info(
                "RAG vector warmup done collection=%s elapsed_ms=%.1f hits=%d",
                collection,
                elapsed_ms,
                report["hits"],
            )
            # #region agent log
            try:
                from utils.debug_session_log import agent_dbg

                agent_dbg(
                    "PERF",
                    "knowledge/rag/.../vector_warmup.py:ensure_rag_vector_warm",
                    "chroma_warmup",
                    report,
                )
            except Exception:
                pass
            # #endregion
            return report
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
            _log.warning("RAG vector warmup failed: %s", exc)
            return {
                "ok": False,
                "collection": collection,
                "elapsed_ms": elapsed_ms,
                "error": str(exc)[:200],
            }


def reset_rag_vector_warmup_state() -> None:
    """测试 / 上传后：清空已预热标记与后台状态。"""
    global _warmup_phase, _warmup_last, _warmup_task
    _warmed_keys.clear()
    _warmup_phase = "idle"
    _warmup_last = {}
    task = _warmup_task
    _warmup_task = None
    if task is not None and not task.done():
        task.cancel()
