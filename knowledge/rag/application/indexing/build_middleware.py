"""离线建库步骤 Middleware：洋葱模型记录每步耗时（对标 Agent TimingMiddleware）。

用法::

    mws = default_build_middlewares()
    ctx = {"doc_id": doc_id, "source": path.name}
    result = await run_build_step(mws, "ingest", step2_ingest_file, ctx, ...)
    summary = emit_build_timing_summary(ctx)
"""

from __future__ import annotations

import inspect
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, runtime_checkable

_logger = logging.getLogger("rag.build.middleware")

BuildStepFn = Callable[..., Any]


@runtime_checkable
class BuildMiddleware(Protocol):
    """建库步骤 Middleware 协议（同步 enter/exit，步骤本身可为 async）。"""

    @property
    def name(self) -> str: ...

    def on_enter(self, step_name: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """步骤前；返回 extra 注入后续 middleware。"""
        ...

    def on_exit(
        self,
        step_name: str,
        context: Dict[str, Any],
        result: Any,
        *,
        error: Optional[Exception] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """步骤后。"""
        ...


@dataclass
class BuildTimingStore:
    """单次建库 run 的步骤耗时累积。"""

    entries: List[Dict[str, Any]] = field(default_factory=list)

    def append(self, entry: Dict[str, Any]) -> None:
        self.entries.append(entry)

    def summary(self, *, doc_id: str = "", source: str = "") -> Dict[str, Any]:
        nodes: List[Dict[str, Any]] = []
        total_ms = 0.0
        slow_steps: List[str] = []
        for t in self.entries:
            dur = float(t.get("duration_ms") or 0.0)
            total_ms += dur
            nodes.append(
                {
                    "step": t.get("step"),
                    "duration_ms": dur,
                    "slow": bool(t.get("slow")),
                    "error": t.get("error"),
                }
            )
            if t.get("slow"):
                slow_steps.append(str(t.get("step") or ""))
        for n in nodes:
            n["pct"] = (
                round(n["duration_ms"] / total_ms * 100, 1) if total_ms > 0 else 0.0
            )
        return {
            "event": "build_step_timing_summary",
            "doc_id": doc_id,
            "source": source,
            "total_ms": round(total_ms, 2),
            "steps": nodes,
            "slow_steps": [s for s in slow_steps if s],
        }


class TimingMiddleware:
    """记录每个建库步骤耗时，累积到 context['step_timing']。"""

    def __init__(
        self,
        *,
        slow_threshold_ms: float = 5000,
        step_thresholds: Optional[Dict[str, float]] = None,
    ) -> None:
        self._slow_threshold_ms = slow_threshold_ms
        self._step_thresholds = step_thresholds or {
            "ingest": 120_000,
            "clean": 10_000,
            "metadata": 5_000,
            "chunk_embed_write": 180_000,
            "purge_reindex": 30_000,
            "manifest": 2_000,
        }

    @property
    def name(self) -> str:
        return "timing"

    def on_enter(self, step_name: str, context: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "_timing_start": time.perf_counter(),
            "_timing_wall_start": time.time(),
        }

    def on_exit(
        self,
        step_name: str,
        context: Dict[str, Any],
        result: Any,
        *,
        error: Optional[Exception] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        ctx_extra = extra or {}
        t0 = ctx_extra.get("_timing_start")
        if t0 is None:
            return
        duration_ms = round((time.perf_counter() - float(t0)) * 1000, 2)
        wall_t0 = ctx_extra.get("_timing_wall_start")
        threshold = self._step_thresholds.get(step_name, self._slow_threshold_ms)
        is_slow = duration_ms >= threshold
        entry: Dict[str, Any] = {
            "event": "build_step_timing",
            "step": step_name,
            "duration_ms": duration_ms,
            "wall_start_ms": round(float(wall_t0) * 1000) if wall_t0 else None,
            "slow": is_slow,
            "error": str(error) if error else None,
            "doc_id": context.get("doc_id"),
            "source": context.get("source"),
        }
        store = context.setdefault("step_timing_store", BuildTimingStore())
        if not isinstance(store, BuildTimingStore):
            store = BuildTimingStore()
            context["step_timing_store"] = store
        store.append(entry)
        timing_list = context.setdefault("step_timing", [])
        timing_list.append(entry)

        if is_slow:
            _logger.warning(
                "SLOW_BUILD_STEP step=%s duration_ms=%.2f threshold=%.0f doc_id=%s",
                step_name,
                duration_ms,
                threshold,
                context.get("doc_id"),
            )
        else:
            _logger.info(
                "build_step_timing step=%s duration_ms=%.2f doc_id=%s",
                step_name,
                duration_ms,
                context.get("doc_id"),
            )


class LoggingMiddleware:
    """步骤进入/退出 INFO 日志（与 Timing 配合，不重复算耗时）。"""

    @property
    def name(self) -> str:
        return "logging"

    def on_enter(self, step_name: str, context: Dict[str, Any]) -> Dict[str, Any]:
        _logger.info(
            "build_step_enter step=%s doc_id=%s source=%s",
            step_name,
            context.get("doc_id"),
            context.get("source"),
        )
        return {}

    def on_exit(
        self,
        step_name: str,
        context: Dict[str, Any],
        result: Any,
        *,
        error: Optional[Exception] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        status = "error" if error else "ok"
        _logger.info(
            "build_step_exit step=%s status=%s doc_id=%s",
            step_name,
            status,
            context.get("doc_id"),
        )


class ArtifactMiddleware:
    """将步骤耗时摘要写入 pipeline_trace（可选）。"""

    @property
    def name(self) -> str:
        return "artifact"

    def on_enter(self, step_name: str, context: Dict[str, Any]) -> Dict[str, Any]:
        return {}

    def on_exit(
        self,
        step_name: str,
        context: Dict[str, Any],
        result: Any,
        *,
        error: Optional[Exception] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        # 仅在 summary 时落盘；单步由 emit_build_timing_summary 统一写
        return None


def compose_build_middlewares(*middlewares: BuildMiddleware) -> List[BuildMiddleware]:
    return list(middlewares)


def default_build_middlewares(
    *,
    slow_threshold_ms: float = 5000,
    step_thresholds: Optional[Dict[str, float]] = None,
) -> List[BuildMiddleware]:
    return compose_build_middlewares(
        LoggingMiddleware(),
        TimingMiddleware(
            slow_threshold_ms=slow_threshold_ms,
            step_thresholds=step_thresholds,
        ),
        ArtifactMiddleware(),
    )


async def run_build_step(
    middlewares: Sequence[BuildMiddleware],
    step_name: str,
    fn: BuildStepFn,
    context: Dict[str, Any],
    /,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """洋葱模型执行一步：enter → fn → exit（支持 sync/async fn）。"""
    extra: Dict[str, Any] = {}
    for mw in middlewares:
        try:
            piece = mw.on_enter(step_name, context) or {}
            if isinstance(piece, dict):
                extra.update(piece)
        except Exception:
            _logger.exception("build middleware on_enter failed name=%s", mw.name)

    error: Optional[Exception] = None
    result: Any = None
    try:
        result = fn(*args, **kwargs)
        if inspect.isawaitable(result):
            result = await result  # type: ignore[misc]
    except Exception as exc:
        error = exc

    for mw in reversed(list(middlewares)):
        try:
            mw.on_exit(
                step_name,
                context,
                result,
                error=error,
                extra=extra,
            )
        except Exception:
            _logger.exception("build middleware on_exit failed name=%s", mw.name)

    if error is not None:
        raise error
    return result


def emit_build_timing_summary(
    context: Dict[str, Any],
    *,
    log_summary: bool = True,
    write_artifact: bool = True,
) -> Dict[str, Any]:
    """输出瀑布汇总日志，并可选写入 pipeline_trace。"""
    store = context.get("step_timing_store")
    if isinstance(store, BuildTimingStore):
        summary = store.summary(
            doc_id=str(context.get("doc_id") or ""),
            source=str(context.get("source") or ""),
        )
    else:
        entries = list(context.get("step_timing") or [])
        tmp = BuildTimingStore(entries=entries)
        summary = tmp.summary(
            doc_id=str(context.get("doc_id") or ""),
            source=str(context.get("source") or ""),
        )
    context["step_timing_summary"] = summary

    if log_summary:
        parts = [
            f"{s.get('step')}={s.get('duration_ms')}ms({s.get('pct')}%)"
            for s in summary.get("steps") or []
        ]
        _logger.info(
            "build_step_timing_summary total_ms=%.2f doc_id=%s source=%s | %s",
            summary.get("total_ms") or 0.0,
            summary.get("doc_id"),
            summary.get("source"),
            " ".join(parts),
        )
        if summary.get("slow_steps"):
            _logger.warning(
                "build_slow_steps doc_id=%s steps=%s",
                summary.get("doc_id"),
                summary.get("slow_steps"),
            )

    if write_artifact:
        try:
            from knowledge.rag.shared.debug_trace import (
                dump_pipeline_artifact,
                set_trace_context,
                trace_pipeline_step,
            )

            doc_id = str(context.get("doc_id") or "unknown")
            set_trace_context(doc_id=doc_id, phase="build")
            dump_pipeline_artifact("build", "step_timing_summary", summary, doc_id=doc_id)
            trace_pipeline_step(
                "build",
                "step_timing_summary",
                "离线建库步骤耗时汇总",
                data=summary,
                doc_id=doc_id,
                hypothesis_id="BUILD-TIMING",
            )
        except Exception:
            _logger.debug("build timing artifact skipped", exc_info=True)

    return summary
