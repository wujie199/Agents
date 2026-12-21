"""离线建库 build middleware 耗时记录测试。"""

import asyncio

import pytest

from knowledge.rag.application.indexing.build_middleware import (
    BuildTimingStore,
    TimingMiddleware,
    default_build_middlewares,
    emit_build_timing_summary,
    run_build_step,
)


@pytest.mark.asyncio
async def test_run_build_step_records_duration():
    mws = default_build_middlewares(slow_threshold_ms=10_000)
    ctx: dict = {"doc_id": "doc_t", "source": "a.pdf"}

    def _work(x: int) -> int:
        return x + 1

    out = await run_build_step(mws, "clean", _work, ctx, 41)
    assert out == 42
    assert len(ctx["step_timing"]) == 1
    entry = ctx["step_timing"][0]
    assert entry["step"] == "clean"
    assert entry["duration_ms"] >= 0
    assert entry["error"] is None


@pytest.mark.asyncio
async def test_run_build_step_async_and_error():
    mws = default_build_middlewares()
    ctx: dict = {"doc_id": "doc_err", "source": "b.pdf"}

    async def _boom():
        await asyncio.sleep(0)
        raise ValueError("fail-step")

    with pytest.raises(ValueError, match="fail-step"):
        await run_build_step(mws, "ingest", _boom, ctx)

    assert len(ctx["step_timing"]) == 1
    assert "fail-step" in (ctx["step_timing"][0].get("error") or "")


def test_emit_summary_waterfall_pct():
    store = BuildTimingStore()
    store.append({"step": "ingest", "duration_ms": 75.0, "slow": False})
    store.append({"step": "clean", "duration_ms": 25.0, "slow": False})
    ctx = {
        "doc_id": "d1",
        "source": "x.pdf",
        "step_timing_store": store,
        "step_timing": store.entries,
    }
    summary = emit_build_timing_summary(ctx, write_artifact=False)
    assert summary["total_ms"] == 100.0
    by_step = {s["step"]: s for s in summary["steps"]}
    assert by_step["ingest"]["pct"] == 75.0
    assert by_step["clean"]["pct"] == 25.0


def test_timing_middleware_marks_slow():
    mw = TimingMiddleware(slow_threshold_ms=1, step_thresholds={"clean": 1})
    ctx: dict = {"doc_id": "d", "source": "s"}
    extra = mw.on_enter("clean", ctx)
    import time

    time.sleep(0.02)
    mw.on_exit("clean", ctx, None, extra=extra)
    assert ctx["step_timing"][0]["slow"] is True
