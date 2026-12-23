"""生产后端连通性 / 写回一致性 / 调试日志门控回归测试。"""

from __future__ import annotations

import pytest

from contracts.domain.context import RequestContext
from contracts.ports.memory import MemoryDelta
from memory.adapters.hot_memory_file_adapter import HotMemoryFileAdapter
from memory.adapters.memory_port_adapter import MemoryPortAdapter


def _ctx(session_id: str = "s1") -> RequestContext:
    return RequestContext(
        tenant_id="t1",
        user_id="u1",
        session_id=session_id,
        trace_id="tr1",
        channel="test",
    )


@pytest.mark.asyncio
async def test_relational_hot_memory_supports_hermes_l1(tmp_path):
    from infra.storage.adapters.sqlite.relational_adapter import (
        AsyncSQLiteRelationalAdapter,
    )
    from memory.adapters.hot_memory_relational_adapter import (
        HotMemoryRelationalAdapter,
    )

    db = AsyncSQLiteRelationalAdapter(
        db_path=str(tmp_path / "hot.db"), pool_size=2
    )
    hot = HotMemoryRelationalAdapter(
        db, hot_memory_max_chars=500, user_memory_max_chars=300
    )
    memory = MemoryPortAdapter(
        store_dir=str(tmp_path / "memory"),
        archive_db=db,
        hot_memory=hot,
        hot_memory_max_chars=500,
        user_memory_max_chars=300,
    )
    ctx = _ctx()

    result = memory.invoke_memory_tool(
        ctx, action="add", target="user", content="姓名: 张三"
    )
    assert result["success"] is True
    assert "张三" in memory.compose_prompt_snapshot(ctx).memory_text
    assert memory.get_user_l1_facts(ctx)["姓名"] == "张三"

    await memory.update_prompt_memory(
        ctx, MemoryDelta(key="语言", value="中文", source="user")
    )
    pending = hot.list_pending_deltas("t1", "u1")
    assert [d.key for d in pending] == ["语言"]
    note = await memory.finalize_session(ctx)
    assert note["pending_applied"] == 1
    assert memory.get_user_l1_facts(ctx)["语言"] == "中文"


@pytest.mark.asyncio
async def test_langgraph_hot_memory_supports_hermes_l1(tmp_path):
    pytest.importorskip("langgraph.store.memory")
    from langgraph.store.memory import InMemoryStore

    from memory.adapters.hot_memory_langgraph_store_adapter import (
        HotMemoryLangGraphStoreAdapter,
    )

    hot = HotMemoryLangGraphStoreAdapter(
        InMemoryStore(),
        hot_memory_max_chars=500,
        user_memory_max_chars=300,
    )
    memory = MemoryPortAdapter(
        store_dir=str(tmp_path / "memory"),
        hot_memory=hot,
        hot_memory_max_chars=500,
        user_memory_max_chars=300,
    )
    ctx = _ctx()

    result = memory.invoke_memory_tool(
        ctx, action="add", target="user", content="姓名: 李四"
    )
    assert result["success"] is True
    assert memory.get_user_l1_facts(ctx)["姓名"] == "李四"
    assert "李四" in memory.compose_prompt_snapshot(ctx).memory_text


@pytest.mark.asyncio
async def test_pending_apply_failure_keeps_unapplied_queue(tmp_path):
    memory = MemoryPortAdapter(store_dir=str(tmp_path / "memory"))
    ctx = _ctx()
    await memory.update_prompt_memory(
        ctx, MemoryDelta(key="语言", value="中文", source="user")
    )
    await memory.update_prompt_memory(
        ctx, MemoryDelta(key="时区", value="Asia/Shanghai", source="user")
    )

    original = memory.apply_memory_delta
    calls = 0

    async def flaky(context, delta):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated write failure")
        await original(context, delta)

    memory.apply_memory_delta = flaky
    applied = await memory.confirm_pending_deltas(ctx)
    assert applied == 1
    remaining = memory._hot.list_pending_deltas("t1", "u1")
    assert [d.key for d in remaining] == ["时区"]

    memory.apply_memory_delta = original
    applied_retry = await memory.confirm_pending_deltas(ctx)
    assert applied_retry == 1
    facts = memory.get_user_l1_facts(ctx)
    assert facts == {"语言": "中文", "时区": "Asia/Shanghai"}
    assert memory._hot.list_pending_deltas("t1", "u1") == []


@pytest.mark.asyncio
async def test_confirm_pending_honors_keep_old_conflict(tmp_path):
    memory = MemoryPortAdapter(store_dir=str(tmp_path / "memory"))
    ctx = _ctx()
    memory.invoke_memory_tool(
        ctx, action="add", target="user", content="姓名: 张三"
    )
    await memory.update_prompt_memory(
        ctx, MemoryDelta(key="姓名", value="李四", source="user")
    )
    applied = await memory.confirm_pending_deltas(
        ctx, conflict_strategy="keep_old"
    )
    assert applied == 0
    assert memory.get_user_l1_facts(ctx)["姓名"] == "张三"
    assert memory._hot.list_pending_deltas("t1", "u1") == []


@pytest.mark.asyncio
async def test_remember_conflict_strategy_keep_old_skips_without_hitl(tmp_path):
    memory = MemoryPortAdapter(store_dir=str(tmp_path / "memory"))
    ctx = _ctx()
    memory.invoke_memory_tool(
        ctx, action="add", target="user", content="姓名: 张三"
    )
    result = await memory.update_prompt_memory(
        ctx,
        MemoryDelta(key="姓名", value="王五", source="user"),
        require_hitl=False,
        conflict_strategy="keep_old",
    )
    assert result.get("skipped") is True
    assert memory.get_user_l1_facts(ctx)["姓名"] == "张三"


def test_hot_memory_writes_respect_char_limits(tmp_path):
    hot = HotMemoryFileAdapter(
        store_dir=str(tmp_path / "memory"),
        hot_memory_max_chars=40,
        user_memory_max_chars=30,
    )
    hot.merge_user_facts_upsert(
        "t1",
        "u1",
        [MemoryDelta(key="偏好", value="很长的偏好内容" * 20, source="user")],
    )
    assert len(hot.get_raw_user("t1", "u1")) <= 30

    hot.apply_delta(
        "t1",
        "u1",
        MemoryDelta(key="笔记", value="很长的记忆内容" * 20, source="memory"),
    )
    assert len(hot.get_raw_memory("t1")) <= 40


def test_debug_session_log_is_disabled_by_default(tmp_path, monkeypatch):
    from utils import debug_session_log as dsl

    for key in (
        "AGENT_DEBUG",
        "MEMORY_RUNTIME_DEBUG",
        "AGENT_PIPELINE_DEBUG",
        "AGENT_SESSION_DEBUG",
    ):
        monkeypatch.delenv(key, raising=False)
    log_path = tmp_path / "dbg.ndjson"
    monkeypatch.setenv("AGENT_SESSION_DEBUG_LOG", str(log_path))
    dsl.set_agent_dbg_enabled(None)
    try:
        dsl.agent_dbg("H", "loc", "msg", {"a": 1})
        assert not log_path.exists()

        monkeypatch.setenv("AGENT_DEBUG", "1")
        dsl.agent_dbg("H", "loc", "msg", {"a": 1})
        assert log_path.exists()
        assert "msg" in log_path.read_text(encoding="utf-8")
    finally:
        dsl.set_agent_dbg_enabled(None)


def test_postgresql_adapter_exposes_l2_production_methods():
    from infra.storage.adapters.postgresql.relational_adapter import (
        PostgreSQLAdapter,
    )

    for name in (
        "append_message",
        "get_session",
        "get_message",
        "get_session_parent_id",
        "get_messages_around",
        "get_session_bookend",
        "list_sessions_rich",
        "search_messages_ranked",
        "create_compression_child_session",
    ):
        assert callable(getattr(PostgreSQLAdapter, name, None)), name
