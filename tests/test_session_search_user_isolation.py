# -*- coding: utf-8 -*-
"""会话回忆/读写不得串用其它用户会话。"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from contracts.domain.context import RequestContext
from contracts.ports.memory import TurnRecord
from memory.adapters.memory_port_adapter import MemoryPortAdapter


def _make_adapter(archive: MagicMock, tmp_path) -> MemoryPortAdapter:
    hot = MagicMock()
    return MemoryPortAdapter(
        store_dir=str(tmp_path / "mem"),
        archive_db=archive,
        hot_memory=hot,
        privacy=None,
        session_hybrid_search=False,
        session_search_rerank=False,
        session_search_cold_fallback=False,
    )


def _foreign_session():
    return {
        "session_id": "chat1",
        "tenant_id": "tenant1",
        "user_id": "user1",
    }


def _user2_on_chat1() -> RequestContext:
    return RequestContext(
        tenant_id="tenant1",
        user_id="user2",
        session_id="chat1",
        trace_id="t",
        channel="web",
    )


@pytest.mark.asyncio
async def test_session_search_denies_other_users_session(tmp_path):
    """scope=session 且 session 属他人 → 空结果，不走 fallback 串读。"""
    archive = MagicMock()
    archive.get_session = AsyncMock(return_value=_foreign_session())
    archive.search_messages = AsyncMock(
        return_value=[
            {
                "message_id": "m1",
                "session_id": "chat1",
                "role": "user",
                "content": "道路施工图",
                "ts": "2026-07-14T23:09:01",
            }
        ]
    )
    archive.select_many = AsyncMock(
        return_value=[
            {
                "message_id": "m1",
                "session_id": "chat1",
                "role": "user",
                "content": "道路施工图",
                "ts": "2026-07-14T23:09:01",
            }
        ]
    )
    adapter = _make_adapter(archive, tmp_path)
    adapter._ensure_session_vector_index_version = AsyncMock()

    detail = await adapter.session_search_detail(
        "道路施工图",
        _user2_on_chat1(),
        limit=3,
        scope="session",
        prefer_user_role=True,
    )
    assert detail.sources == []
    assert "No relevant" in (detail.summary or "")
    archive.search_messages.assert_not_called()
    archive.select_many.assert_not_called()


@pytest.mark.asyncio
async def test_fallback_requires_session_ownership(tmp_path):
    archive = MagicMock()
    archive.get_session = AsyncMock(return_value=_foreign_session())
    archive.select_many = AsyncMock(return_value=[])
    adapter = _make_adapter(archive, tmp_path)
    out = await adapter._search_user_messages_fallback(
        "道路施工图", _user2_on_chat1(), session_id="chat1", limit=5
    )
    assert out == []
    archive.select_many.assert_not_called()


@pytest.mark.asyncio
async def test_filter_messages_by_ownership_drops_foreign_sessions(tmp_path):
    archive = MagicMock()

    async def _get_session(sid: str):
        if sid == "own":
            return {"session_id": "own", "tenant_id": "t1", "user_id": "u1"}
        return {"session_id": sid, "tenant_id": "t1", "user_id": "other"}

    archive.get_session = AsyncMock(side_effect=_get_session)
    adapter = _make_adapter(archive, tmp_path)
    ctx = RequestContext(
        tenant_id="t1",
        user_id="u1",
        session_id="own",
        trace_id="t",
        channel="web",
    )
    msgs = [
        {
            "message_id": "a",
            "session_id": "own",
            "role": "user",
            "content": "我的消息",
            "ts": "1",
        },
        {
            "message_id": "b",
            "session_id": "foreign",
            "role": "user",
            "content": "别人的消息",
            "ts": "2",
        },
    ]
    out = await adapter._filter_messages_by_ownership(msgs, ctx)
    assert [m["message_id"] for m in out] == ["a"]


@pytest.mark.asyncio
async def test_list_recent_turns_denies_foreign_session(tmp_path):
    """meta_recent 主路径：他人 session_id 不得读出消息。"""
    archive = MagicMock()
    archive.get_session = AsyncMock(return_value=_foreign_session())
    archive.select_many = AsyncMock(
        return_value=[
            {
                "message_id": "m1",
                "session_id": "chat1",
                "role": "user",
                "content": "道路施工图",
                "ts": "1",
            }
        ]
    )
    adapter = _make_adapter(archive, tmp_path)
    rows = await adapter.list_recent_turns(_user2_on_chat1(), limit=10)
    assert rows == []
    archive.select_many.assert_not_called()


@pytest.mark.asyncio
async def test_list_turns_denies_foreign_session(tmp_path):
    archive = MagicMock()
    archive.get_session = AsyncMock(return_value=_foreign_session())
    archive.select_many = AsyncMock(return_value=[{"message_id": "m1"}])
    adapter = _make_adapter(archive, tmp_path)
    rows = await adapter.list_turns(_user2_on_chat1(), limit=10)
    assert rows == []
    archive.select_many.assert_not_called()


@pytest.mark.asyncio
async def test_ensure_session_rejects_foreign_owner(tmp_path):
    archive = MagicMock()
    archive.get_session = AsyncMock(return_value=_foreign_session())
    archive.upsert_session = AsyncMock()
    adapter = _make_adapter(archive, tmp_path)
    with pytest.raises(PermissionError, match="belongs to another user"):
        await adapter.ensure_session(_user2_on_chat1())
    archive.upsert_session.assert_not_called()


@pytest.mark.asyncio
async def test_persist_turn_rejects_foreign_session(tmp_path):
    archive = MagicMock()
    archive.get_session = AsyncMock(return_value=_foreign_session())
    archive.upsert_session = AsyncMock()
    archive.insert_message = AsyncMock()
    archive.append_message = AsyncMock()
    adapter = _make_adapter(archive, tmp_path)
    adapter._ensure_session_vector_index_version = AsyncMock()
    turn = TurnRecord(role="user", content="串写测试", ts="2026-01-01T00:00:00")
    with pytest.raises(PermissionError, match="belongs to another user"):
        await adapter.persist_turn(_user2_on_chat1(), turn)
    archive.insert_message.assert_not_called()
    archive.append_message.assert_not_called()


@pytest.mark.asyncio
async def test_ensure_session_creates_when_missing(tmp_path):
    archive = MagicMock()
    archive.get_session = AsyncMock(return_value=None)
    archive.upsert_session = AsyncMock()
    adapter = _make_adapter(archive, tmp_path)
    ctx = RequestContext(
        tenant_id="tenant1",
        user_id="user2",
        session_id="chat_new",
        trace_id="t",
        channel="web",
    )
    await adapter.ensure_session(ctx)
    archive.upsert_session.assert_awaited_once()
    payload = archive.upsert_session.await_args.args[0]
    assert payload["session_id"] == "chat_new"
    assert payload["user_id"] == "user2"
    assert payload["tenant_id"] == "tenant1"
