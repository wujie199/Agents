"""chat_service 单元测试。"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from contracts.domain.context import RequestContext
from contracts.composition.run_context import RunContext

from orchestration.chat.chat_config import ChatAgentConfig
from orchestration.chat.chat_service import (
    ChatSessionHandle,
    execute_chat_turn,
    stream_chat_turn_events,
)

from orchestration.chat.chat_turn import ChatTurnResult


def _handle() -> ChatSessionHandle:
    return ChatSessionHandle(
        run_ctx=RunContext(
            request=RequestContext(
                tenant_id="t",
                user_id="u",
                session_id="s",
                trace_id="tr",
                channel="test",
            )
        ),
        chat_cfg=ChatAgentConfig(enable_memory_tools=False),
    )


@pytest.mark.asyncio
async def test_execute_chat_turn_direct():
    handle = _handle()
    mock_result = ChatTurnResult(assistant_text="ok", evidence_count=0)
    with patch(
        "orchestration.chat.chat_service.run_chat_turn",
        new=AsyncMock(return_value=mock_result),
    ) as mock_run:
        result = await execute_chat_turn(handle, "hi", engine="direct")
    assert result.assistant_text == "ok"
    mock_run.assert_awaited_once()


@pytest.mark.asyncio
async def test_stream_chat_turn_events():
    handle = _handle()
    mock_result = ChatTurnResult(
        assistant_text="hello world",
        evidence_count=2,
        rag_empty=False,
        history_turns=3,
    )
    with patch(
        "orchestration.chat.chat_service.execute_chat_turn",
        new=AsyncMock(return_value=mock_result),
    ):
        events = [
            json.loads(x)
            async for x in stream_chat_turn_events(
                handle, "hi", engine="langgraph", stream_mode="batch"
            )
        ]
    assert events[0]["type"] == "meta"
    assert events[0]["evidence_count"] == 2
    assert any(e["type"] == "delta" for e in events)
    assert events[-1]["type"] == "done"
    assert events[-1]["assistant_text"] == "hello world"


@pytest.mark.asyncio
async def test_stream_token_mode_direct():
    handle = _handle()
    mock_result = ChatTurnResult(
        assistant_text="你好",
        evidence_count=1,
        rag_empty=False,
        history_turns=1,
    )
    with patch(
        "orchestration.chat.chat_service.execute_chat_turn",
        new=AsyncMock(return_value=mock_result),
    ):
        events = [
            json.loads(x)
            async for x in stream_chat_turn_events(
                handle, "hi", engine="direct", stream_mode="batch"
            )
        ]
    assert events[0]["type"] == "meta"
    assert events[-1]["assistant_text"] == "你好"
