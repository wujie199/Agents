# -*- coding: utf-8 -*-
"""对话页脉冲等待不能取消仍在进行的流事件。"""

from __future__ import annotations

import asyncio

import pytest

from interfaces.web.app import poll_stream_task


@pytest.mark.asyncio
async def test_poll_stream_task_timeout_does_not_cancel():
    async def _slow():
        await asyncio.sleep(0.2)
        return "ready"

    task = asyncio.create_task(_slow())
    state, payload = await poll_stream_task(task, 0.05)
    assert state == "pending"
    assert payload is None
    assert not task.done()

    state, payload = await poll_stream_task(task, 1.0)
    assert state == "event"
    assert payload == "ready"


@pytest.mark.asyncio
async def test_poll_stream_task_stop():
    async def _stopped():
        raise StopAsyncIteration

    task = asyncio.create_task(_stopped())
    state, payload = await poll_stream_task(task, 1.0)
    assert state == "stop"
    assert payload is None
