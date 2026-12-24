# -*- coding: utf-8 -*-
"""Langfuse 全链路 trace 单元测试。"""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock, patch

from contracts.domain.evidence import Evidence, EvidenceBundle, SourceType
from infra.infrastructure.observability.langfuse_llm import (
    get_langfuse_request_context,
    is_valid_langfuse_trace_id,
)
from infra.infrastructure.observability.langfuse_trace import (
    LangfuseSpanHandle,
    begin_langfuse_turn,
    end_langfuse_turn,
    ensure_langfuse_trace_id,
    langfuse_span_begin,
    langfuse_span_end,
    langfuse_stage,
    langfuse_stage_sync,
    set_stage_io,
    summarize_for_langfuse,
)


def test_ensure_langfuse_trace_id_normalizes_invalid():
    tid = ensure_langfuse_trace_id("web-abc")
    assert is_valid_langfuse_trace_id(tid)
    valid = "a" * 32
    assert ensure_langfuse_trace_id(valid) == valid


def test_summarize_for_langfuse_evidence_bundle():
    bundle = EvidenceBundle(
        evidences=[
            Evidence(
                id="e1",
                content="洛阳特产有牡丹饼等",
                source_type=SourceType.VECTOR,
                score=0.9,
            )
        ],
        empty=False,
        plan={"mode": "hybrid"},
    )
    out = summarize_for_langfuse(bundle)
    assert out["evidence_count"] == 1
    assert out["top"][0]["id"] == "e1"
    assert "牡丹" in out["top"][0]["preview"]


def test_summarize_for_langfuse_ignores_magicmock():
    from unittest.mock import MagicMock

    out = summarize_for_langfuse(MagicMock())
    assert isinstance(out, str)
    assert "MagicMock" in out


def test_begin_and_end_langfuse_turn():
    mock_client = MagicMock()
    mock_obs = MagicMock()
    mock_obs_cm = MagicMock()
    mock_obs_cm.__enter__.return_value = mock_obs
    mock_client.start_as_current_observation.return_value = mock_obs_cm
    del mock_client.start_observation

    with patch(
        "infra.infrastructure.observability.langfuse_trace.langfuse_llm_enabled",
        return_value=True,
    ), patch(
        "infra.infrastructure.observability.langfuse_trace._get_langfuse_client",
        return_value=mock_client,
    ), patch(
        "infra.infrastructure.observability.langfuse_trace._flush_langfuse",
    ):
        ok = begin_langfuse_turn(
            user_id="u1",
            session_id="s1",
            trace_id="web-1",
            tenant_id="t1",
            engine="langgraph",
            enable_rag=True,
            user_input="你好",
        )
        ctx = get_langfuse_request_context()
        assert is_valid_langfuse_trace_id(ctx.get("trace_id"))
        assert ctx.get("engine") == "langgraph"
        assert ctx.get("enable_rag") == "true"
        assert mock_client.start_as_current_observation.call_count == 0

        end_langfuse_turn(
            user_input="你好",
            assistant_text="你好，有什么可以帮你？",
            trace_id=ctx.get("trace_id"),
            user_id="u1",
            session_id="s1",
            tenant_id="t1",
            engine="langgraph",
            enable_rag=True,
            evidence_count=2,
        )

    assert ok is True
    assert mock_client.start_as_current_observation.call_count == 1
    begin_kwargs = mock_client.start_as_current_observation.call_args.kwargs
    assert begin_kwargs["name"] == "chat.turn"
    assert begin_kwargs["input"] == {"user_input": "你好"}
    mock_obs.update.assert_called_once()
    assert mock_obs.update.call_args.kwargs.get("output") == "你好，有什么可以帮你？"
    assert mock_obs.update.call_args.kwargs.get("metadata", {}).get("phase") == "complete"
    mock_obs_cm.__exit__.assert_called_once()


def test_end_langfuse_turn_rebinds_when_context_lost():
    mock_client = MagicMock()
    mock_obs = MagicMock()
    mock_obs_cm = MagicMock()
    mock_obs_cm.__enter__.return_value = mock_obs
    mock_client.start_as_current_observation.return_value = mock_obs_cm
    del mock_client.start_observation
    explicit_tid = "a" * 32

    with patch(
        "infra.infrastructure.observability.langfuse_trace.langfuse_llm_enabled",
        return_value=True,
    ), patch(
        "infra.infrastructure.observability.langfuse_trace._get_langfuse_client",
        return_value=mock_client,
    ), patch(
        "infra.infrastructure.observability.langfuse_trace._flush_langfuse",
    ):
        begin_langfuse_turn(
            user_id="u1",
            session_id="s1",
            trace_id=explicit_tid,
            user_input="你好",
        )
        from infra.infrastructure.observability.langfuse_llm import clear_langfuse_request_context

        clear_langfuse_request_context()
        end_langfuse_turn(
            user_input="你好",
            assistant_text="回复",
            trace_id=explicit_tid,
            user_id="u1",
            session_id="s1",
        )

    assert mock_client.start_as_current_observation.call_count == 1
    kwargs = mock_client.start_as_current_observation.call_args.kwargs
    assert kwargs["name"] == "chat.turn"
    assert kwargs["input"] == {"user_input": "你好"}
    mock_obs.update.assert_called_once()
    assert mock_obs.update.call_args.kwargs.get("output") == "回复"


def test_langfuse_span_end_prefers_end_with_output_on_start_observation_path():
    mock_obs = MagicMock()
    handle = LangfuseSpanHandle(mock_obs, None, name="chat.turn")
    langfuse_span_end(
        handle,
        output="assistant reply",
        metadata={"phase": "complete"},
    )
    mock_obs.end.assert_called_once()
    assert mock_obs.end.call_args.kwargs.get("output") == "assistant reply"
    mock_obs.update.assert_not_called()


def test_summarize_for_langfuse_double_pass_preserves_lists():
    """set_stage_io 二次 summarize 时 list 字段不得变成 list[N]。"""
    bundle = EvidenceBundle(
        evidences=[
            Evidence(
                id="e1",
                content="道路平面设计 3.1",
                source_type=SourceType.VECTOR,
                score=0.99,
            )
        ],
        empty=False,
        plan={"mode": "hybrid"},
    )
    once = summarize_for_langfuse(bundle)
    twice = summarize_for_langfuse(once)
    assert isinstance(twice["top"], list)
    assert twice["top"][0]["preview"]
    assert "道路" in twice["top"][0]["preview"]

    router_out = {
        "intent": "knowledge",
        "channels": ["RAG"],
        "skipped": {},
        "recall_strategy": "semantic",
    }
    router_twice = summarize_for_langfuse(summarize_for_langfuse(router_out))
    assert router_twice["channels"] == ["RAG"]
    assert router_twice["intent"] == "knowledge"


def test_set_stage_io_double_summarize_router_channels():
    attrs: dict = {}
    set_stage_io(
        attrs,
        output={
            "intent": "knowledge",
            "channels": ["RAG", "SESSION_SEARCH"],
            "queries": ["道路平面设计"],
        },
    )
    out = attrs["_lf_output"]
    assert out["channels"] == ["RAG", "SESSION_SEARCH"]
    assert out["queries"] == ["道路平面设计"]


def test_summarize_web_prefetch():
    from infra.infrastructure.observability.langfuse_trace import summarize_web_prefetch

    out = summarize_web_prefetch(
        {
            "ok": True,
            "results": [
                {"title": "洛阳特产", "url": "https://example.com/a"},
                {"title": "牡丹饼", "url": "https://example.com/b"},
            ],
        }
    )
    assert out["ok"] is True
    assert out["result_count"] == 2
    assert out["top"][0]["title"] == "洛阳特产"


def test_langfuse_span_begin_end():
    mock_client = MagicMock()
    mock_obs = MagicMock()
    mock_obs_cm = MagicMock()
    mock_obs_cm.__enter__.return_value = mock_obs
    mock_client.start_as_current_observation.return_value = mock_obs_cm
    del mock_client.start_observation

    with patch(
        "infra.infrastructure.observability.langfuse_trace._get_langfuse_client",
        return_value=mock_client,
    ):
        handle = langfuse_span_begin(
            "graph.prepare",
            as_type="span",
            input={"user_input": "hi"},
            metadata={"node": "prepare"},
        )
        langfuse_span_end(
            handle,
            output={"ok": True},
            metadata={"duration_ms": 12.3},
        )

    mock_client.start_as_current_observation.assert_called_once()
    kwargs = mock_client.start_as_current_observation.call_args.kwargs
    assert kwargs["name"] == "graph.prepare"
    assert kwargs["input"] == {"user_input": "hi"}
    mock_obs.update.assert_called_once()
    assert mock_obs.update.call_args.kwargs.get("output") == {"ok": True}
    mock_obs_cm.__exit__.assert_called_once()


def test_langfuse_span_end_swallows_detach_value_error():
    mock_obs = MagicMock()
    mock_cm = MagicMock()
    mock_cm.__exit__.side_effect = ValueError(
        "Token was created in a different Context"
    )
    handle = type(
        "H",
        (),
        {"observation": mock_obs, "_obs_cm": mock_cm, "name": "x"},
    )()
    langfuse_span_end(handle)


def test_langfuse_stage_records_input_output():
    mock_client = MagicMock()
    mock_obs = MagicMock()
    mock_client.start_observation.return_value = mock_obs

    with patch(
        "infra.infrastructure.observability.langfuse_trace._get_langfuse_client",
        return_value=mock_client,
    ):
        with langfuse_stage_sync(
            "ROUTER.build_plan",
            input={"query": "洛阳特产"},
        ) as attrs:
            set_stage_io(attrs, output={"intent": "knowledge"})

        async def _run():
            async with langfuse_stage(
                "RAG.route_and_retrieve",
                input={"query": "洛阳特产"},
            ) as attrs:
                set_stage_io(attrs, output={"evidence_count": 3})

        asyncio.run(_run())

    assert mock_client.start_observation.call_count == 2
    first_kwargs = mock_client.start_observation.call_args_list[0].kwargs
    assert first_kwargs["input"]["query"] == "洛阳特产"
    assert mock_obs.end.call_count >= 2
    outputs = [
        c.kwargs.get("output")
        for c in mock_obs.end.call_args_list
        if c.kwargs.get("output") is not None
    ]
    assert {"intent": "knowledge"} in outputs
    assert {"evidence_count": 3} in outputs
