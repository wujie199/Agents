# -*- coding: utf-8 -*-
"""Langfuse SDK LLM 追踪单元测试。"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from infra.infrastructure.observability.langfuse_llm import (
    bind_langfuse_request_context,
    clear_langfuse_request_context,
    is_valid_langfuse_trace_id,
    trace_llm_call_begin,
    trace_llm_call_end,
)


def test_is_valid_langfuse_trace_id():
    assert is_valid_langfuse_trace_id("a" * 32) is True
    assert is_valid_langfuse_trace_id("0123456789abcdef0123456789abcdef") is True
    assert is_valid_langfuse_trace_id("web-chat1") is False
    assert is_valid_langfuse_trace_id("gradio") is False
    assert is_valid_langfuse_trace_id("") is False


def test_trace_llm_call_begin_skips_invalid_trace_id():
    mock_client = MagicMock()
    mock_generation = MagicMock()
    mock_obs_cm = MagicMock()
    mock_obs_cm.__enter__.return_value = mock_generation
    mock_client.start_as_current_observation.return_value = mock_obs_cm

    mock_propagate_cm = MagicMock()

    bind_langfuse_request_context(
        user_id="u1",
        session_id="s1",
        trace_id="web-session1",
        tenant_id="t1",
    )
    try:
        with patch(
            "infra.infrastructure.observability.langfuse_llm._get_langfuse_client",
            return_value=mock_client,
        ):
            handle = trace_llm_call_begin(
                role="main_llm",
                profile_name="dashscope_chat",
                model_name="Atmropfyz6hxe",
                messages=[{"role": "user", "content": "hi"}],
            )
    finally:
        clear_langfuse_request_context()

    assert handle is not None
    kwargs = mock_client.start_as_current_observation.call_args.kwargs
    assert kwargs["trace_context"] is None
    assert kwargs["model"] == "Atmropfyz6hxe"
    assert kwargs["as_type"] == "generation"
    assert kwargs["metadata"]["app_trace_id"] == "web-session1"


def test_trace_llm_call_begin_uses_valid_trace_id():
    valid_id = "0123456789abcdef0123456789abcdef"
    mock_client = MagicMock()
    mock_generation = MagicMock()
    mock_obs_cm = MagicMock()
    mock_obs_cm.__enter__.return_value = mock_generation
    mock_client.start_as_current_observation.return_value = mock_obs_cm
    mock_propagate_cm = MagicMock()

    bind_langfuse_request_context(trace_id=valid_id)
    try:
        with patch(
            "infra.infrastructure.observability.langfuse_llm._get_langfuse_client",
            return_value=mock_client,
        ):
            handle = trace_llm_call_begin(
                role="main_llm",
                profile_name="dashscope_chat",
                model_name="Atmropfyz6hxe",
                messages=[{"role": "user", "content": "hi"}],
            )
    finally:
        clear_langfuse_request_context()

    assert handle is not None
    trace_context = mock_client.start_as_current_observation.call_args.kwargs["trace_context"]
    assert trace_context is not None
    assert trace_context["trace_id"] == valid_id


def test_trace_llm_stream_end_sets_model():
    mock_generation = MagicMock()
    handle = MagicMock()
    handle.generation = mock_generation
    handle.metadata = {"role": "main_llm"}
    handle.model_name = "Atmropfyz6hxe"
    handle._obs_cm = MagicMock()
    handle._propagate_cm = MagicMock()

    with patch(
        "infra.infrastructure.observability.langfuse_llm._flush_langfuse",
    ):
        from infra.infrastructure.observability.langfuse_llm import trace_llm_stream_end

        trace_llm_stream_end(
            handle,
            output="hello world",
            reasoning="think",
            elapsed_ms=88.0,
            model_name="Atmropfyz6hxe",
        )

    update_kwargs = mock_generation.update.call_args.kwargs
    assert update_kwargs["output"] == "hello world"
    assert update_kwargs["model"] == "Atmropfyz6hxe"
    assert update_kwargs["metadata"]["stream"] is True


def test_trace_llm_call_end_updates_model_and_usage():
    mock_generation = MagicMock()
    handle = MagicMock()
    handle.generation = mock_generation
    handle.metadata = {"role": "main_llm"}
    handle.model_name = "Atmropfyz6hxe"
    handle._obs_cm = MagicMock()
    handle._propagate_cm = MagicMock()

    response = MagicMock()
    response.model = "Atmropfyz6hxe"
    response.choices = [MagicMock(message=MagicMock(content="hello"))]
    usage = MagicMock(prompt_tokens=3, completion_tokens=5, total_tokens=8)
    response.usage = usage

    with patch(
        "infra.infrastructure.observability.langfuse_llm._extract_output_text",
        return_value="hello",
    ), patch(
        "infra.infrastructure.observability.langfuse_llm._flush_langfuse",
    ):
        trace_llm_call_end(handle, response, elapsed_ms=120.0)

    update_kwargs = mock_generation.update.call_args.kwargs
    assert update_kwargs["output"] == "hello"
    assert update_kwargs["model"] == "Atmropfyz6hxe"
    assert update_kwargs["usage_details"]["input"] == 3
    assert update_kwargs["usage_details"]["output"] == 5
    assert update_kwargs["metadata"]["elapsed_ms"] == 120.0
