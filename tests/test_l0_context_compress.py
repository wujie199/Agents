# -*- coding: utf-8 -*-
"""L0 上下文压缩 Phase A 测试。"""

from __future__ import annotations

import pytest

from contracts.domain.context import RequestContext

from memory.adapters.context_compressor import (
    CompressorConfig,
    HermesContextCompressor,
    compressor_config_from_dict,
)
from memory.adapters.context_window_manager import (
    ContextWindowManager,
    dedupe_tool_results,
    prune_old_tool_results,
    repair_tool_message_pairs,
    truncate_tool_call_arguments,
)
from memory.application.l0_context import (
    apply_l0_to_turn_messages,
    cleanup_l0_session,
    clear_l0_state,
    maybe_compress_turn_context,
    maybe_precheck_l0_context,
)
from contracts.composition.run_context import RunContext


def _ctx(session: str = "s1") -> RequestContext:
    return RequestContext(
        tenant_id="t1",
        user_id="u1",
        session_id=session,
        trace_id="tr1",
        channel="test",
    )


def _long_text(n: int = 400) -> str:
    return "x" * n


def test_compressor_config_defaults():
    cfg = compressor_config_from_dict({})
    assert cfg.trigger_pct == 0.50
    assert cfg.compress_target_ratio == 0.20


@pytest.mark.asyncio
async def test_no_compress_below_threshold():
    comp = HermesContextCompressor(
        config=CompressorConfig(
            trigger_pct=0.5,
            context_window_tokens=1000,
            enabled=True,
        )
    )
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
    ]
    result = await comp.maybe_compress(messages, _ctx(), model_window=1000)
    assert result.savings_pct == 0.0
    assert result.compressed_messages is messages
    assert result.triggered is False


@pytest.mark.asyncio
async def test_compress_uses_prompt_tokens_when_provided(monkeypatch):
    comp = HermesContextCompressor(
        config=CompressorConfig(
            trigger_pct=0.5,
            context_window_tokens=1000,
            compress_target_ratio=0.2,
            anti_jitter_pct=0.01,
            tail_preserve=4,
            protect_first_n=2,
            enabled=True,
        )
    )

    async def _short_summary(head, context, **kwargs):
        return "[Context Summary]\ncompressed"

    monkeypatch.setattr(comp, "_generate_summary", _short_summary)

    messages = [
        {"role": "system", "content": "sys prefix"},
        {"role": "user", "content": "first question"},
        *[
            {"role": "user" if i % 2 == 0 else "assistant", "content": _long_text(300)}
            for i in range(12)
        ],
    ]
    result = await comp.maybe_compress(
        messages,
        _ctx(),
        model_window=1000,
        prompt_tokens=600,
    )
    assert result.triggered is True
    assert result.savings_pct >= 0.01
    assert any("[Context Summary" in str(m.get("content", "")) for m in result.compressed_messages)


@pytest.mark.asyncio
async def test_head_protection_keeps_system_and_first_user():
    comp = HermesContextCompressor(
        config=CompressorConfig(
            trigger_pct=0.1,
            context_window_tokens=500,
            compress_target_ratio=0.3,
            anti_jitter_pct=0.01,
            tail_preserve=2,
            protect_first_n=2,
            enabled=True,
        )
    )
    messages = [
        {"role": "system", "content": "L1 snapshot"},
        {"role": "user", "content": "first user"},
        {"role": "assistant", "content": _long_text(200)},
        {"role": "user", "content": _long_text(200)},
        {"role": "assistant", "content": _long_text(200)},
    ]
    result = await comp.maybe_compress(
        messages,
        _ctx(),
        model_window=500,
        prompt_tokens=200,
    )
    out = result.compressed_messages
    assert out[0]["content"] == "L1 snapshot"
    assert out[1]["content"] == "first user"


def test_prune_old_tool_results_outside_tail():
    messages = [
        {"role": "system", "content": "s"},
        {"role": "tool", "content": _long_text(250), "tool_call_id": "a"},
        {"role": "tool", "content": _long_text(250), "tool_call_id": "b"},
    ]
    pruned, count = prune_old_tool_results(messages, tail_start=2, min_chars=200)
    assert count == 1
    assert pruned[1]["content"] == "[tool result truncated]"
    assert len(pruned[2]["content"]) > 200


def test_repair_tool_message_pairs_adds_missing_results():
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call-1", "function": {"name": "search", "arguments": "{}"}}],
        },
    ]
    repaired = repair_tool_message_pairs(messages)
    assert len(repaired) == 2
    assert repaired[1]["role"] == "tool"
    assert repaired[1]["tool_call_id"] == "call-1"


def test_repair_tool_message_pairs_drops_orphan_tools():
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "tool", "content": "orphan", "tool_call_id": "x"},
    ]
    repaired = repair_tool_message_pairs(messages)
    assert len(repaired) == 1


@pytest.mark.asyncio
async def test_anti_jitter_rollback(monkeypatch):
    comp = HermesContextCompressor(
        config=CompressorConfig(
            trigger_pct=0.1,
            context_window_tokens=1000,
            compress_target_ratio=0.9,
            anti_jitter_pct=0.99,
            tail_preserve=2,
            protect_first_n=2,
            enabled=True,
        )
    )

    async def _tiny_summary(head, context, **kwargs):
        return "[Context Summary]\nshort"

    monkeypatch.setattr(comp, "_generate_summary", _tiny_summary)

    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "first"},
        *[{"role": "assistant", "content": _long_text(500)} for _ in range(6)],
    ]
    result = await comp.maybe_compress(
        messages,
        _ctx(),
        model_window=1000,
        prompt_tokens=500,
    )
    assert result.compressed_messages is messages
    assert result.savings_pct == 0.0


def test_context_window_manager_zones():
    mgr = ContextWindowManager(lambda t: max(1, len(t) // 4))
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "a" * 80},
        {"role": "user", "content": "b" * 80},
    ]
    zones = mgr.split_zones(messages, tail_token_budget=30)
    assert zones.protected_head[0]["role"] == "system"
    assert zones.protected_head[1]["content"] == "first"


def test_should_compress_uses_threshold():
    mgr = ContextWindowManager(lambda t: len(t))
    assert mgr.should_compress(500, 1000, trigger_pct=0.5) is True
    assert mgr.should_compress(499, 1000, trigger_pct=0.5) is False


def test_store_prompt_tokens_from_response():
    from memory.application.l0_context import (
        pop_last_prompt_tokens,
        store_prompt_tokens_from_response,
    )

    run = RunContext(request=_ctx())
    run.extra = {}

    class _Usage:
        prompt_tokens = 1234

    class _Resp:
        usage = _Usage()

    store_prompt_tokens_from_response(run, _Resp())
    assert pop_last_prompt_tokens(run) == 1234
    assert pop_last_prompt_tokens(run) is None


@pytest.mark.asyncio
async def test_apply_l0_to_turn_messages_replaces_history():
    run = RunContext(request=_ctx())
    run.extra = {
        "context_compressor": HermesContextCompressor(
            config=CompressorConfig(enabled=True)
        ),
        "_l0_context_state": {
            "memory_snapshot_hash": "hash1",
            "summary_message": {"role": "system", "content": "[Context Summary]\nx"},
            "tail_messages": [{"role": "assistant", "content": "recent"}],
        },
    }
    fresh = [
        {"role": "system", "content": "fresh L1"},
        {"role": "user", "content": "old hist user"},
        {"role": "assistant", "content": "old hist asst"},
        {"role": "user", "content": "new question"},
    ]
    out = apply_l0_to_turn_messages(run, fresh, memory_snapshot_hash="hash1")
    assert out[0]["content"] == "fresh L1"
    assert out[1]["content"] == "[Context Summary]\nx"
    assert out[2]["content"] == "recent"
    assert out[-1]["content"] == "new question"


def test_apply_l0_keeps_current_turn_evidence_and_drops_old():
    run = RunContext(request=_ctx())
    run.extra = {
        "context_compressor": HermesContextCompressor(
            config=CompressorConfig(enabled=True)
        ),
        "_l0_context_state": {
            "memory_snapshot_hash": "hash1",
            "summary_message": {"role": "system", "content": "[Context Summary]\nx"},
            "tail_messages": [
                {"role": "assistant", "content": "recent"},
                {
                    "role": "user",
                    "content": "【本轮检索材料】\n旧片段",
                },
            ],
        },
    }
    fresh = [
        {"role": "system", "content": "fresh L1"},
        {"role": "user", "content": "old hist user"},
        {
            "role": "user",
            "content": "【本轮检索材料】\n以下内容仅供本轮回答参考\n\n新片段",
        },
        {"role": "user", "content": "new question"},
    ]
    out = apply_l0_to_turn_messages(run, fresh, memory_snapshot_hash="hash1")
    joined = "\n".join(m["content"] for m in out)
    assert "旧片段" not in joined
    assert "新片段" in joined
    assert out[-2]["content"].startswith("【本轮检索材料】")
    assert out[-1]["content"] == "new question"


@pytest.mark.asyncio
async def test_l0_state_invalidated_on_l1_hash_change():
    run = RunContext(request=_ctx())
    run.extra = {
        "context_compressor": HermesContextCompressor(
            config=CompressorConfig(enabled=True)
        ),
        "_l0_context_state": {
            "memory_snapshot_hash": "old",
            "tail_messages": [{"role": "assistant", "content": "t"}],
        },
    }
    fresh = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q"},
    ]
    out = apply_l0_to_turn_messages(run, fresh, memory_snapshot_hash="new")
    assert len(out) == 2
    assert "_l0_context_state" not in run.extra


@pytest.mark.asyncio
async def test_maybe_compress_turn_context_stores_state(monkeypatch):
    run = RunContext(request=_ctx())
    comp = HermesContextCompressor(
        config=CompressorConfig(
            trigger_pct=0.1,
            context_window_tokens=800,
            compress_target_ratio=0.2,
            anti_jitter_pct=0.01,
            tail_preserve=4,
            protect_first_n=2,
            enabled=True,
        )
    )

    async def _short_summary(head, context, **kwargs):
        return "[Context Summary]\nok"

    monkeypatch.setattr(comp, "_generate_summary", _short_summary)
    run.extra = {"context_compressor": comp}
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "first"},
        *[{"role": "assistant", "content": _long_text(400)} for _ in range(8)],
        {"role": "assistant", "content": "latest"},
    ]
    await maybe_compress_turn_context(
        run,
        messages,
        memory_snapshot_hash="h1",
        prompt_tokens=300,
        model_window=800,
    )
    assert "_l0_context_state" in run.extra
    assert run.extra.get("_l0_compress_count") == 1
    clear_l0_state(run)
    assert "_l0_context_state" not in run.extra


def test_resolve_model_window_tokens_from_registry():
    from infra.model.registry import ModelRegistry

    from memory.application.l0_context import resolve_model_window_tokens
    from orchestration.chat.chat_config import ChatAgentConfig

    class _Models:
        def get_context_window_tokens(self, role):
            return 64000 if role == "main_llm" else None

    run = RunContext(request=_ctx(), models=_Models())
    cfg = ChatAgentConfig(context_window_tokens=128000)
    assert resolve_model_window_tokens(run, cfg) == 64000


def test_resolve_model_window_tokens_falls_back_to_chat_cfg():
    from memory.application.l0_context import resolve_model_window_tokens
    from orchestration.chat.chat_config import ChatAgentConfig

    run = RunContext(request=_ctx())
    cfg = ChatAgentConfig(context_window_tokens=96000)
    assert resolve_model_window_tokens(run, cfg) == 96000


def test_compressor_config_tail_and_precheck_defaults():
    cfg = compressor_config_from_dict({})
    assert cfg.tail_preserve == 20
    assert cfg.protect_first_n == 3
    assert cfg.precheck_pct == 0.85


def test_split_zones_protects_last_n_and_five_zones():
    mgr = ContextWindowManager(lambda t: max(1, len(t) // 4))
    messages = [
        {"role": "system", "content": "soul"},
        {"role": "system", "content": "L1 frozen"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "a1"},
        *[
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"}
            for i in range(12)
        ],
        {"role": "system", "content": "[MEMORY NUDGE] review"},
    ]
    zones = mgr.split_zones(
        messages,
        tail_token_budget=2,
        protect_first_n=3,
        protect_last_n=5,
    )
    assert zones.zone1[0]["content"] == "soul"
    assert zones.zone2[0]["content"] == "L1 frozen"
    assert zones.zone5[0]["content"].startswith("[MEMORY NUDGE]")
    assert len(zones.tail) >= 5
    assert zones.middle
    assert zones.protected_head[0]["content"] == "soul"


def test_split_zones_keeps_tool_pair_together():
    mgr = ContextWindowManager(lambda t: max(1, len(t) // 4))
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "old"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "function": {"name": "search", "arguments": "{}"}}],
        },
        {"role": "tool", "content": "result-1", "tool_call_id": "c1"},
        {"role": "user", "content": "next"},
        {"role": "assistant", "content": "latest"},
    ]
    zones = mgr.split_zones(
        messages,
        tail_token_budget=4,
        protect_first_n=2,
        protect_last_n=3,
    )
    roles = [m.get("role") for m in zones.tail]
    assert "tool" in roles
    tool_idx = roles.index("tool")
    assert tool_idx > 0
    assert roles[tool_idx - 1] == "assistant"
    assert zones.tail[tool_idx - 1].get("tool_calls")


def test_dedupe_and_truncate_tool_payloads():
    messages = [
        {"role": "system", "content": "s"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "function": {"name": "search", "arguments": "x" * 80}}
            ],
        },
        {"role": "tool", "content": "same-result", "tool_call_id": "c1"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c2", "function": {"name": "search", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "content": "same-result", "tool_call_id": "c2"},
        {"role": "user", "content": "tail"},
    ]
    deduped, dropped = dedupe_tool_results(messages, tail_start=5, head_end=1)
    assert dropped == 1
    assert deduped[2]["content"] == "[tool result truncated]"
    assert deduped[4]["content"] == "same-result"
    truncated, count = truncate_tool_call_arguments(
        messages, tail_start=5, max_chars=20, head_end=1
    )
    assert count == 1
    args = truncated[1]["tool_calls"][0]["function"]["arguments"]
    assert args.endswith("...[truncated]")


@pytest.mark.asyncio
async def test_iterative_summary_receives_previous(monkeypatch):
    comp = HermesContextCompressor(
        config=CompressorConfig(
            trigger_pct=0.1,
            context_window_tokens=800,
            compress_target_ratio=0.2,
            anti_jitter_pct=0.01,
            tail_preserve=2,
            protect_first_n=2,
            enabled=True,
        )
    )
    seen = {}

    async def _capture(head, context, **kwargs):
        seen["previous"] = kwargs.get("previous_summary")
        return "[CONTEXT COMPACTION — REFERENCE ONLY]\nupdated"

    monkeypatch.setattr(comp, "_generate_summary", _capture)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "system", "content": "[CONTEXT COMPACTION — REFERENCE ONLY]\nold"},
        {"role": "user", "content": "first"},
        *[{"role": "assistant", "content": _long_text(300)} for _ in range(8)],
    ]
    result = await comp.maybe_compress(
        messages, _ctx(), model_window=800, prompt_tokens=400
    )
    assert result.savings_pct > 0
    assert "old" in str(seen.get("previous") or "")
    summaries = [
        m for m in result.compressed_messages if "[CONTEXT COMPACTION" in str(m.get("content"))
    ]
    assert len(summaries) == 1


@pytest.mark.asyncio
async def test_consecutive_low_savings_pauses_auto_compress(monkeypatch):
    comp = HermesContextCompressor(
        config=CompressorConfig(
            trigger_pct=0.1,
            context_window_tokens=1000,
            compress_target_ratio=0.9,
            anti_jitter_pct=0.99,
            anti_jitter_consecutive=2,
            tail_preserve=2,
            protect_first_n=2,
            enabled=True,
        )
    )

    async def _tiny_summary(head, context, **kwargs):
        return "[Context Summary]\nshort"

    monkeypatch.setattr(comp, "_generate_summary", _tiny_summary)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "first"},
        *[{"role": "assistant", "content": _long_text(500)} for _ in range(6)],
    ]
    first = await comp.maybe_compress(messages, _ctx(), model_window=1000, prompt_tokens=500)
    second = await comp.maybe_compress(messages, _ctx(), model_window=1000, prompt_tokens=500)
    third = await comp.maybe_compress(messages, _ctx(), model_window=1000, prompt_tokens=500)
    assert first.triggered is True
    assert second.triggered is True
    assert comp.auto_compress_paused is True
    assert third.triggered is False
    assert third.compressed_messages is messages


@pytest.mark.asyncio
async def test_summary_failure_falls_back_to_prune(monkeypatch):
    comp = HermesContextCompressor(
        config=CompressorConfig(
            trigger_pct=0.1,
            context_window_tokens=800,
            compress_target_ratio=0.2,
            anti_jitter_pct=0.01,
            tail_preserve=2,
            protect_first_n=2,
            enabled=True,
        )
    )

    async def _fail(head, context, **kwargs):
        return None

    monkeypatch.setattr(comp, "_generate_summary", _fail)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "first"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "function": {"name": "search", "arguments": "{}"}}],
        },
        {"role": "tool", "content": _long_text(800), "tool_call_id": "c1"},
        {"role": "user", "content": "again"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c2", "function": {"name": "search", "arguments": "{}"}}],
        },
        {"role": "tool", "content": _long_text(800), "tool_call_id": "c2"},
        {"role": "assistant", "content": "latest"},
    ]
    result = await comp.maybe_compress(
        messages, _ctx(), model_window=800, prompt_tokens=400
    )
    assert result.triggered is True
    assert result.pruned_tool_results >= 1
    assert any(m.get("content") == "[tool result truncated]" for m in result.compressed_messages)


@pytest.mark.asyncio
async def test_precheck_compresses_before_llm(monkeypatch):
    run = RunContext(request=_ctx())
    comp = HermesContextCompressor(
        config=CompressorConfig(
            trigger_pct=0.5,
            context_window_tokens=200,
            compress_target_ratio=0.2,
            anti_jitter_pct=0.01,
            precheck_pct=0.85,
            tail_preserve=2,
            protect_first_n=2,
            enabled=True,
        )
    )

    async def _short_summary(head, context, **kwargs):
        return "[CONTEXT COMPACTION — REFERENCE ONLY]\nok"

    monkeypatch.setattr(comp, "_generate_summary", _short_summary)
    run.extra = {"context_compressor": comp}
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "first"},
        *[{"role": "assistant", "content": _long_text(400)} for _ in range(8)],
        {"role": "user", "content": "now"},
    ]
    out = await maybe_precheck_l0_context(
        run, messages, memory_snapshot_hash="h1", model_window=200
    )
    assert out is not messages
    assert any("[CONTEXT COMPACTION" in str(m.get("content", "")) for m in out)


def test_cleanup_l0_session_clears_state():
    run = RunContext(request=_ctx())
    comp = HermesContextCompressor(config=CompressorConfig(enabled=True))
    comp._auto_compress_paused = True
    run.extra = {
        "context_compressor": comp,
        "_l0_context_state": {"tail_messages": []},
        "_l0_compress_count": 2,
    }
    cleanup_l0_session(run)
    assert "_l0_context_state" not in run.extra
    assert "_l0_compress_count" not in run.extra
    assert comp.auto_compress_paused is False
