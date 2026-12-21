"""memory_metrics 单元测试。"""

from __future__ import annotations

from contracts.domain.context import RequestContext
from contracts.composition.run_context import RunContext

from infra.infrastructure.observability.adapter import (
    ObservabilityPortAdapter,
)

from memory.application.memory_metrics import (
    get_memory_metric_stats,
    get_memory_metric_stats_from_obs,
    prometheus_text,
    record_chat_turn,
    record_l1_confirm,
)


def _ctx_with_obs() -> RunContext:
    obs = ObservabilityPortAdapter(service_name="test")
    return RunContext(
        request=RequestContext(
            tenant_id="t",
            user_id="u",
            session_id="s",
            trace_id="tr",
            channel="test",
        ),
        observability=obs,
    )


def test_record_chat_turn_metrics():
    ctx = _ctx_with_obs()
    record_chat_turn(
        ctx,
        evidence_count=2,
        rag_empty=False,
        history_turns=3,
        engine="langgraph",
    )
    stats = get_memory_metric_stats(ctx)
    assert "memory.chat.turn" in stats
    assert stats["memory.chat.turn"]["count"] == 1
    assert stats["memory.chat.evidence_count"]["sum"] == 2.0


def test_prometheus_text_filters_memory_prefix():
    ctx = _ctx_with_obs()
    record_l1_confirm(ctx, 2)
    ctx.observability.record_metric("other.metric", 1.0)
    text = prometheus_text(ctx)
    assert "memory.l1.confirm_total" in text
    assert "other.metric" not in text


def test_prometheus_text_includes_graph_and_agent_metrics():
    ctx = _ctx_with_obs()
    ctx.observability.record_metric("graph.node.duration_ms", 12.0)
    ctx.observability.record_metric("agent.llm.duration_ms", 200.0)
    ctx.observability.record_metric("agent.tool.calls_total", 1.0)
    ctx.observability.record_metric("agent.tool.duration_ms", 45.0)
    text = prometheus_text(ctx)
    assert "graph.node.duration_ms_total" in text
    assert "agent.llm.duration_ms_total" in text
    assert "agent.tool.calls_total_total" in text
    assert "agent.tool.duration_ms_total" in text


def test_stats_from_shared_observability():
    obs = ObservabilityPortAdapter(service_name="shared")
    obs.record_metric("memory.purge", 1.0)
    stats = get_memory_metric_stats_from_obs(obs)
    assert stats["memory.purge"]["count"] == 1
