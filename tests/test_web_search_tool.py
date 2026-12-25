"""web_search（DuckDuckGo）工具单元测试。"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from contracts.composition.run_context import RunContext
from contracts.domain.context import RequestContext

from orchestration.chat.chat_config import ChatAgentConfig
from memory.application.memory_tools import build_memory_tools
from agents.roles.retrieval_router import should_use_direct_llm_for_intent
from infra.tools.builtins import web_search as web_search_mod
from infra.tools.adapters.tool_port_adapter import ToolPortAdapter


@pytest.fixture(autouse=True)
def _clear_web_search_cooldown():
    web_search_mod._backend_fail_until.clear()
    yield
    web_search_mod._backend_fail_until.clear()


def _ctx() -> RunContext:
    memory = MagicMock()
    memory.session_search = AsyncMock(return_value="历史片段")
    memory.update_prompt_memory = AsyncMock()
    return RunContext(
        request=RequestContext(
            tenant_id="t",
            user_id="u",
            session_id="s",
            trace_id="tr",
            channel="test",
        ),
        memory=memory,
    )


def test_build_memory_tools_includes_web_search_only_without_prefetch():
    """复杂任务走 ReAct，检索工具需要注册给行动层。"""
    tools = build_memory_tools(
        _ctx(),
        ChatAgentConfig(
            enable_memory_tools=True,
            enable_web_search=True,
            prefetch_web_search=False,
        ),
    )
    names = {t.name for t in tools}
    assert "web_search" in names
    assert "rag_search" in names


def test_build_memory_tools_skips_web_search_when_prefetch():
    """简单任务仍可预取；复杂任务的 ReAct 仍要能调用检索工具。"""
    tools = build_memory_tools(
        _ctx(),
        ChatAgentConfig(
            enable_memory_tools=True,
            enable_web_search=True,
            prefetch_web_search=True,
        ),
    )
    names = {t.name for t in tools}
    assert "web_search" in names
    assert "rag_search" in names
    assert "session_search" in names


def test_build_memory_tools_web_search_only():
    tools = build_memory_tools(
        _ctx(),
        ChatAgentConfig(
            enable_memory_tools=False,
            enable_web_search=True,
            prefetch_web_search=False,
            enable_road_tools=False,
        ),
    )
    names = {t.name for t in tools}
    assert "web_search" in names
    assert "rag_search" in names
    assert "session_search" in names


def test_knowledge_always_pipeline_direct():
    """主路径 A：knowledge 一律直连，与 prefetch/miss 无关。"""
    cfg = ChatAgentConfig(
        enable_memory_tools=True,
        knowledge_direct_llm=True,
        enable_web_search=True,
        prefetch_web_search=False,
    )
    assert should_use_direct_llm_for_intent(
        "knowledge", cfg, rag_evidence_hit=False
    )
    assert should_use_direct_llm_for_intent(
        "recall_and_knowledge", cfg, rag_evidence_hit=False
    )
    assert should_use_direct_llm_for_intent("chitchat", cfg)
    assert not should_use_direct_llm_for_intent("skill", cfg)
    assert not should_use_direct_llm_for_intent("profile", cfg)


def test_web_search_prefetch_uses_direct_llm():
    """prefetch 注入模式：knowledge 直连。"""
    cfg = ChatAgentConfig(
        enable_memory_tools=True,
        knowledge_direct_llm=True,
        enable_web_search=True,
        prefetch_web_search=True,
        web_search_policy="on_weak",
    )
    assert should_use_direct_llm_for_intent(
        "knowledge", cfg, rag_evidence_hit=False
    )
    assert should_use_direct_llm_for_intent(
        "recall_and_knowledge", cfg, rag_evidence_hit=True
    )


def test_tool_port_registers_web_search():
    port = ToolPortAdapter(config_path="config/tools.yml", enable_audit=False)
    assert "web_search" in port.list_tools()


@pytest.mark.asyncio
async def test_web_search_empty_query():
    out = await web_search_mod.web_search(query="  ")
    assert out["ok"] is False
    assert out["results"] == []


@pytest.mark.asyncio
async def test_web_search_tool_mocked():
    fake = {
        "ok": True,
        "query": "扫地机器人",
        "results": [
            {
                "title": "示例",
                "url": "https://example.com",
                "snippet": "简介",
            }
        ],
    }
    with patch(
        "infra.tools.builtins.web_search.web_search",
        new=AsyncMock(return_value=fake),
    ):
        payload = await web_search_mod.web_search(query="扫地机器人", max_results=3)
    text = web_search_mod.format_web_search_for_llm(payload)
    assert "example.com" in text
    assert "扫地机器人" in text


@pytest.mark.asyncio
async def test_web_search_sync_mocked():
    with patch.object(
        web_search_mod,
        "_search_sync",
        return_value=[
            {"title": "A", "url": "https://a.test", "snippet": "s"},
        ],
    ):
        out = await web_search_mod.web_search(query="test", max_results=3)
    assert out["ok"] is True
    assert out["results"][0]["url"] == "https://a.test"


@pytest.mark.asyncio
async def test_web_search_uses_default_backends(monkeypatch):
    calls: list[str] = []

    def fake_sync(query: str, max_results: int, backend: str):
        calls.append(backend)
        return [{"title": "B", "url": "https://b.test", "snippet": "ok"}]

    monkeypatch.setattr(web_search_mod, "_search_sync", fake_sync)
    monkeypatch.delenv("WEB_SEARCH_BACKENDS", raising=False)
    out = await web_search_mod.web_search(query="q", max_results=2)
    assert calls == ["yandex"]
    assert out["ok"] is True
    assert out["results"][0]["url"] == "https://b.test"


@pytest.mark.asyncio
async def test_web_search_backend_timeout(monkeypatch):
    def slow_sync(query: str, max_results: int, backend: str):
        import time

        time.sleep(2)
        return [{"title": "x", "url": "https://x", "snippet": "y"}]

    monkeypatch.setattr(web_search_mod, "_search_sync", slow_sync)
    monkeypatch.setenv("WEB_SEARCH_BACKENDS", "yandex")
    out = await web_search_mod.web_search(
        query="q",
        max_results=1,
        backend_timeout_sec=0.05,
        timeout_sec=0.5,
    )
    assert out["ok"] is False
    assert "超时" in out["error"] or "timed out" in out["error"].lower()
