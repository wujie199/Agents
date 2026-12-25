# -*- coding: utf-8 -*-
"""LLM 路由：开关、跳过、真实调用与 Laya 回退。"""

from __future__ import annotations

import os
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agents.prompts.retrieval_llm import classify_intent_llm
from agents.roles.retrieval_router import resolve_intent_async
from agent_eval.program.adapters import ensure_local_env
from orchestration.chat.chat_config import ChatAgentConfig, load_chat_config


def _cfg(**kw) -> ChatAgentConfig:
    base = ChatAgentConfig(
        retrieval_orchestration=True,
        retrieval_laya_router=False,
        retrieval_llm_router=True,
        retrieval_router_confidence_min=0.6,
    )
    return replace(base, **kw) if kw else base


def _live_models():
    ensure_local_env()
    if not os.environ.get("GLODON_API_KEY"):
        pytest.skip("GLODON_API_KEY missing")
    from infra.model.config_path import resolve_models_config
    from infra.model.registry import ModelRegistry

    return ModelRegistry(config_path=resolve_models_config("config"))


def test_chat_yml_enables_llm_router():
    cfg = load_chat_config("config")
    assert cfg.retrieval_llm_router is True
    assert cfg.retrieval_router_role == "router_llm"


@pytest.mark.asyncio
async def test_hard_rule_skips_llm():
    cfg = _cfg()
    models = MagicMock()
    intent, source = await resolve_intent_async("帮我画条直路", cfg, models=models)
    assert intent == "skill"
    assert source == "hard_rule"
    models.get_model.assert_not_called()


@pytest.mark.asyncio
async def test_clear_knowledge_skips_llm():
    cfg = _cfg()
    models = MagicMock()
    intent, source = await resolve_intent_async(
        "扫地机器人激光导航有什么优点", cfg, models=models
    )
    assert intent == "knowledge"
    assert source == "regex"
    models.get_model.assert_not_called()


@pytest.mark.asyncio
async def test_ambiguous_query_invokes_llm():
    cfg = _cfg()

    async def _fake_llm(*_a, **_k):
        return "recall", 0.91

    with patch(
        "agents.prompts.retrieval_llm.classify_intent_llm",
        new=AsyncMock(side_effect=_fake_llm),
    ) as mocked:
        intent, source = await resolve_intent_async(
            "还记得吗", cfg, models=MagicMock()
        )
    mocked.assert_awaited()
    assert intent == "recall"
    assert source == "llm:0.91"


@pytest.mark.asyncio
async def test_llm_cannot_collapse_knowledge_to_recall():
    cfg = _cfg()

    async def _fake_llm(*_a, **_k):
        return "recall", 0.93

    with patch(
        "agents.prompts.retrieval_llm.classify_intent_llm",
        new=AsyncMock(side_effect=_fake_llm),
    ):
        intent, source = await resolve_intent_async(
            "那保修呢", cfg, models=MagicMock()
        )
    assert intent == "knowledge"
    assert source.startswith("regex:llm_rejected:")


def test_llm_cannot_clarify_non_vague_recall():
    from agents.roles.retrieval_router import validate_llm_intent

    assert not validate_llm_intent("还记得吗", _cfg(), "clarify")
    assert validate_llm_intent("帮我查一下", _cfg(), "clarify")


@pytest.mark.asyncio
async def test_low_confidence_llm_is_recorded_as_invoked():
    cfg = _cfg()

    async def _fake_llm(*_a, **_k):
        return "knowledge", 0.21

    with patch(
        "agents.prompts.retrieval_llm.classify_intent_llm",
        new=AsyncMock(side_effect=_fake_llm),
    ):
        intent, source = await resolve_intent_async(
            "还记得吗", cfg, models=MagicMock()
        )
    assert intent == "recall"
    assert source == "regex:llm_rejected:0.21"


@pytest.mark.asyncio
async def test_laya_reject_falls_through_to_llm():
    cfg = _cfg(retrieval_laya_router=True)
    with patch(
        "agents.roles.laya_router.classify_intent_laya",
        return_value=("recall", 0.88, {}),
    ), patch(
        "agents.prompts.retrieval_llm.classify_intent_llm",
        new=AsyncMock(return_value=("recall_and_knowledge", 0.93)),
    ) as mocked:
        intent, source = await resolve_intent_async(
            "上次说的那个品牌怎么样", cfg, models=MagicMock()
        )
    mocked.assert_awaited()
    assert intent == "recall_and_knowledge"
    assert source == "llm:0.93"


@pytest.mark.asyncio
async def test_laya_accept_skips_llm():
    cfg = _cfg(retrieval_laya_router=True)
    with patch(
        "agents.roles.laya_router.classify_intent_laya",
        return_value=("recall", 0.97, {}),
    ), patch(
        "agents.prompts.retrieval_llm.classify_intent_llm",
        new=AsyncMock(return_value=("knowledge", 0.99)),
    ) as mocked:
        intent, source = await resolve_intent_async(
            "还记得吗", cfg, models=MagicMock()
        )
    mocked.assert_not_called()
    assert intent == "recall"
    assert source == "laya:0.97"


@pytest.mark.asyncio
async def test_live_llm_classifies_ambiguous_recall():
    cfg = _cfg()
    models = _live_models()
    intent, confidence = await classify_intent_llm("还记得吗", cfg, models)
    assert intent in {
        "recall",
        "knowledge",
        "skill",
        "profile",
        "chitchat",
        "clarify",
        "recall_and_knowledge",
    }
    assert confidence > 0.0
    routed, source = await resolve_intent_async("还记得吗", cfg, models=models)
    assert source.startswith("llm:") or source.startswith("regex:llm_rejected:")
    assert routed
