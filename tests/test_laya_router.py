# -*- coding: utf-8 -*-
"""Laya 第三层路由：确认、拒识与回退。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from agents.roles.laya_router import classify_intent_laya, resolve_laya_model_dir
from agents.roles.retrieval_router import accept_laya_intent, resolve_intent_async
from orchestration.chat.chat_config import ChatAgentConfig, load_chat_config


def _cfg(**kw) -> ChatAgentConfig:
    base = ChatAgentConfig(
        retrieval_orchestration=True,
        retrieval_laya_router=True,
        retrieval_laya_confidence_min=0.6,
        retrieval_llm_router=False,
    )
    return replace(base, **kw) if kw else base


def test_laya_can_confirm_regex_intent():
    cfg = _cfg()
    assert accept_laya_intent("还记得吗", cfg, "recall", "recall", 0.91)


def test_laya_cannot_override_clear_knowledge():
    cfg = _cfg()
    assert not accept_laya_intent(
        "扫地机器人激光导航有什么优点",
        cfg,
        "knowledge",
        "recall",
        0.93,
    )


def test_laya_cannot_collapse_mixed_to_recall():
    cfg = _cfg()
    assert not accept_laya_intent(
        "上次说的那个品牌怎么样",
        cfg,
        "recall_and_knowledge",
        "recall",
        0.88,
    )


def test_laya_low_confidence_rejected():
    cfg = _cfg()
    assert not accept_laya_intent("还记得吗", cfg, "recall", "knowledge", 0.41)


@pytest.mark.asyncio
async def test_hard_rule_skips_laya():
    cfg = _cfg()
    with patch("agents.roles.laya_router.classify_intent_laya") as mocked:
        intent, source = await resolve_intent_async("帮我画条直路", cfg)
    assert intent == "skill"
    assert source == "hard_rule"
    mocked.assert_not_called()


@pytest.mark.asyncio
async def test_laya_confirms_ambiguous_recall():
    cfg = _cfg()
    with patch(
        "agents.roles.laya_router.classify_intent_laya",
        return_value=("recall", 0.97, {}),
    ):
        intent, source = await resolve_intent_async("还记得吗", cfg)
    assert intent == "recall"
    assert source == "laya:0.97"


@pytest.mark.asyncio
async def test_laya_reject_keeps_regex():
    cfg = _cfg()
    with patch(
        "agents.roles.laya_router.classify_intent_laya",
        return_value=("recall", 0.88, {}),
    ):
        intent, source = await resolve_intent_async("上次说的那个品牌怎么样", cfg)
    assert intent == "recall_and_knowledge"
    assert source.startswith("regex:laya_rejected:")


@pytest.mark.asyncio
async def test_laya_off_keeps_regex_source():
    cfg = _cfg(retrieval_laya_router=False)
    intent, source = await resolve_intent_async("还记得吗", cfg)
    assert intent == "recall"
    assert source == "regex"


def test_chat_yml_enables_laya_and_llm_router():
    cfg = load_chat_config("config")
    assert cfg.retrieval_laya_router is True
    assert "laya" in cfg.retrieval_laya_model_path.replace("\\", "/").lower()
    assert cfg.retrieval_laya_confidence_min == 0.6
    assert cfg.retrieval_llm_router is True
    assert cfg.retrieval_router_confidence_min == 0.6


@pytest.mark.skipif(
    resolve_laya_model_dir(ChatAgentConfig(retrieval_laya_router=True)) is None,
    reason="local Laya checkpoint missing",
)
def test_live_laya_classifies_tool_and_recall():
    cfg = ChatAgentConfig(
        retrieval_laya_router=True,
        retrieval_laya_model_path="D:/AI_coding/ocr/laya/multilingual",
    )
    skill_intent, skill_conf, _ = classify_intent_laya("帮我画条直路", cfg)
    recall_intent, recall_conf, _ = classify_intent_laya("还记得吗", cfg)
    assert skill_intent == "skill"
    assert skill_conf >= 0.6
    assert recall_intent == "recall"
    assert recall_conf >= 0.6
    assert Path(cfg.retrieval_laya_model_path).is_dir()


@pytest.mark.asyncio
@pytest.mark.skipif(
    resolve_laya_model_dir(ChatAgentConfig(retrieval_laya_router=True)) is None,
    reason="local Laya checkpoint missing",
)
async def test_live_laya_routing_cases():
    cfg = _cfg()
    hard_intent, hard_source = await resolve_intent_async("帮我画条直路", cfg)
    confirm_intent, confirm_source = await resolve_intent_async("还记得吗", cfg)
    know_intent, know_source = await resolve_intent_async("尘盒多久清理一次？", cfg)
    mixed_intent, mixed_source = await resolve_intent_async("上次说的那个品牌怎么样", cfg)
    assert hard_intent == "skill" and hard_source == "hard_rule"
    assert confirm_intent == "recall" and confirm_source.startswith("laya:")
    assert know_intent == "knowledge"
    assert know_source.startswith("laya:") or know_source.startswith("regex:laya_rejected:")
    assert mixed_intent == "recall_and_knowledge"
    assert mixed_source.startswith("regex:laya_rejected:")
