# -*- coding: utf-8 -*-
"""意图语义召回：向量相近样例，以及路由顺序。"""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agents.roles.intent_recall import candidate_intents, recall_similar_intents
from agents.roles.retrieval_router import resolve_intent_async
from orchestration.chat.chat_config import ChatAgentConfig, load_chat_config


class _FakeEmbedding:
    def __init__(self, table: dict[str, list[float]]):
        self.table = table

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [list(self.table[text]) for text in texts]

    async def aembed(self, texts: list[str]) -> list[list[float]]:
        return self.embed(texts)


def _cfg(**kw) -> ChatAgentConfig:
    base = ChatAgentConfig(
        retrieval_orchestration=True,
        retrieval_intent_recall=True,
        retrieval_laya_router=False,
        retrieval_llm_router=False,
        retrieval_intent_recall_min_score=0.5,
        retrieval_intent_recall_top_k=3,
    )
    return replace(base, **kw) if kw else base


def _models(table: dict[str, list[float]]) -> MagicMock:
    models = MagicMock()
    models.get_embedding_port.return_value = _FakeEmbedding(table)
    return models


@pytest.mark.asyncio
async def test_recall_returns_nearest_intent(tmp_path, monkeypatch):
    examples = tmp_path / "intent_examples.yml"
    examples.write_text(
        "examples:\n"
        "  - { intent: recall, text: 还记得吗 }\n"
        "  - { intent: knowledge, text: 尘盒多久清理一次 }\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "agents.roles.intent_recall._CACHE_PATH",
        tmp_path / "vectors.json",
    )
    monkeypatch.setattr("agents.roles.intent_recall._INDEX", {"key": "", "rows": []})
    cfg = _cfg(retrieval_intent_examples_path=str(examples))
    models = _models(
        {
            "还记得吗": [1.0, 0.0],
            "尘盒多久清理一次": [0.0, 1.0],
            "你还记得不": [0.98, 0.02],
        }
    )
    hits = await recall_similar_intents("你还记得不", cfg, models)
    assert hits
    assert hits[0].intent == "recall"
    assert hits[0].score > 0.9


def test_candidate_intents_keeps_regex_baseline():
    from agents.roles.intent_recall import IntentHit

    hits = [IntentHit("recall", "还记得吗", 0.91)]
    assert candidate_intents(hits, "knowledge") == ["recall", "knowledge"]


@pytest.mark.asyncio
async def test_pipeline_recalls_before_laya():
    cfg = _cfg(retrieval_laya_router=True)
    hits = []

    async def _fake_recall(*_a, **_k):
        from agents.roles.intent_recall import IntentHit

        hits.append("recall")
        return [IntentHit("recall", "还记得吗", 0.93)]

    seen: dict = {}

    def _fake_laya(query, cfg, candidates=None):
        seen["candidates"] = candidates
        return "recall", 0.96, {}

    with patch(
        "agents.roles.intent_recall.recall_similar_intents",
        new=AsyncMock(side_effect=_fake_recall),
    ), patch(
        "agents.roles.laya_router.classify_intent_laya",
        side_effect=_fake_laya,
    ):
        intent, source = await resolve_intent_async(
            "还记得吗", cfg, models=MagicMock()
        )
    assert hits == ["recall"]
    assert intent == "recall"
    assert source == "laya:0.96"
    assert seen["candidates"]
    assert any(getattr(item, "intent", "") == "recall" for item in seen["candidates"])


@pytest.mark.asyncio
async def test_hard_rule_skips_intent_recall():
    cfg = _cfg(retrieval_laya_router=True)
    with patch(
        "agents.roles.intent_recall.recall_similar_intents",
        new=AsyncMock(return_value=[]),
    ) as mocked:
        intent, source = await resolve_intent_async("帮我画条直路", cfg)
    assert intent == "skill"
    assert source == "hard_rule"
    mocked.assert_not_called()


def test_chat_yml_enables_intent_recall():
    cfg = load_chat_config("config")
    assert cfg.retrieval_intent_recall is True
    assert cfg.retrieval_intent_recall_top_k == 5
    assert cfg.retrieval_laya_router is True
    assert cfg.retrieval_llm_router is True
