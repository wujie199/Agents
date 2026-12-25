# -*- coding: utf-8 -*-
"""检索意图 LLM 分类（router_llm）；失败时回退正则。"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Tuple

from orchestration.chat.chat_config import ChatAgentConfig
from agents.roles.retrieval_router import Intent, classify_intent

logger = logging.getLogger(__name__)

_VALID = frozenset({
    "recall",
    "knowledge",
    "skill",
    "profile",
    "chitchat",
    "clarify",
    "recall_and_knowledge",
})

_PROMPT = """你是检索路由助手。根据用户问题选择唯一意图标签。
标签说明：
- recall: 回忆过往对话、之前说过什么
- knowledge: 查知识库/产品/文档/事实
- recall_and_knowledge: 同时需要回忆过往对话和查知识库（如"上次问的那个方案怎么样了"）
- skill: 执行技能/工具/流程
- profile: 用户画像/部门/职位/CRM/LDAP
- chitchat: 寒暄/元对话/无需检索
- clarify: 问题不完整、缺少查询对象，应先澄清而非检索

示例：
- "我们上次讨论的架构方案进展如何" → recall_and_knowledge
- "帮我回忆一下之前说的技术选型" → recall
- "如何配置 Redis 集群" → knowledge
- "你好" → chitchat
- "帮我查一下" → clarify
- "帮我生成月度报告" → skill
- "我的部门是什么" → profile

只输出 JSON：{{"intent":"...", "confidence":0.0-1.0}}
用户问题：{query}
{recall_block}
"""


async def _invoke_router_llm(llm: Any, prompt: str) -> str:
    """经 ModelPort 调用；不直连 knowledge 改写模块。"""
    messages = [{"role": "user", "content": (prompt or "").strip()}]
    if hasattr(llm, "ainvoke"):
        response = await llm.ainvoke(messages)
    else:
        response = llm.invoke(messages)
    if hasattr(response, "choices") and response.choices:
        return str(getattr(response.choices[0].message, "content", None) or "").strip()
    if hasattr(response, "content"):
        return str(response.content or "").strip()
    return str(response or "").strip()


def _recall_block(candidates: Any) -> str:
    if not candidates:
        return ""
    lines: list[str] = []
    intents: list[str] = []
    for item in candidates:
        if isinstance(item, dict):
            intent = str(item.get("intent") or "").strip()
            text = str(item.get("text") or "").strip()
            score = item.get("score")
        else:
            intent = str(getattr(item, "intent", "") or "").strip()
            text = str(getattr(item, "text", "") or "").strip()
            score = getattr(item, "score", None)
        if intent and intent not in intents:
            intents.append(intent)
        if not intent:
            continue
        score_text = ""
        if score is not None:
            try:
                score_text = f" score={float(score):.2f}"
            except (TypeError, ValueError):
                score_text = ""
        if text:
            lines.append(f"- {intent}: {text}{score_text}")
        else:
            lines.append(f"- {intent}{score_text}")
    if not lines:
        return ""
    block = "语义召回的相近意图样例：\n" + "\n".join(lines[:8])
    if intents:
        block += "\n优先从这些候选意图中选择：" + "、".join(intents)
    return block


async def classify_intent_llm(
    query: str,
    cfg: ChatAgentConfig,
    models: Any,
    candidates: Any = None,
) -> Tuple[Intent, float]:
    from agents.roles.retrieval_router import classify_intent as regex_intent

    q = (query or "").strip()
    if not q:
        return "chitchat", 1.0
    try:
        llm = models.get_model(cfg.retrieval_router_role)
        prompt = _PROMPT.format(query=q[:500], recall_block=_recall_block(candidates))
        text = await _invoke_router_llm(llm, prompt)
        data = _parse_json(text)
        intent = str(data.get("intent", "")).lower()
        confidence = float(data.get("confidence", 0.0))
        if intent not in _VALID:
            return regex_intent(q, cfg), 0.0
        return intent, max(0.0, min(1.0, confidence))
    except Exception as e:
        logger.warning("LLM retrieval router failed, fallback regex: %s", e)
        return regex_intent(q, cfg), 0.0


def _parse_json(text: str) -> dict:
    text = (text or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{[^{}]+\}", text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return {}
