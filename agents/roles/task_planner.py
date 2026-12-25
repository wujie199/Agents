# -*- coding: utf-8 -*-
"""简单/复杂任务判断，以及复杂任务的短计划。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Sequence

from agents.context_builder import (
    is_knowledge_like,
    is_skill_query,
    is_vague_query,
    should_run_rag,
)
from orchestration.chat.chat_config import ChatAgentConfig

_FOLLOWUP_RE = re.compile(
    r"(那个|这个|它|刚才那个|上面那个|前面那个|刚才说的)"
)
_SEQUENTIAL_RE = re.compile(
    r"先.{1,40}(再|然后|接着)|然后|接着|之后再|查完.{0,12}再|"
    r"(查|检索|搜索|看看).{0,24}(再|然后|并).{0,12}(画|生成|执行|写|做)"
)
_MULTI_RESOURCE_RE = re.compile(
    r"(规范|标准|资料|文档|知识库).{0,16}(画|绘制)|"
    r"(画|绘制).{0,16}(规范|标准|资料|文档)"
)


@dataclass(frozen=True)
class TaskDecision:
    """一轮任务能不能一步做完。"""

    task_kind: str
    one_step: bool
    reason: str
    resolved_query: str
    used_history: bool
    steps: tuple[dict[str, Any], ...] = ()


def _history_rows(history: Optional[Sequence[dict]]) -> list[dict]:
    rows: list[dict] = []
    for item in history or []:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "")
        content = str(item.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            rows.append({"role": role, "content": content})
    return rows


def last_user_text(history: Optional[Sequence[dict]]) -> str:
    for row in reversed(_history_rows(history)):
        if row["role"] == "user":
            return row["content"]
    return ""


def recent_history_for_intent(
    history: Optional[Sequence[dict]],
    *,
    max_messages: int = 4,
) -> list[dict]:
    """意图识别只用最近几条对话，不带检索材料和工具结果。"""
    rows = _history_rows(history)
    if max_messages <= 0:
        return []
    return rows[-max_messages:]


def needs_history_grounding(query: str) -> bool:
    q = (query or "").strip()
    if not q:
        return False
    if _FOLLOWUP_RE.search(q):
        return True
    if is_vague_query(q):
        return False
    return len(q) <= 12 and bool(re.search(r"(呢|怎么样|咋样|如何)$", q))


def ground_query_with_history(
    query: str,
    history: Optional[Sequence[dict]] = None,
) -> tuple[str, bool]:
    """跟问句补上上一句用户原话，供意图识别使用。"""
    q = (query or "").strip()
    if not needs_history_grounding(q):
        return q, False
    previous = last_user_text(history)
    if not previous or previous == q:
        return q, False
    return f"{previous}。补充问题：{q}", True


def _step(index: int, action: str, goal: str, *, optional: bool = False) -> dict[str, Any]:
    return {
        "id": index,
        "action": action,
        "goal": goal,
        "optional": optional,
    }


def build_task_steps(query: str, intent: str) -> tuple[dict[str, Any], ...]:
    """复杂任务的短计划。简单任务返回空。"""
    q = (query or "").strip()
    steps: list[dict[str, Any]] = []
    if intent == "recall_and_knowledge":
        steps = [
            _step(1, "session_search", "找回上次相关对话"),
            _step(2, "rag_search", "按回忆到的主题查知识库"),
            _step(3, "web_search", "知识库不够时再联网", optional=True),
            _step(4, "answer", "合并已有结果回答，不编造"),
        ]
    elif is_skill_query(q) and (
        should_run_rag(q, ChatAgentConfig()) or is_knowledge_like(q) or _MULTI_RESOURCE_RE.search(q)
    ):
        steps = [
            _step(1, "rag_search", "先查清规范或资料"),
            _step(2, "run_skill", "再按资料调用技能或画图"),
            _step(3, "answer", "汇总工具结果"),
        ]
    elif _SEQUENTIAL_RE.search(q) or _MULTI_RESOURCE_RE.search(q):
        steps = [
            _step(1, "session_search", "如需上下文，先查相关对话", optional=True),
            _step(2, "rag_search", "按当前问题查知识库", optional=True),
            _step(3, "run_skill", "需要动手时再调用技能", optional=True),
            _step(4, "web_search", "库内资料不够时再联网", optional=True),
            _step(5, "answer", "按计划结果回答"),
        ]
    return tuple(steps)


def classify_task(
    query: str,
    intent: str,
    cfg: ChatAgentConfig,
    history: Optional[Sequence[dict]] = None,
) -> TaskDecision:
    """判断这一轮是简单任务还是复杂任务。"""
    resolved, used_history = ground_query_with_history(query, history)
    q = (query or "").strip()
    check = resolved or q

    if intent in ("chitchat", "clarify", "profile"):
        return TaskDecision("simple", True, "single_intent", resolved, used_history)
    if intent == "recall_and_knowledge":
        steps = build_task_steps(check, intent)
        return TaskDecision("complex", False, "mixed_recall_knowledge", resolved, used_history, steps)
    if intent == "skill" and not (
        _SEQUENTIAL_RE.search(check) or _MULTI_RESOURCE_RE.search(check)
    ):
        return TaskDecision("simple", True, "single_skill", resolved, used_history)
    if intent in ("knowledge", "recall", "legacy") and not (
        _SEQUENTIAL_RE.search(q) or _MULTI_RESOURCE_RE.search(q)
    ):
        return TaskDecision("simple", True, "single_lookup", resolved, used_history)

    if (
        intent == "skill"
        or _SEQUENTIAL_RE.search(check)
        or _MULTI_RESOURCE_RE.search(check)
        or (is_skill_query(check) and should_run_rag(check, cfg))
    ):
        steps = build_task_steps(check, intent)
        reason = "sequential_or_multi_resource"
        return TaskDecision("complex", False, reason, resolved, used_history, steps)

    return TaskDecision("simple", True, "default_simple", resolved, used_history)


def format_task_plan_hint(steps: Iterable[dict[str, Any]], *, reason: str = "") -> str:
    """把短计划写成 ReAct 可执行的工具提示。"""
    rows = [step for step in steps if isinstance(step, dict)]
    if not rows:
        return ""
    lines = [
        "【任务计划】这是复杂任务，不能一步做完。请按下面步骤调用工具，看完结果再继续。",
        "工具失败时先改参数重试一次；仍失败就说明原因。资料不够时不要编造。",
    ]
    if reason:
        lines.append(f"判定原因：{reason}")
    for step in rows:
        optional = "（可选）" if step.get("optional") else ""
        lines.append(
            f"{step.get('id')}. {step.get('action')}{optional}：{step.get('goal')}"
        )
    lines.append("查知识库用 rag_search，查旧对话用 session_search，查网上用 web_search。")
    return "\n".join(lines)
