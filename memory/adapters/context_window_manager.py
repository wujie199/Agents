# -*- coding: utf-8 -*-
"""L0 上下文窗口分区：Zone 1 静态 system、Zone 2 冻结 L1、Zone 3 可压缩历史、
Zone 4 尾部原文、Zone 5 临时 scratch。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Sequence, Tuple

_SUMMARY_MARKERS = ("[CONTEXT COMPACTION", "[Context Summary")
_ZONE5_MARKERS = ("[MEMORY NUDGE", "【记忆回顾】", "[Zone 5")


def is_summary_content(content: str) -> bool:
    text = content or ""
    return any(marker in text for marker in _SUMMARY_MARKERS)


def is_zone5_content(content: str) -> bool:
    text = content or ""
    return any(marker in text for marker in _ZONE5_MARKERS)


def _message_tokens(msg: dict, estimate_fn) -> int:
    content = msg.get("content", "") or ""
    tokens = estimate_fn(str(content))
    tool_calls = msg.get("tool_calls") or []
    for tc in tool_calls:
        fn = tc.get("function") or {}
        tokens += estimate_fn(str(fn.get("name", "")))
        tokens += estimate_fn(str(fn.get("arguments", "")))
    return tokens


@dataclass(frozen=True)
class ContextZones:
    """消息列表的五段分区。protected_head / middle / tail 保持旧字段兼容。"""

    protected_head: List[dict]  # Zone 1+2 + protect_first_n
    middle: List[dict]          # Zone 3 可压缩段
    tail: List[dict]            # Zone 4 尾部保留
    zone1: List[dict] = field(default_factory=list)
    zone2: List[dict] = field(default_factory=list)
    zone5: List[dict] = field(default_factory=list)


class ContextWindowManager:
    """按 Hermes 规则划分上下文窗口，压缩时保护前缀、尾部和 Zone 5。"""

    def __init__(self, estimate_tokens):
        self._estimate = estimate_tokens

    def split_zones(
        self,
        messages: Sequence[dict],
        *,
        tail_token_budget: int,
        protect_first_n: int = 3,
        protect_last_n: int = 20,
    ) -> ContextZones:
        if not messages:
            return ContextZones([], [], [])

        zone5, body = self._split_zone5(messages)
        protected_end = self._protected_head_end(body, protect_first_n=protect_first_n)
        protected_end = self._align_forward_tool_group(body, protected_end)
        protected = list(body[:protected_end])
        rest = list(body[protected_end:])
        zone1, zone2 = self._split_zone1_zone2(protected)

        if not rest:
            return ContextZones(protected, [], [], zone1, zone2, zone5)

        tail_count = self._tail_count(
            rest,
            tail_token_budget=tail_token_budget,
            protect_last_n=protect_last_n,
        )
        tail_start = max(0, len(rest) - tail_count)
        tail_start = self._align_backward_tool_group(rest, tail_start)
        tail = rest[tail_start:]
        middle = rest[:tail_start]
        return ContextZones(protected, middle, tail, zone1, zone2, zone5)

    def _tail_count(
        self,
        rest: Sequence[dict],
        *,
        tail_token_budget: int,
        protect_last_n: int,
    ) -> int:
        budget_count = 0
        used = 0
        if tail_token_budget > 0:
            for msg in reversed(rest):
                msg_tokens = _message_tokens(msg, self._estimate)
                if budget_count and used + msg_tokens > tail_token_budget:
                    break
                budget_count += 1
                used += msg_tokens
        min_count = max(0, int(protect_last_n or 0))
        # 更稳妥：token 预算与最少条数取保护更多的一侧
        return min(len(rest), max(budget_count, min_count, 1 if rest else 0))

    @staticmethod
    def _split_zone5(messages: Sequence[dict]) -> Tuple[List[dict], List[dict]]:
        body = list(messages)
        zone5: List[dict] = []
        while body and body[-1].get("role") == "system" and is_zone5_content(
            str(body[-1].get("content") or "")
        ):
            zone5.insert(0, body.pop())
        return zone5, body

    @staticmethod
    def _protected_head_end(messages: Sequence[dict], *, protect_first_n: int) -> int:
        """锚定保护：leading system（含冻结 L1 / 旧摘要）+ protect_first_n。"""
        idx = 0
        while idx < len(messages) and messages[idx].get("role") == "system":
            idx += 1
        first_n = max(int(protect_first_n or 0), idx)
        if idx < len(messages) and messages[idx].get("role") == "user":
            idx += 1
        return min(len(messages), max(idx, first_n))

    @staticmethod
    def _split_zone1_zone2(protected: Sequence[dict]) -> Tuple[List[dict], List[dict]]:
        systems = [m for m in protected if m.get("role") == "system"]
        if len(systems) >= 2:
            return [systems[0]], systems[1:]
        return list(systems), []

    @staticmethod
    def _align_forward_tool_group(messages: Sequence[dict], end: int) -> int:
        """头部若停在 assistant.tool_calls，把紧随的 tool 结果一并纳入保护区。"""
        if end <= 0 or end > len(messages):
            return end
        prev = messages[end - 1]
        if prev.get("role") == "assistant" and prev.get("tool_calls"):
            while end < len(messages) and messages[end].get("role") == "tool":
                end += 1
        return end

    @staticmethod
    def _align_backward_tool_group(messages: Sequence[dict], start: int) -> int:
        """尾部不得从 tool 组中间切开：起点若落在 tool 结果上，回退到对应 assistant。"""
        if start <= 0 or start >= len(messages):
            return start
        while start > 0 and messages[start].get("role") == "tool":
            start -= 1
        if (
            start > 0
            and messages[start].get("role") == "assistant"
            and messages[start].get("tool_calls")
            and start + 1 < len(messages)
            and messages[start + 1].get("role") == "tool"
        ):
            # 已对齐到 tool 组起点
            return start
        if (
            start < len(messages)
            and messages[start].get("role") == "tool"
            and messages[start - 1].get("role") == "assistant"
            and messages[start - 1].get("tool_calls")
        ):
            return start - 1
        return start

    def reassemble(
        self,
        protected: Sequence[dict],
        summary_message: dict | None,
        tail: Sequence[dict],
        zone5: Sequence[dict] | None = None,
    ) -> List[dict]:
        out: List[dict] = list(protected)
        if summary_message and (summary_message.get("content") or "").strip():
            out.append(summary_message)
        out.extend(tail)
        if zone5:
            out.extend(zone5)
        return out

    def tail_start_index(self, messages: Sequence[dict], zones: ContextZones) -> int:
        return len(zones.protected_head) + len(zones.middle)

    def should_compress(
        self,
        prompt_tokens: int,
        model_window: int,
        *,
        trigger_pct: float = 0.50,
    ) -> bool:
        if model_window <= 0 or prompt_tokens <= 0:
            return False
        return prompt_tokens >= int(model_window * trigger_pct)

    def update_from_response(
        self,
        messages: List[dict],
        usage: dict[str, Any] | None,
        *,
        model_window: int,
        trigger_pct: float = 0.50,
    ) -> tuple[List[dict], bool]:
        prompt_tokens = int((usage or {}).get("prompt_tokens") or 0)
        return messages, self.should_compress(
            prompt_tokens, model_window, trigger_pct=trigger_pct
        )


def prune_old_tool_results(
    messages: List[dict],
    *,
    tail_start: int,
    min_chars: int = 200,
    placeholder: str = "[tool result truncated]",
    head_end: int = 0,
) -> Tuple[List[dict], int]:
    """Phase 1 prune：仅 Zone 3 的超长 tool 结果替换为占位符。"""
    pruned = 0
    out: List[dict] = []
    for i, msg in enumerate(messages):
        if i < head_end or i >= tail_start or msg.get("role") != "tool":
            out.append(dict(msg))
            continue
        content = str(msg.get("content") or "")
        if len(content) > min_chars:
            copy = dict(msg)
            copy["content"] = placeholder
            out.append(copy)
            pruned += 1
        else:
            out.append(dict(msg))
    return out, pruned


def dedupe_tool_results(
    messages: List[dict],
    *,
    tail_start: int,
    placeholder: str = "[tool result truncated]",
    head_end: int = 0,
) -> Tuple[List[dict], int]:
    """Zone 3 内完全相同的 tool 结果只保留最后一份，更早副本改占位符。"""
    last_index: dict[str, int] = {}
    for i, msg in enumerate(messages):
        if i < head_end or i >= tail_start or msg.get("role") != "tool":
            continue
        key = str(msg.get("content") or "")
        if not key or key == placeholder:
            continue
        last_index[key] = i

    dropped = 0
    out: List[dict] = []
    for i, msg in enumerate(messages):
        if i < head_end or i >= tail_start or msg.get("role") != "tool":
            out.append(dict(msg))
            continue
        key = str(msg.get("content") or "")
        if key and key != placeholder and last_index.get(key) != i:
            copy = dict(msg)
            copy["content"] = placeholder
            out.append(copy)
            dropped += 1
        else:
            out.append(dict(msg))
    return out, dropped


def truncate_tool_call_arguments(
    messages: List[dict],
    *,
    tail_start: int,
    max_chars: int = 500,
    head_end: int = 0,
) -> Tuple[List[dict], int]:
    """截断 Zone 3 中过长的 tool_calls 参数，避免摘要阶段再次膨胀。"""
    truncated = 0
    out: List[dict] = []
    for i, msg in enumerate(messages):
        copy = dict(msg)
        if (
            i < head_end
            or i >= tail_start
            or copy.get("role") != "assistant"
            or not copy.get("tool_calls")
            or max_chars <= 0
        ):
            out.append(copy)
            continue
        new_calls = []
        changed = False
        for tc in copy.get("tool_calls") or []:
            if not isinstance(tc, dict):
                new_calls.append(tc)
                continue
            call = dict(tc)
            fn = dict(call.get("function") or {})
            args = str(fn.get("arguments") or "")
            if len(args) > max_chars:
                fn["arguments"] = args[:max_chars] + "...[truncated]"
                call["function"] = fn
                changed = True
            new_calls.append(call)
        if changed:
            copy["tool_calls"] = new_calls
            truncated += 1
        out.append(copy)
    return out, truncated


def repair_tool_message_pairs(messages: List[dict]) -> List[dict]:
    """修复压缩后孤立的 tool_call / tool_result 对。"""
    if not messages:
        return []

    repaired: List[dict] = []
    i = 0
    while i < len(messages):
        msg = dict(messages[i])
        role = msg.get("role")

        if role == "assistant" and msg.get("tool_calls"):
            tool_calls = msg.get("tool_calls") or []
            call_ids = [
                str(tc.get("id") or "")
                for tc in tool_calls
                if isinstance(tc, dict) and tc.get("id")
            ]
            repaired.append(msg)
            i += 1
            if not call_ids:
                continue

            seen: set[str] = set()
            while i < len(messages) and messages[i].get("role") == "tool":
                tool_msg = dict(messages[i])
                tcid = str(tool_msg.get("tool_call_id") or "")
                if tcid in call_ids:
                    repaired.append(tool_msg)
                    seen.add(tcid)
                i += 1

            for missing in set(call_ids) - seen:
                repaired.append(
                    {
                        "role": "tool",
                        "tool_call_id": missing,
                        "content": "[tool result missing after compression]",
                    }
                )
            continue

        if role == "tool":
            i += 1
            continue

        repaired.append(msg)
        i += 1

    return repaired


def keep_last_n_turns(messages: Sequence[dict], *, turns: int = 3) -> List[dict]:
    """超窗降级：保留 leading system + 最近 n 轮 user 对话。"""
    if not messages or turns <= 0:
        return list(messages)
    head_end = 0
    while head_end < len(messages) and messages[head_end].get("role") == "system":
        if is_summary_content(str(messages[head_end].get("content") or "")):
            break
        head_end += 1
    head = list(messages[:head_end])
    rest = list(messages[head_end:])
    user_seen = 0
    cut = 0
    for i in range(len(rest) - 1, -1, -1):
        if rest[i].get("role") == "user":
            user_seen += 1
            if user_seen >= turns:
                cut = i
                break
    return head + rest[cut:]
