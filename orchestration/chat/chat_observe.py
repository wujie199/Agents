# -*- coding: utf-8 -*-
"""从本轮图状态和 RunContext 提取工具、产物与外搜观测字段。"""

from __future__ import annotations

import json
from typing import Any

from contracts.composition.run_context import RunContext


def observe_chat_turn(
    ctx: RunContext,
    final: dict[str, Any] | None = None,
    messages: list[Any] | None = None,
) -> dict[str, Any]:
    extra = ctx.extra if isinstance(getattr(ctx, "extra", None), dict) else {}
    source_messages = messages
    if source_messages is None and isinstance(final, dict):
        source_messages = list(final.get("messages") or [])

    tools_used: list[str] = []
    artifact_kinds: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    drawing = False
    pending_calls: list[dict[str, Any]] = []
    for message in source_messages or []:
        for call in _message_tool_call_details(message):
            pending_calls.append(call)
            name = str(call.get("name") or "")
            if name and name not in tools_used:
                tools_used.append(name)
        if _message_is_tool(message):
            name = _message_name(message)
            result_text = _preview_text(_message_content(message))
            error = _tool_result_error(_message_content(message))
            matched = None
            for call in pending_calls:
                if call.get("name") == name and "result" not in call:
                    matched = call
                    break
            if matched is None:
                matched = {"name": name, "args": {}}
                pending_calls.append(matched)
            matched["result"] = result_text
            matched["error"] = error
            if name and name not in tools_used:
                tools_used.append(name)
            if name == "draw_road" and _has_svg(_message_content(message)):
                drawing = True
                if "svg" not in artifact_kinds:
                    artifact_kinds.append("svg")
    tool_calls.extend(pending_calls)

    if not tool_calls:
        for call in extra.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            tool_calls.append(dict(call))
            name = str(call.get("name") or "").strip()
            if name and name not in tools_used:
                tools_used.append(name)
    for name in extra.get("tools_used") or []:
        text = str(name or "").strip()
        if text and text not in tools_used:
            tools_used.append(text)
    if extra.get("drawing"):
        drawing = True
        if "svg" not in artifact_kinds:
            artifact_kinds.append("svg")
    for kind in extra.get("artifact_kinds") or []:
        text = str(kind or "").strip()
        if text and text not in artifact_kinds:
            artifact_kinds.append(text)

    web_search_hit = bool(extra.get("web_search_hit"))
    web_search_prefetch = bool(extra.get("web_search_prefetch"))
    if (web_search_hit or web_search_prefetch) and "web_search" not in tools_used:
        tools_used.append("web_search")
        tool_calls.append(
            {
                "name": "web_search",
                "args": {"prefetch": True},
                "result": "hit" if web_search_hit else "miss",
                "error": False,
            }
        )

    memory_summary = {}
    if isinstance(final, dict) and isinstance(final.get("memory_summary"), dict):
        memory_summary = final.get("memory_summary") or {}
    if memory_summary.get("web_hit"):
        web_search_hit = True
    if memory_summary.get("web_prefetch"):
        web_search_prefetch = True
    if (web_search_hit or web_search_prefetch) and "web_search" not in tools_used:
        tools_used.append("web_search")
        tool_calls.append(
            {
                "name": "web_search",
                "args": {"prefetch": True},
                "result": "hit" if web_search_hit else "miss",
                "error": False,
            }
        )

    events = [item for item in (extra.get("agent_events") or []) if isinstance(item, dict)]
    llm_steps = sum(1 for item in events if item.get("type") == "llm")
    tool_steps = sum(1 for item in events if item.get("type") == "tool")
    step_count = llm_steps + tool_steps
    if step_count <= 0:
        step_count = 1 + len([item for item in tool_calls if item.get("name") != "web_search" or not (item.get("args") or {}).get("prefetch")])
    prompt_tokens = _as_int(extra.get("_last_llm_prompt_tokens") or extra.get("prompt_tokens"))
    completion_tokens = _as_int(extra.get("completion_tokens"))
    if completion_tokens <= 0:
        assistant_text = ""
        if isinstance(final, dict):
            assistant_text = str(final.get("assistant_text") or "")
        if not assistant_text and source_messages:
            assistant_text = _preview_text(_message_content(source_messages[-1]), limit=4000)
        completion_tokens = _estimate_tokens(assistant_text)

    return {
        "tools_used": tools_used,
        "artifact_kinds": artifact_kinds,
        "drawing": drawing,
        "web_search_hit": web_search_hit,
        "web_search_prefetch": web_search_prefetch,
        "tool_calls": tool_calls,
        "step_count": step_count,
        "llm_steps": llm_steps,
        "tool_steps": tool_steps if tool_steps else len(tool_calls),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "model_role": str(extra.get("model_role") or ""),
        "agent_events": events[-20:],
    }


def apply_turn_observation(result: Any, observation: dict[str, Any]) -> Any:
    result.tools_used = list(observation.get("tools_used") or [])
    result.artifact_kinds = list(observation.get("artifact_kinds") or [])
    result.drawing = bool(observation.get("drawing"))
    result.web_search_hit = bool(observation.get("web_search_hit"))
    result.web_search_prefetch = bool(observation.get("web_search_prefetch"))
    result.tool_calls = list(observation.get("tool_calls") or [])
    result.step_count = int(observation.get("step_count") or 0)
    result.llm_steps = int(observation.get("llm_steps") or 0)
    result.tool_steps = int(observation.get("tool_steps") or 0)
    result.prompt_tokens = int(observation.get("prompt_tokens") or 0)
    result.completion_tokens = int(observation.get("completion_tokens") or 0)
    result.model_role = str(observation.get("model_role") or "")
    result.agent_events = list(observation.get("agent_events") or [])
    return result


def _message_name(message: Any) -> str:
    if isinstance(message, dict):
        return str(message.get("name") or "")
    return str(getattr(message, "name", "") or "")


def _message_type(message: Any) -> str:
    if isinstance(message, dict):
        return str(message.get("type") or message.get("role") or "")
    return str(getattr(message, "type", "") or "")


def _message_content(message: Any) -> Any:
    if isinstance(message, dict):
        return message.get("content")
    return getattr(message, "content", None)


def _message_is_tool(message: Any) -> bool:
    return _message_type(message) in {"tool", "ToolMessage"}


def _message_tool_names(message: Any) -> list[str]:
    return [str(item.get("name") or "") for item in _message_tool_call_details(message) if item.get("name")]


def _message_tool_call_details(message: Any) -> list[dict[str, Any]]:
    details: list[dict[str, Any]] = []
    raw_calls = None
    if isinstance(message, dict):
        raw_calls = message.get("tool_calls")
    else:
        raw_calls = getattr(message, "tool_calls", None)
    for call in raw_calls or []:
        if isinstance(call, dict):
            function = call.get("function") if isinstance(call.get("function"), dict) else {}
            name = str(call.get("name") or function.get("name") or "")
            args = call.get("args") or call.get("arguments") or function.get("arguments") or {}
        else:
            name = str(getattr(call, "name", "") or "")
            args = getattr(call, "args", None) or getattr(call, "arguments", None) or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"raw": args}
        if name:
            details.append({"name": name, "args": args if isinstance(args, dict) else {"value": args}})
    return details


def _preview_text(payload: Any, limit: int = 500) -> str:
    current = payload
    if hasattr(payload, "content"):
        current = getattr(payload, "content")
    if isinstance(current, (dict, list)):
        text = json.dumps(current, ensure_ascii=False)
    else:
        text = str(current or "")
    text = text.replace("\n", " ").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _tool_result_error(payload: Any) -> bool:
    text = _preview_text(payload, limit=200).lower()
    return text.startswith("error") or '"ok": false' in text or "'ok': false" in text


def _as_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _estimate_tokens(text: str) -> int:
    compact = (text or "").strip()
    if not compact:
        return 0
    return max(1, (len(compact) + 1) // 2)


def _has_svg(payload: Any) -> bool:
    current = payload
    if hasattr(payload, "content"):
        current = getattr(payload, "content")
    if isinstance(current, (list, tuple)) and current:
        first = current[0]
        if isinstance(first, dict) and "text" in first:
            current = first.get("text")
        else:
            current = first
    if isinstance(current, str):
        text = current.strip()
        if "<svg" in text.lower():
            return True
        if text.startswith("{"):
            try:
                current = json.loads(text)
            except json.JSONDecodeError:
                return False
        else:
            return False
    if isinstance(current, dict):
        svg = current.get("svg")
        return isinstance(svg, str) and "<svg" in svg.lower()
    return False
