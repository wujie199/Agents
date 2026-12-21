"""L6 Agent 模块。

注意：勿在此急切导入 orchestration/chat，否则会与
``orchestration → agents.prompts → agents`` 形成循环依赖。
对外有符号通过 ``__getattr__`` 懒加载。
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "ChatTurnResult",
    "ChatLangGraphSession",
    "run_chat_turn",
    "create_chat_langgraph_session",
    "run_chat_turn_langgraph",
    "run_agent_turn",
    "execute_tool_calls",
    "end_agent_session",
    "DeepAgentAdapter",
    "should_use_deep_agent",
    "should_use_deep_agent_async",
    "is_deep_agents_available",
]

_LAZY_ORCHESTRATION = {
    "ChatTurnResult": ("orchestration.chat.chat_turn", "ChatTurnResult"),
    "run_chat_turn": ("orchestration.chat.chat_turn", "run_chat_turn"),
    "ChatLangGraphSession": (
        "orchestration.chat.chat_langgraph",
        "ChatLangGraphSession",
    ),
    "create_chat_langgraph_session": (
        "orchestration.chat.chat_langgraph",
        "create_chat_langgraph_session",
    ),
    "run_chat_turn_langgraph": (
        "orchestration.chat.chat_langgraph",
        "run_chat_turn_langgraph",
    ),
}

_LAZY_REACT = {
    "run_agent_turn": ("agents.roles.react_loop", "run_agent_turn"),
    "execute_tool_calls": ("agents.roles.react_loop", "execute_tool_calls"),
    "end_agent_session": ("agents.roles.react_loop", "end_agent_session"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_ORCHESTRATION:
        mod_name, attr = _LAZY_ORCHESTRATION[name]
        import importlib

        mod = importlib.import_module(mod_name)
        value = getattr(mod, attr)
        globals()[name] = value
        return value

    if name in _LAZY_REACT:
        mod_name, attr = _LAZY_REACT[name]
        import importlib

        mod = importlib.import_module(mod_name)
        value = getattr(mod, attr)
        globals()[name] = value
        return value

    if name in (
        "DeepAgentAdapter",
        "should_use_deep_agent",
        "should_use_deep_agent_async",
        "is_deep_agents_available",
    ):
        try:
            from orchestration.runtime.adapters.deepagents import (
                is_deep_agents_available,
            )

            if name == "is_deep_agents_available":
                globals()[name] = is_deep_agents_available
                return is_deep_agents_available
            if not is_deep_agents_available():
                raise AttributeError(
                    f"module 'agents' has no attribute {name!r} "
                    "(deepagents 未安装)"
                )
            if name == "DeepAgentAdapter":
                from orchestration.runtime.adapters.deepagents.adapter import (
                    DeepAgentAdapter,
                )

                globals()[name] = DeepAgentAdapter
                return DeepAgentAdapter
            from orchestration.runtime.adapters.deepagents.routing_gate import (
                should_use_deep_agent,
                should_use_deep_agent_async,
            )

            mapping = {
                "should_use_deep_agent": should_use_deep_agent,
                "should_use_deep_agent_async": should_use_deep_agent_async,
            }
            value = mapping[name]
            globals()[name] = value
            return value
        except ImportError as exc:
            raise AttributeError(
                f"module 'agents' has no attribute {name!r}"
            ) from exc

    raise AttributeError(f"module 'agents' has no attribute {name!r}")
