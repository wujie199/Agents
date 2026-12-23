#!/usr/bin/env python3
"""验证 Langfuse SDK 配置与 Generation 上报。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from infra.infrastructure.observability.langfuse_config import init_langfuse_from_files
from infra.infrastructure.observability.langfuse_trace import (
    begin_langfuse_turn,
    end_langfuse_turn,
    langfuse_span_begin,
    langfuse_span_end,
)
from infra.infrastructure.observability.langfuse_llm import langfuse_diagnostics


async def main() -> int:
    init_langfuse_from_files(str(REPO_ROOT))
    print(langfuse_diagnostics())

    begin_langfuse_turn(
        user_id="verify-user",
        session_id="verify-session",
        trace_id="web-verify",
        tenant_id="tenant1",
        user_input="Langfuse verify",
    )
    prep = langfuse_span_begin("graph.prepare", metadata={"verify": True})

    from infra.model.registry import ModelRegistry

    from infra.model.config_path import resolve_models_config

    reg = ModelRegistry(config_path=resolve_models_config(REPO_ROOT / "config"))
    llm = reg.get_model("main_llm")
    try:
        response = await llm.ainvoke(
            [{"role": "user", "content": "Langfuse verify"}]
        )
    except Exception as exc:
        end_langfuse_turn()
        print(f"FAIL: ModelWrapper 调用失败: {exc}")
        return 1

    text = ""
    if hasattr(response, "choices") and response.choices:
        text = str(getattr(response.choices[0].message, "content", None) or "")
    langfuse_span_end(prep, metadata={"duration_ms": 1.0, "verify_output_chars": len(text)})
    end_langfuse_turn(
        user_input="Langfuse verify",
        assistant_text=text or "(empty)",
        engine="verify",
    )
    print("OK: 已通过 ModelWrapper 向 Langfuse 发送测试 Generation")
    print("   全链路结构: chat.turn(根 span, begin→end I/O) → graph.* → main_llm:<profile>")
    print("   请在 Langfuse → Traces 查看（每轮 LLM 调用应仅 1 条 generation）")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
