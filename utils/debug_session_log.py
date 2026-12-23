# -*- coding: utf-8 -*-
"""Debug-mode NDJSON logger. 默认关闭，仅显式开启调试时写入。不记录密钥/PII。"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Optional

_DEFAULT_LOG_PATH = Path(
    os.environ.get("AGENT_SESSION_DEBUG_LOG")
    or (Path(__file__).resolve().parents[1] / "var" / "log" / "agent-session-debug.ndjson")
)
_SESSION_ID = os.environ.get("AGENT_DEBUG_SESSION", "agent")
_ENABLED_OVERRIDE: Optional[bool] = None

_TRUTHY = ("1", "true", "yes", "on")


def set_agent_dbg_enabled(enabled: Optional[bool]) -> None:
    """显式覆盖调试日志开关；None 表示恢复按环境变量判断。"""
    global _ENABLED_OVERRIDE
    _ENABLED_OVERRIDE = enabled


def agent_dbg_enabled() -> bool:
    if _ENABLED_OVERRIDE is not None:
        return _ENABLED_OVERRIDE
    for key in (
        "AGENT_DEBUG",
        "MEMORY_RUNTIME_DEBUG",
        "AGENT_PIPELINE_DEBUG",
        "AGENT_SESSION_DEBUG",
    ):
        if os.environ.get(key, "").lower() in _TRUTHY:
            return True
    return False


def debug_session_log_path() -> Path:
    raw = os.environ.get("AGENT_SESSION_DEBUG_LOG")
    if raw:
        return Path(raw)
    return _DEFAULT_LOG_PATH


def agent_dbg(
    hypothesis_id: str,
    location: str,
    message: str,
    data: Optional[dict[str, Any]] = None,
    *,
    run_id: str = "pre",
) -> None:
    if not agent_dbg_enabled():
        return
    try:
        payload = {
            "sessionId": _SESSION_ID,
            "runId": run_id,
            "hypothesisId": hypothesis_id,
            "location": location,
            "message": message,
            "data": data or {},
            "timestamp": int(time.time() * 1000),
        }
        log_path = debug_session_log_path()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception:
        pass
