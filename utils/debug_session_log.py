# -*- coding: utf-8 -*-
"""Debug-mode NDJSON logger (session 2ee355). Do not log secrets/PII."""

from __future__ import annotations

import json
import time
from typing import Any, Optional

_LOG_PATH = "/Users/wujie/python/Agents/.cursor/debug-2ee355.log"
_SESSION_ID = "2ee355"


def agent_dbg(
    hypothesis_id: str,
    location: str,
    message: str,
    data: Optional[dict[str, Any]] = None,
    *,
    run_id: str = "pre",
) -> None:
    # #region agent log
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
        with open(_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception:
        pass
    # #endregion
