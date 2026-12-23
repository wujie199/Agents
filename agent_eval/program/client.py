"""通过现有 Chat API 启动完整 Agent。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class TurnResponse:
    ok: bool
    status_code: int
    assistant_text: str
    evidence_count: int
    rag_empty: bool
    history_turns: int
    session_id: str
    latency_ms: float
    error: str = ""
    raw: dict[str, Any] | None = None


class ChatApiClient:
    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout_sec: float = 90.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = (api_key or "").strip() or None
        self.timeout_sec = timeout_sec

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def health(self) -> dict[str, Any]:
        with httpx.Client(timeout=min(10.0, self.timeout_sec)) as client:
            response = client.get(f"{self.base_url}/health", headers=self._headers())
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise RuntimeError("health 返回不是 JSON 对象")
            return payload

    def chat_turn(
        self,
        *,
        tenant_id: str,
        user_id: str,
        session_id: str,
        message: str,
        engine: str,
        trace_id: str,
        enable_rag: bool | None = None,
        timeout_sec: float | None = None,
    ) -> TurnResponse:
        payload: dict[str, Any] = {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "session_id": session_id,
            "message": message,
            "engine": engine,
            "trace_id": trace_id,
        }
        if enable_rag is not None:
            payload["enable_rag"] = enable_rag
        return self._post_turn("/v1/chat/turn", payload, timeout_sec=timeout_sec)

    def end_session(
        self,
        *,
        tenant_id: str,
        user_id: str,
        session_id: str,
        trace_id: str,
    ) -> None:
        payload = {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "session_id": session_id,
            "trace_id": trace_id,
        }
        try:
            with httpx.Client(timeout=min(15.0, self.timeout_sec)) as client:
                client.post(
                    f"{self.base_url}/v1/chat/end",
                    json=payload,
                    headers=self._headers(),
                )
        except Exception:
            return

    def _post_turn(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        timeout_sec: float | None,
    ) -> TurnResponse:
        import time

        timeout = timeout_sec if timeout_sec is not None else self.timeout_sec
        started = time.perf_counter()
        try:
            with httpx.Client(timeout=timeout) as client:
                response = client.post(
                    f"{self.base_url}{path}",
                    json=payload,
                    headers=self._headers(),
                )
            latency_ms = (time.perf_counter() - started) * 1000.0
        except Exception as exc:
            latency_ms = (time.perf_counter() - started) * 1000.0
            return TurnResponse(
                ok=False,
                status_code=0,
                assistant_text="",
                evidence_count=0,
                rag_empty=True,
                history_turns=0,
                session_id=str(payload.get("session_id") or ""),
                latency_ms=latency_ms,
                error=str(exc)[:500],
            )

        body: Any
        try:
            body = response.json()
        except Exception:
            body = {"detail": response.text}

        if response.status_code == 200 and isinstance(body, dict):
            return TurnResponse(
                ok=True,
                status_code=response.status_code,
                assistant_text=str(body.get("assistant_text") or ""),
                evidence_count=int(body.get("evidence_count") or 0),
                rag_empty=bool(body.get("rag_empty", True)),
                history_turns=int(body.get("history_turns") or 0),
                session_id=str(body.get("session_id") or payload.get("session_id") or ""),
                latency_ms=latency_ms,
                raw=body,
            )

        error = body if isinstance(body, str) else str(body)
        return TurnResponse(
            ok=False,
            status_code=response.status_code,
            assistant_text="",
            evidence_count=0,
            rag_empty=True,
            history_turns=0,
            session_id=str(payload.get("session_id") or ""),
            latency_ms=latency_ms,
            error=error[:500],
            raw=body if isinstance(body, dict) else None,
        )
