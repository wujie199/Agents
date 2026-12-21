# -*- coding: utf-8 -*-
"""通过 HTTP 调用 Chat API，每条独立 session 产生 Langfuse trace。"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from tools.langfuse_synthetic.query_generator import SyntheticQuery


@dataclass
class TurnResult:
    index: int
    query_id: str
    session_id: str
    trace_id: str
    user_id: str
    query: str
    category: str
    ok: bool
    status_code: int = 0
    latency_ms: float = 0.0
    assistant_preview: str = ""
    evidence_count: int = 0
    rag_empty: bool = True
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RunSummary:
    total: int = 0
    success: int = 0
    failed: int = 0
    elapsed_s: float = 0.0
    results_path: str = ""


def _preview(text: str, limit: int = 120) -> str:
    t = (text or "").replace("\n", " ").strip()
    if len(t) <= limit:
        return t
    return t[: limit - 3] + "..."


class ChatHttpRunner:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None = None,
        tenant_id: str = "tenant1",
        user_id_prefix: str = "lf-synth",
        engine: str = "langgraph",
        enable_rag: bool | None = None,
        timeout_s: float = 180.0,
        end_session: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = (api_key or "").strip() or None
        self.tenant_id = tenant_id
        self.user_id_prefix = user_id_prefix
        self.engine = engine
        self.enable_rag = enable_rag
        self.timeout_s = timeout_s
        self.end_session = end_session

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _user_id(self, index: int) -> str:
        # 分散到多个 user，降低 per-user 限流命中
        bucket = index % 25
        return f"{self.user_id_prefix}-u{bucket:02d}"

    async def _request_json(
        self,
        client: Any,
        method: str,
        path: str,
        payload: dict[str, Any],
    ) -> tuple[int, dict[str, Any] | str]:
        url = f"{self.base_url}{path}"
        resp = await client.request(
            method,
            url,
            json=payload,
            headers=self._headers(),
        )
        try:
            body = resp.json()
        except Exception:
            body = resp.text
        return resp.status_code, body

    async def run_one(
        self,
        client: Any,
        *,
        index: int,
        item: SyntheticQuery,
        run_id: str,
    ) -> TurnResult:
        session_id = f"lf-{run_id}-{index:04d}-{uuid.uuid4().hex[:6]}"
        trace_id = f"lf-{run_id}-{index:04d}-{uuid.uuid4().hex[:8]}"
        user_id = self._user_id(index)
        payload: dict[str, Any] = {
            "tenant_id": self.tenant_id,
            "user_id": user_id,
            "session_id": session_id,
            "message": item.query,
            "engine": self.engine,
            "trace_id": trace_id,
        }
        if self.enable_rag is not None:
            payload["enable_rag"] = self.enable_rag

        t0 = time.perf_counter()
        try:
            status, body = await self._request_json(
                client, "POST", "/v1/chat/turn", payload
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if status == 200 and isinstance(body, dict):
                if self.end_session:
                    await self._request_json(
                        client,
                        "POST",
                        "/v1/chat/end",
                        {
                            "tenant_id": self.tenant_id,
                            "user_id": user_id,
                            "session_id": session_id,
                            "trace_id": trace_id,
                        },
                    )
                return TurnResult(
                    index=index,
                    query_id=item.id,
                    session_id=session_id,
                    trace_id=trace_id,
                    user_id=user_id,
                    query=item.query,
                    category=item.category,
                    ok=True,
                    status_code=status,
                    latency_ms=latency_ms,
                    assistant_preview=_preview(str(body.get("assistant_text") or "")),
                    evidence_count=int(body.get("evidence_count") or 0),
                    rag_empty=bool(body.get("rag_empty", True)),
                )
            err = body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)
            return TurnResult(
                index=index,
                query_id=item.id,
                session_id=session_id,
                trace_id=trace_id,
                user_id=user_id,
                query=item.query,
                category=item.category,
                ok=False,
                status_code=status,
                latency_ms=latency_ms,
                error=err[:500],
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return TurnResult(
                index=index,
                query_id=item.id,
                session_id=session_id,
                trace_id=trace_id,
                user_id=user_id,
                query=item.query,
                category=item.category,
                ok=False,
                latency_ms=latency_ms,
                error=str(exc)[:500],
            )

    async def run_batch(
        self,
        queries: list[SyntheticQuery],
        *,
        concurrency: int = 2,
        delay_ms: float = 1000.0,
        run_id: str | None = None,
        results_path: Path | None = None,
        resume_from: int = 0,
    ) -> RunSummary:
        try:
            import httpx
        except ImportError as exc:
            raise RuntimeError(
                "需要安装 httpx: pip install httpx"
            ) from exc

        run_id = run_id or uuid.uuid4().hex[:8]
        out_path = results_path or (
            Path("var/langfuse_synthetic") / f"results-{run_id}.jsonl"
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)

        total = len(queries)
        if resume_from > 0:
            queries = queries[resume_from:]
        pending = len(queries)

        sem = asyncio.Semaphore(max(1, concurrency))
        lock = asyncio.Lock()
        counters = {"done": 0, "ok": 0, "fail": 0}
        t0 = time.perf_counter()

        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            async def _worker(index: int, item: SyntheticQuery) -> TurnResult:
                async with sem:
                    if delay_ms > 0 and counters["done"] > 0:
                        await asyncio.sleep(delay_ms / 1000.0)
                    result = await self.run_one(
                        client, index=index, item=item, run_id=run_id
                    )
                    async with lock:
                        counters["done"] += 1
                        if result.ok:
                            counters["ok"] += 1
                        else:
                            counters["fail"] += 1
                        with out_path.open("a", encoding="utf-8") as f:
                            f.write(
                                json.dumps(result.to_dict(), ensure_ascii=False) + "\n"
                            )
                        print(
                            f"[{resume_from + counters['done']}/{total}] "
                            f"{'OK' if result.ok else 'FAIL'} "
                            f"#{index} {item.category} "
                            f"{result.latency_ms:.0f}ms "
                            f"trace={result.trace_id or '-'}"
                            + (f" err={result.error[:80]}" if result.error else ""),
                            flush=True,
                        )
                    return result

            tasks = [
                asyncio.create_task(_worker(resume_from + i, q))
                for i, q in enumerate(queries)
            ]
            await asyncio.gather(*tasks)

        elapsed = time.perf_counter() - t0
        return RunSummary(
            total=pending,
            success=counters["ok"],
            failed=counters["fail"],
            elapsed_s=elapsed,
            results_path=str(out_path),
        )
