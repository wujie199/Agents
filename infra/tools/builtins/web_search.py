"""公网检索：ddgs，默认 yandex → duckduckgo，失败快速降级。"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from typing import Any

_log = logging.getLogger(__name__)

# 勿用 auto（会轮询慢源）；勿用 bing（新版 ddgs 已移除）
_DEFAULT_BACKENDS: tuple[str, ...] = ("yandex", "duckduckgo")
_DEFAULT_TIMEOUT_SEC = float(os.environ.get("WEB_SEARCH_TIMEOUT_SEC", "8"))
_DEFAULT_BACKEND_TIMEOUT_SEC = float(
    os.environ.get("WEB_SEARCH_BACKEND_TIMEOUT_SEC", "5")
)
_BACKEND_COOLDOWN_SEC = float(os.environ.get("WEB_SEARCH_BACKEND_COOLDOWN_SEC", "45"))

_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="web_search")
_backend_fail_until: dict[str, float] = {}


def _resolve_backends() -> tuple[str, ...]:
    raw = (os.environ.get("WEB_SEARCH_BACKENDS") or "").strip()
    if not raw:
        return _DEFAULT_BACKENDS
    parts = [p.strip() for p in raw.split(",") if p.strip() and p.strip() != "auto"]
    return tuple(parts) if parts else _DEFAULT_BACKENDS


def _search_sync(query: str, max_results: int, backend: str) -> list[dict[str, str]]:
    try:
        from ddgs import DDGS
    except ImportError:
        try:
            from duckduckgo_search import DDGS  # type: ignore[no-redef]
        except ImportError as exc:
            raise ImportError(
                "web_search 需要安装 ddgs：pip install 'agents[web]' 或 pip install ddgs"
            ) from exc

    rows: list[dict[str, str]] = []
    with DDGS() as ddgs:
        items = ddgs.text(query, max_results=max_results, backend=backend) or []
    for item in items:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        href = str(item.get("href") or item.get("link") or "").strip()
        body = str(item.get("body") or item.get("snippet") or "").strip()
        if not (title or href or body):
            continue
        rows.append({"title": title, "url": href, "snippet": body})
    return rows


def _run_backend_with_timeout(
    query: str,
    max_results: int,
    backend: str,
    timeout: float,
) -> list[dict[str, str]]:
    """在线程池中跑搜索；超时抛 TimeoutError（线程可能仍在跑，但不阻塞调用方）。"""
    fut = _executor.submit(_search_sync, query, max_results, backend)
    try:
        return fut.result(timeout=timeout)
    except FuturesTimeout as exc:
        _log.warning(
            "web_search backend=%s hard-timeout after %.0fs (orphan thread may continue)",
            backend,
            timeout,
        )
        raise TimeoutError(
            f"backend={backend} timed out after {timeout:.0f}s"
        ) from exc


def _backend_available(backend: str) -> bool:
    until = _backend_fail_until.get(backend, 0.0)
    return time.monotonic() >= until


def _mark_backend_failure(backend: str) -> None:
    _backend_fail_until[backend] = time.monotonic() + max(1.0, _BACKEND_COOLDOWN_SEC)


def _mark_backend_success(backend: str) -> None:
    _backend_fail_until.pop(backend, None)


async def _search_with_backends(
    query: str,
    max_results: int,
    *,
    backends: tuple[str, ...],
    backend_timeout: float,
) -> list[dict[str, str]]:
    last_error: Exception | None = None
    attempted = 0
    for backend in backends:
        if not _backend_available(backend):
            _log.info("web_search skip backend=%s (cooldown)", backend)
            continue
        attempted += 1
        try:
            _log.info("web_search backend=%s query=%r", backend, query[:80])
            rows = await asyncio.to_thread(
                _run_backend_with_timeout,
                query,
                max_results,
                backend,
                backend_timeout,
            )
            if rows:
                _mark_backend_success(backend)
                _log.info(
                    "web_search ok backend=%s results=%d", backend, len(rows)
                )
                return rows
            _log.info("web_search empty backend=%s", backend)
        except TimeoutError as exc:
            last_error = exc
            _mark_backend_failure(backend)
            continue
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            _mark_backend_failure(backend)
            _log.warning("web_search backend=%s failed: %s", backend, exc)
            continue

    if attempted == 0:
        raise TimeoutError("web_search backends cooling down")
    if last_error is not None:
        raise last_error
    return []


async def web_search(
    query: str = "",
    max_results: int = 5,
    **kwargs: Any,
) -> dict:
    """默认 yandex 后回退 duckduckgo；硬超时并冷却失败源，避免 miss 路径长时间阻塞。"""
    q = (query or "").strip()
    if not q:
        return {"ok": False, "error": "query 不能为空", "results": []}

    limit = max(1, min(int(max_results or 5), 10))
    backends = _resolve_backends()
    total_timeout = float(
        kwargs.get("timeout_sec")
        or os.environ.get("WEB_SEARCH_TIMEOUT_SEC")
        or _DEFAULT_TIMEOUT_SEC
    )
    backend_timeout = min(
        float(
            kwargs.get("backend_timeout_sec")
            or os.environ.get("WEB_SEARCH_BACKEND_TIMEOUT_SEC")
            or _DEFAULT_BACKEND_TIMEOUT_SEC
        ),
        total_timeout,
    )

    try:
        import time as _time

        _t0 = _time.perf_counter()
        results = await asyncio.wait_for(
            _search_with_backends(
                q,
                limit,
                backends=backends,
                backend_timeout=backend_timeout,
            ),
            timeout=total_timeout,
        )
        # #region agent log
        try:
            from utils.debug_session_log import agent_dbg

            agent_dbg(
                "B",
                "infra/tools/builtins/web_search.py:web_search",
                "web_search_done",
                {
                    "elapsed_ms": round((_time.perf_counter() - _t0) * 1000, 1),
                    "n_results": len(results or []),
                    "query_chars": len(q),
                },
            )
        except Exception:
            pass
        # #endregion
    except asyncio.TimeoutError:
        _log.warning("web_search total timeout %.0fs query=%r", total_timeout, q[:80])
        # #region agent log
        try:
            from utils.debug_session_log import agent_dbg

            agent_dbg(
                "B",
                "infra/tools/builtins/web_search.py:web_search",
                "web_search_timeout",
                {"timeout_sec": total_timeout, "query_chars": len(q)},
            )
        except Exception:
            pass
        # #endregion
        return {
            "ok": False,
            "error": f"检索超时（{total_timeout:.0f}s）",
            "query": q,
            "results": [],
        }
    except ImportError as exc:
        return {"ok": False, "error": str(exc), "results": []}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"检索失败: {exc}", "query": q, "results": []}

    if not results:
        return {"ok": True, "query": q, "results": [], "message": "未找到相关结果"}
    return {"ok": True, "query": q, "results": results}


def format_web_search_for_llm(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)
