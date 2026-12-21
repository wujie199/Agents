# -*- coding: utf-8 -*-
"""拉取 Langfuse trace、observations、scores。"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

from langfuse import Langfuse

from tools.langfuse_inspect.serde import observation_summary, score_summary, to_jsonable


def iter_trace_ids_from_results(path: str | Path) -> Iterator[str]:
    """从 langfuse_synthetic 的 results-*.jsonl 读取 trace_id。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    seen: set[str] = set()
    for line in p.read_text(encoding="utf-8").splitlines():
        piece = line.strip()
        if not piece:
            continue
        row = json.loads(piece)
        tid = str(row.get("trace_id") or "").strip()
        if tid and tid not in seen:
            seen.add(tid)
            yield tid


def _fetch_observations_v2(
    client: Langfuse,
    trace_id: str,
    *,
    fields: str = "core,basic,io,metadata,metrics",
    limit: int = 100,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    cursor: Optional[str] = None
    while True:
        resp = client.api.observations.get_many(
            trace_id=trace_id,
            fields=fields,
            limit=limit,
            cursor=cursor,
        )
        batch = list(resp.data or [])
        for obs in batch:
            out.append(observation_summary(obs))
        meta = getattr(resp, "meta", None)
        cursor = getattr(meta, "cursor", None) if meta else None
        if not cursor or not batch:
            break
    out.sort(key=lambda x: str(x.get("startTime") or x.get("start_time") or ""))
    return out


def _fetch_scores_for_trace(client: Langfuse, trace_id: str) -> list[dict[str, Any]]:
    scores: dict[str, dict[str, Any]] = {}

    try:
        resp = client.api.scores_v3.get_many_v3(
            trace_id=trace_id,
            limit=100,
            fields="core,details",
        )
        for item in resp.data or []:
            row = score_summary(item)
            scores[str(row.get("id") or row.get("name"))] = row
    except Exception:
        pass

    try:
        trace = client.api.trace.get(trace_id, fields="core,scores")
        for item in getattr(trace, "scores", None) or []:
            row = score_summary(item)
            scores[str(row.get("id") or row.get("name"))] = row
    except Exception:
        pass

    return sorted(scores.values(), key=lambda x: str(x.get("name") or ""))


def fetch_trace_bundle(
    client: Langfuse,
    trace_id: str,
    *,
    include_observations: bool = True,
    sleep_s: float = 0.0,
) -> dict[str, Any]:
    """拉取单条 trace 的完整分析包。"""
    if sleep_s > 0:
        time.sleep(sleep_s)

    trace = client.api.trace.get(trace_id)
    core = to_jsonable(trace)
    if not isinstance(core, dict):
        core = {"id": trace_id, "raw": core}

    bundle: dict[str, Any] = {
        "trace_id": trace_id,
        "html_path": core.get("htmlPath") or core.get("html_path"),
        "name": core.get("name"),
        "timestamp": core.get("timestamp"),
        "session_id": core.get("sessionId") or core.get("session_id"),
        "user_id": core.get("userId") or core.get("user_id"),
        "tags": core.get("tags") or [],
        "metadata": core.get("metadata") or {},
        "input": core.get("input"),
        "output": core.get("output"),
        "latency": core.get("latency"),
        "total_cost": core.get("totalCost") or core.get("total_cost"),
        "scores": _fetch_scores_for_trace(client, trace_id),
    }

    if include_observations:
        bundle["observations"] = _fetch_observations_v2(client, trace_id)
        # trace.get 有时只返回根 observation，合并去重
        embedded = core.get("observations") or []
        if embedded:
            seen = {o.get("id") for o in bundle["observations"] if o.get("id")}
            for obs in embedded:
                row = observation_summary(obs)
                oid = row.get("id")
                if oid and oid not in seen:
                    bundle["observations"].append(row)
                    seen.add(oid)
            bundle["observations"].sort(
                key=lambda x: str(x.get("startTime") or x.get("start_time") or "")
            )

    return bundle


def fetch_batch(
    client: Langfuse,
    trace_ids: Iterable[str],
    *,
    delay_ms: int = 200,
    include_observations: bool = True,
) -> list[dict[str, Any]]:
    delay_s = max(0, delay_ms) / 1000.0
    out: list[dict[str, Any]] = []
    ids = list(trace_ids)
    for i, tid in enumerate(ids):
        try:
            out.append(
                fetch_trace_bundle(
                    client,
                    tid,
                    include_observations=include_observations,
                    sleep_s=delay_s if i else 0.0,
                )
            )
        except Exception as exc:
            out.append({"trace_id": tid, "error": str(exc)})
    return out


def list_traces(
    client: Langfuse,
    *,
    name: Optional[str] = None,
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
    limit: int = 20,
    order_by: str = "timestamp.desc",
    enrich_scores: bool = True,
) -> list[dict[str, Any]]:
    """列出最近 trace（轻量 core + scores）。"""
    filt_parts: list[dict[str, Any]] = []
    if name:
        filt_parts.append(
            {"type": "string", "column": "name", "operator": "=", "value": name}
        )
    if session_id:
        filt_parts.append(
            {
                "type": "string",
                "column": "sessionId",
                "operator": "=",
                "value": session_id,
            }
        )
    if user_id:
        filt_parts.append(
            {"type": "string", "column": "userId", "operator": "=", "value": user_id}
        )

    kwargs: dict[str, Any] = {
        "limit": limit,
        "order_by": order_by,
        "fields": "core,scores,metrics",
    }
    if filt_parts:
        kwargs["filter"] = json.dumps(filt_parts)

    resp = client.api.trace.list(**kwargs)
    rows: list[dict[str, Any]] = []
    for item in resp.data or []:
        row = to_jsonable(item)
        if not isinstance(row, dict):
            continue
        trace_id = row.get("id")
        scores_raw = row.get("scores") or []
        scores: list[dict[str, Any]] = []
        needs_enrich = enrich_scores and (
            not scores_raw or all(isinstance(s, str) for s in scores_raw)
        )
        if needs_enrich and trace_id:
            scores = _fetch_scores_for_trace(client, str(trace_id))
        else:
            for s in scores_raw:
                if isinstance(s, dict):
                    scores.append(s)
                elif isinstance(s, str):
                    scores.append({"id": s})
                else:
                    scores.append(score_summary(s))
        rows.append(
            {
                "trace_id": trace_id,
                "name": row.get("name"),
                "timestamp": row.get("timestamp"),
                "session_id": row.get("sessionId") or row.get("session_id"),
                "user_id": row.get("userId") or row.get("user_id"),
                "latency": row.get("latency"),
                "scores": scores,
            }
        )
    return rows
