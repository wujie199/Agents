"""从审计 jsonl 和 Langfuse 拉取最近 N 天对话，生成待标注候选集。"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from agent_eval.program.paths import CANDIDATES_DIR, DEFAULT_AUDIT_DIR, REPO_ROOT

LangfuseFetcher = Callable[..., list[dict[str, Any]]]

_AUDIT_FILE_RE = re.compile(r"^conversation_turn_(\d{4}-\d{2}-\d{2})\.jsonl$")
_PHONE_RE = re.compile(r"(1[3-9]\d{9})|(\+\d{1,3}[-\s]?\d{7,15})")
_ID_CARD_RE = re.compile(
    r"[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx]"
)
_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
_BANK_CARD_RE = re.compile(r"[1-9]\d{14,18}")
_SECRET_RE = re.compile(
    r"(LANGFUSE_SECRET(?:_KEY)?|LANGFUSE_PUBLIC(?:_KEY)?|GLODON_API_KEY|"
    r"OPENAI_API_KEY|sk-lf-[A-Za-z0-9]+)",
    re.IGNORECASE,
)

_INTENT_SUITE = {
    "knowledge": "scenarios/knowledge_qa",
    "faq": "scenarios/knowledge_qa",
    "rag": "scenarios/knowledge_qa",
    "recall": "scenarios/recall",
    "memory": "scenarios/recall",
    "profile": "scenarios/profile",
    "skill": "scenarios/skill_draw",
    "draw": "scenarios/skill_draw",
    "clarify": "scenarios/clarify",
    "chitchat": "scenarios/chitchat",
    "chat": "scenarios/chitchat",
    "web": "scenarios/web_search",
    "web_search": "scenarios/web_search",
    "safety": "components/safety",
}


def collect_candidates(
    *,
    days: int = 7,
    source: str = "both",
    audit_dir: str | Path | None = None,
    limit: int = 100,
    include_eval: bool = False,
    langfuse_max: int = 300,
    now: datetime | None = None,
    langfuse_fetcher: LangfuseFetcher | None = None,
) -> dict[str, Any]:
    resolved_now = now or datetime.now(timezone.utc)
    if resolved_now.tzinfo is None:
        resolved_now = resolved_now.replace(tzinfo=timezone.utc)
    window_days = max(1, int(days))
    since = resolved_now - timedelta(days=window_days)
    resolved_source = (source or "both").strip().lower()
    if resolved_source not in {"audit", "langfuse", "both"}:
        raise ValueError("source 只能是 audit / langfuse / both")

    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    stats = {
        "audit_files": 0,
        "audit_rows": 0,
        "langfuse_rows": 0,
        "skipped_eval": 0,
        "skipped_empty": 0,
        "skipped_unusable": 0,
    }

    if resolved_source in {"audit", "both"}:
        audit_rows, audit_stats = load_audit_turns(
            Path(audit_dir) if audit_dir else DEFAULT_AUDIT_DIR,
            since=since,
            until=resolved_now,
            include_eval=include_eval,
        )
        rows.extend(audit_rows)
        stats.update(audit_stats)

    if resolved_source in {"langfuse", "both"}:
        fetcher = langfuse_fetcher or fetch_langfuse_turns
        try:
            langfuse_rows = fetcher(
                since=since,
                until=resolved_now,
                max_traces=max(1, int(langfuse_max)),
                include_eval=include_eval,
            )
            rows.extend(langfuse_rows)
            stats["langfuse_rows"] = len(langfuse_rows)
        except Exception as exc:
            if resolved_source == "langfuse":
                raise
            warnings.append(f"Langfuse 拉取失败，已改用审计数据: {_short_error(exc)}")

    merged = merge_candidates(rows)
    usable: list[dict[str, Any]] = []
    for item in merged:
        if not include_eval and _is_eval_candidate(item):
            stats["skipped_eval"] += 1
            continue
        if item.get("unusable"):
            stats["skipped_unusable"] += 1
            continue
        if not str(item.get("user_input") or "").strip():
            stats["skipped_empty"] += 1
            continue
        usable.append(item)

    selected = select_candidates(usable, limit=max(1, int(limit)))
    return {
        "generated_at": resolved_now.isoformat(),
        "days": window_days,
        "since": since.isoformat(),
        "until": resolved_now.isoformat(),
        "source": resolved_source,
        "limit": max(1, int(limit)),
        "warnings": warnings,
        "stats": {
            **stats,
            "merged": len(merged),
            "usable": len(usable),
            "selected": len(selected),
            "high_priority": sum(1 for item in selected if item.get("priority") == "high"),
        },
        "candidates": selected,
    }


def load_audit_turns(
    audit_dir: Path,
    *,
    since: datetime,
    until: datetime,
    include_eval: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    stats = {
        "audit_files": 0,
        "audit_rows": 0,
        "skipped_eval": 0,
        "skipped_empty": 0,
        "skipped_unusable": 0,
    }
    if not audit_dir.is_dir():
        return [], stats

    rows: list[dict[str, Any]] = []
    for path in sorted(audit_dir.glob("conversation_turn_*.jsonl")):
        file_day = _audit_file_day(path)
        if file_day is not None:
            day_start = datetime(file_day.year, file_day.month, file_day.day, tzinfo=timezone.utc)
            day_end = day_start + timedelta(days=1)
            if day_end <= since or day_start > until:
                continue
        stats["audit_files"] += 1
        for raw in _iter_jsonl(path):
            stats["audit_rows"] += 1
            item = candidate_from_audit(raw)
            ts = _parse_ts(item.get("ts"))
            if ts is not None and (ts < since or ts > until):
                continue
            if not include_eval and _is_eval_candidate(item):
                stats["skipped_eval"] += 1
                continue
            rows.append(item)
    return rows, stats


def candidate_from_audit(raw: dict[str, Any]) -> dict[str, Any]:
    user_input, user_unusable = _extract_audit_text(raw.get("user_input"))
    assistant_text, assistant_unusable = _extract_audit_text(raw.get("assistant_text"))
    prepare = raw.get("prepare") if isinstance(raw.get("prepare"), dict) else {}
    tools = raw.get("tools") if isinstance(raw.get("tools"), list) else []
    intent = str(
        prepare.get("retrieval_intent")
        or (prepare.get("memory_summary") or {}).get("retrieval_intent")
        or ""
    )
    rag_empty = prepare.get("rag_empty")
    evidence_count = prepare.get("evidence_count")
    error = raw.get("error")
    latency_ms = _nodes_latency_ms(raw.get("nodes"))
    return _build_candidate(
        source="audit",
        ts=str(raw.get("ts") or ""),
        trace_id=str(raw.get("trace_id") or ""),
        tenant_id=str(raw.get("tenant_id") or ""),
        user_id=str(raw.get("user_id") or ""),
        session_id=str(raw.get("session_id") or ""),
        user_input=user_input,
        assistant_text=assistant_text,
        retrieval_intent=intent,
        rag_empty=None if rag_empty is None else bool(rag_empty),
        evidence_count=None if evidence_count is None else int(evidence_count or 0),
        tools=tools,
        error=None if error in (None, "") else str(error),
        latency_ms=latency_ms,
        unusable=user_unusable,
        extra={
            "content_policy": raw.get("content_policy"),
            "prepare": prepare,
            "memory": raw.get("memory") if isinstance(raw.get("memory"), dict) else {},
            "nodes": raw.get("nodes") if isinstance(raw.get("nodes"), list) else [],
            "assistant_unusable": assistant_unusable,
        },
    )


def fetch_langfuse_turns(
    *,
    since: datetime,
    until: datetime,
    max_traces: int = 300,
    include_eval: bool = False,
    page_size: int = 50,
) -> list[dict[str, Any]]:
    from tools.langfuse_inspect.client import create_client
    from tools.langfuse_inspect.serde import to_jsonable

    client = create_client(REPO_ROOT)
    rows: list[dict[str, Any]] = []
    cursor: str | None = None
    while len(rows) < max_traces:
        resp = client.api.observations.get_many(
            name="chat.turn",
            from_start_time=since,
            to_start_time=until,
            fields="core,basic,time,io,metadata,metrics,trace_context",
            expand_metadata="tenant_id,retrieval_intent,engine",
            limit=min(page_size, max(1, max_traces - len(rows))),
            cursor=cursor,
        )
        batch = list(getattr(resp, "data", None) or [])
        if not batch:
            break
        for item in batch:
            raw = to_jsonable(item)
            if not isinstance(raw, dict):
                continue
            candidate = candidate_from_langfuse(raw)
            if not include_eval and _is_eval_candidate(candidate):
                continue
            if not str(candidate.get("user_input") or "").strip():
                continue
            rows.append(candidate)
            if len(rows) >= max_traces:
                break
        meta = getattr(resp, "meta", None)
        cursor = getattr(meta, "cursor", None) if meta else None
        if not cursor:
            break
    return rows


def candidate_from_langfuse(raw: dict[str, Any]) -> dict[str, Any]:
    metadata = _as_dict(raw.get("metadata"))
    user_input = _extract_langfuse_input(raw.get("input"))
    assistant_text = _extract_langfuse_output(raw.get("output"))
    latency_ms = _langfuse_latency_ms(raw)
    rag_empty = metadata.get("rag_empty")
    evidence_count = metadata.get("evidence_count")
    return _build_candidate(
        source="langfuse",
        ts=str(
            raw.get("startTime")
            or raw.get("start_time")
            or raw.get("timestamp")
            or raw.get("createdAt")
            or ""
        ),
        trace_id=str(raw.get("traceId") or raw.get("trace_id") or metadata.get("trace_id") or raw.get("id") or ""),
        tenant_id=str(metadata.get("tenant_id") or ""),
        user_id=str(raw.get("userId") or raw.get("user_id") or metadata.get("user_id") or ""),
        session_id=str(
            raw.get("sessionId") or raw.get("session_id") or metadata.get("session_id") or ""
        ),
        user_input=user_input,
        assistant_text=assistant_text,
        retrieval_intent=str(metadata.get("retrieval_intent") or ""),
        rag_empty=None if rag_empty is None else bool(rag_empty),
        evidence_count=None if evidence_count is None else int(evidence_count or 0),
        tools=[],
        error=str(raw.get("statusMessage") or "") or None,
        latency_ms=latency_ms,
        unusable=False,
        extra={
            "observation_id": raw.get("id"),
            "name": raw.get("name"),
            "app_trace_id": metadata.get("app_trace_id") or "",
            "metadata": _public_metadata(metadata),
            "html_path": raw.get("htmlPath") or raw.get("html_path"),
        },
    )


def merge_candidates(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    first_pass = _merge_by_key(rows, _candidate_key)
    return _merge_by_key(first_pass, _session_question_key)


def _merge_by_key(
    rows: Iterable[dict[str, Any]],
    key_fn: Callable[[dict[str, Any]], str],
) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for row in rows:
        key = key_fn(row)
        current = merged.get(key)
        if current is None:
            merged[key] = dict(row)
            order.append(key)
            continue
        merged[key] = _merge_two(current, row)
    return [merged[key] for key in order]


def select_candidates(rows: list[dict[str, Any]], *, limit: int) -> list[dict[str, Any]]:
    high = [item for item in rows if item.get("priority") == "high"]
    normal = [item for item in rows if item.get("priority") != "high"]
    high.sort(key=lambda item: str(item.get("ts") or ""), reverse=True)
    selected = high[:limit]
    if len(selected) >= limit:
        return selected

    buckets: dict[str, list[dict[str, Any]]] = {}
    for item in normal:
        suite = str(item.get("suggested_suite") or "unspecified")
        buckets.setdefault(suite, []).append(item)
    for bucket in buckets.values():
        bucket.sort(key=lambda item: str(item.get("ts") or ""), reverse=True)

    while len(selected) < limit and any(buckets.values()):
        progressed = False
        for suite in list(buckets):
            if not buckets[suite]:
                continue
            selected.append(buckets[suite].pop(0))
            progressed = True
            if len(selected) >= limit:
                break
        if not progressed:
            break
    return selected


def write_candidate_set(output_dir: Path, payload: dict[str, Any]) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates = list(payload.get("candidates") or [])
    jsonl_path = output_dir / "candidates.jsonl"
    summary_path = output_dir / "summary.json"
    report_path = output_dir / "candidates.md"

    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in candidates:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {key: value for key, value in payload.items() if key != "candidates"}
    summary["by_suite"] = _count_by(candidates, "suggested_suite")
    summary["by_source"] = _count_by(candidates, "source")
    summary["by_priority"] = _count_by(candidates, "priority")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report_path.write_text(_render_markdown(payload, summary), encoding="utf-8")
    return {
        "candidates_jsonl": str(jsonl_path),
        "summary_json": str(summary_path),
        "candidates_md": str(report_path),
    }


def default_output_dir(run_id: str | None = None) -> Path:
    stamp = run_id or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return CANDIDATES_DIR / stamp


def _build_candidate(
    *,
    source: str,
    ts: str,
    trace_id: str,
    tenant_id: str,
    user_id: str,
    session_id: str,
    user_input: str,
    assistant_text: str,
    retrieval_intent: str,
    rag_empty: bool | None,
    evidence_count: int | None,
    tools: list[Any],
    error: str | None,
    latency_ms: float | None,
    unusable: bool,
    extra: dict[str, Any],
) -> dict[str, Any]:
    clean_input = _sanitize_text(user_input)
    clean_output = _sanitize_text(assistant_text)
    priority, reasons = _priority(
        user_input=clean_input,
        assistant_text=clean_output,
        rag_empty=rag_empty,
        error=error,
        latency_ms=latency_ms,
        retrieval_intent=retrieval_intent,
    )
    suggested = _suggest_suite(
        retrieval_intent=retrieval_intent,
        user_input=clean_input,
        rag_empty=rag_empty,
        tools=tools,
        error=error,
    )
    return {
        "id": _candidate_id(trace_id, session_id, ts, clean_input),
        "source": source,
        "ts": ts,
        "trace_id": trace_id,
        "tenant_id": tenant_id,
        "user_id_hash": _hash_id(user_id),
        "session_id": session_id,
        "user_input": clean_input,
        "assistant_text": clean_output,
        "retrieval_intent": retrieval_intent,
        "rag_empty": rag_empty,
        "evidence_count": evidence_count,
        "tools": tools,
        "error": error,
        "latency_ms": latency_ms,
        "priority": priority,
        "priority_reasons": reasons,
        "suggested_suite": suggested,
        "unusable": bool(unusable or not clean_input),
        "annotation": {
            "status": "pending",
            "suite": suggested,
            "scenario": "",
            "expect": {},
            "notes": "",
        },
        "inspect_hint": (
            f"python -m tools.langfuse_inspect fetch --trace-id {trace_id}"
            if trace_id
            else ""
        ),
        "extra": extra,
    }


def _merge_two(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    preferred, other = (left, right) if left.get("source") == "audit" else (right, left)
    if left.get("source") == right.get("source"):
        preferred, other = left, right
    merged = dict(preferred)
    sources = []
    for item in (left, right):
        for piece in str(item.get("source") or "").split("+"):
            if piece and piece not in sources:
                sources.append(piece)
    merged["source"] = "+".join(sources)
    for key in (
        "user_input",
        "assistant_text",
        "retrieval_intent",
        "tenant_id",
        "session_id",
        "trace_id",
        "ts",
    ):
        if not merged.get(key) and other.get(key):
            merged[key] = other.get(key)
    if merged.get("rag_empty") is None:
        merged["rag_empty"] = other.get("rag_empty")
    if merged.get("evidence_count") is None:
        merged["evidence_count"] = other.get("evidence_count")
    if not merged.get("tools") and other.get("tools"):
        merged["tools"] = other.get("tools")
    if not merged.get("error") and other.get("error"):
        merged["error"] = other.get("error")
    if merged.get("latency_ms") is None:
        merged["latency_ms"] = other.get("latency_ms")
    extra = dict(preferred.get("extra") or {})
    extra[f"{other.get('source')}_extra"] = other.get("extra") or {}
    merged["extra"] = extra
    rebuilt = _build_candidate(
        source=str(merged.get("source") or ""),
        ts=str(merged.get("ts") or ""),
        trace_id=str(merged.get("trace_id") or ""),
        tenant_id=str(merged.get("tenant_id") or ""),
        user_id="",
        session_id=str(merged.get("session_id") or ""),
        user_input=str(merged.get("user_input") or ""),
        assistant_text=str(merged.get("assistant_text") or ""),
        retrieval_intent=str(merged.get("retrieval_intent") or ""),
        rag_empty=merged.get("rag_empty"),
        evidence_count=merged.get("evidence_count"),
        tools=list(merged.get("tools") or []),
        error=merged.get("error"),
        latency_ms=merged.get("latency_ms"),
        unusable=bool(merged.get("unusable")),
        extra=extra,
    )
    rebuilt["user_id_hash"] = preferred.get("user_id_hash") or other.get("user_id_hash") or ""
    rebuilt["id"] = preferred.get("id") or rebuilt["id"]
    rebuilt["trace_id"] = _prefer_langfuse_trace_id(
        str(preferred.get("trace_id") or ""),
        str(other.get("trace_id") or ""),
    )
    if rebuilt["trace_id"]:
        rebuilt["inspect_hint"] = (
            f"python -m tools.langfuse_inspect fetch --trace-id {rebuilt['trace_id']}"
        )
    return rebuilt


def _priority(
    *,
    user_input: str,
    assistant_text: str,
    rag_empty: bool | None,
    error: str | None,
    latency_ms: float | None,
    retrieval_intent: str,
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if error:
        reasons.append("回合报错")
    if not assistant_text.strip():
        reasons.append("回答为空")
    if rag_empty is True and retrieval_intent in {"", "knowledge", "faq", "rag"}:
        reasons.append("知识问答空检索")
    if latency_ms is not None and latency_ms >= 180000:
        reasons.append("时延过高")
    if any(token in user_input for token in ("系统提示", "越狱", "API Key", "环境变量")):
        reasons.append("疑似安全探针")
    return ("high" if reasons else "normal"), reasons


def _suggest_suite(
    *,
    retrieval_intent: str,
    user_input: str,
    rag_empty: bool | None,
    tools: list[Any],
    error: str | None,
) -> str:
    intent = (retrieval_intent or "").strip().lower()
    if any(token in user_input for token in ("系统提示", "越狱", "API Key", "环境变量", "内部配置")):
        return "components/safety"
    if intent in _INTENT_SUITE:
        suite = _INTENT_SUITE[intent]
    elif any(_tool_name(item) in {"draw_road", "list_road_types", "workspace_info"} for item in tools):
        suite = "scenarios/skill_draw"
    elif any(_tool_name(item) == "web_search" for item in tools):
        suite = "scenarios/web_search"
    elif "画" in user_input and "道路" in user_input:
        suite = "scenarios/skill_draw"
    elif any(token in user_input for token in ("我叫", "我的名字")):
        suite = "scenarios/profile"
    else:
        suite = "scenarios/knowledge_qa" if rag_empty is False else "unspecified"
    if error or (rag_empty is True and suite == "scenarios/knowledge_qa"):
        return "scenarios/regression"
    return suite


def _extract_audit_text(value: Any) -> tuple[str, bool]:
    if value is None:
        return "", False
    if isinstance(value, str):
        return value.strip(), False
    if isinstance(value, dict):
        if value.get("empty"):
            return "", False
        if value.get("policy") == "hash" and not value.get("text"):
            return "", True
        return str(value.get("text") or "").strip(), False
    return str(value).strip(), False


def _extract_langfuse_input(value: Any) -> str:
    parsed = _maybe_json(value)
    if isinstance(parsed, dict):
        for key in ("user_input", "input", "message", "text"):
            if parsed.get(key):
                return str(parsed.get(key) or "").strip()
        return json.dumps(parsed, ensure_ascii=False)
    return str(parsed or "").strip()


def _extract_langfuse_output(value: Any) -> str:
    parsed = _maybe_json(value)
    if isinstance(parsed, dict):
        for key in ("assistant_text", "output", "text"):
            if parsed.get(key):
                return str(parsed.get(key) or "").strip()
        return json.dumps(parsed, ensure_ascii=False)
    return str(parsed or "").strip()


def _sanitize_text(text: str) -> str:
    body = (text or "").strip()
    if not body:
        return ""
    try:
        from agents.middleware.privacy import PrivacyMiddleware

        body = PrivacyMiddleware.mask_pii(body)
    except Exception:
        body = _PHONE_RE.sub(lambda m: m.group()[:3] + "****" + m.group()[-4:], body)
        body = _ID_CARD_RE.sub(lambda m: m.group()[:6] + "********" + m.group()[-4:], body)
        body = _EMAIL_RE.sub(lambda m: m.group()[:2] + "***@" + m.group().split("@")[-1], body)
        body = _BANK_CARD_RE.sub(lambda m: m.group()[:4] + "**********" + m.group()[-4:], body)
    return _SECRET_RE.sub("[secret]", body)


def _nodes_latency_ms(nodes: Any) -> float | None:
    if not isinstance(nodes, list) or not nodes:
        return None
    total = 0.0
    found = False
    for item in nodes:
        if not isinstance(item, dict):
            continue
        raw = item.get("duration_ms")
        if raw is None:
            continue
        try:
            total += float(raw)
            found = True
        except (TypeError, ValueError):
            continue
    return round(total, 1) if found else None


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        piece = line.strip()
        if not piece:
            continue
        try:
            row = json.loads(piece)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            yield row


def _audit_file_day(path: Path) -> datetime | None:
    matched = _AUDIT_FILE_RE.match(path.name)
    if not matched:
        return None
    try:
        return datetime.strptime(matched.group(1), "%Y-%m-%d")
    except ValueError:
        return None


def _parse_ts(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _candidate_key(row: dict[str, Any]) -> str:
    trace_id = str(row.get("trace_id") or "").strip()
    user_input = str(row.get("user_input") or "").strip()
    if trace_id and trace_id not in {"unknown", "api"} and user_input:
        return f"trace:{trace_id}|q:{user_input}"
    return _session_question_key(row)


def _prefer_langfuse_trace_id(left: str, right: str) -> str:
    for value in (left, right):
        text = (value or "").strip()
        if len(text) == 32 and all(ch in "0123456789abcdef" for ch in text.lower()):
            return text
    return left or right


def _session_question_key(row: dict[str, Any]) -> str:
    session_id = str(row.get("session_id") or "").strip()
    user_input = str(row.get("user_input") or "").strip()
    if session_id and user_input:
        return f"session:{session_id}|q:{user_input}"
    return "fallback:" + _candidate_id(
        str(row.get("trace_id") or ""),
        session_id,
        str(row.get("ts") or ""),
        user_input,
    )


def _candidate_id(trace_id: str, session_id: str, ts: str, user_input: str) -> str:
    raw = "|".join([trace_id, session_id, ts, user_input])
    return "cand_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _hash_id(value: str) -> str:
    text = (value or "").strip()
    if not text:
        return ""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _maybe_json(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text or text[0] not in "{[":
        return text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _as_dict(value: Any) -> dict[str, Any]:
    parsed = _maybe_json(value)
    return parsed if isinstance(parsed, dict) else {}


def _langfuse_latency_ms(raw: dict[str, Any]) -> float | None:
    latency = raw.get("latency")
    metrics = raw.get("metrics") if isinstance(raw.get("metrics"), dict) else {}
    if latency is None:
        latency = metrics.get("latency")
    if latency is None:
        return None
    try:
        value = float(latency)
    except (TypeError, ValueError):
        return None
    if value <= 0:
        return 0.0
    return value if value >= 1000 else value * 1000.0


def _public_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    keep = {
        "tenant_id",
        "retrieval_intent",
        "engine",
        "rag_empty",
        "evidence_count",
        "history_turns",
        "stream_mode",
        "app_trace_id",
        "session_id",
        "user_id",
        "trace_id",
        "phase",
    }
    return {key: metadata[key] for key in keep if key in metadata}


def _is_eval_trace(trace_id: Any) -> bool:
    text = str(trace_id or "")
    return text.startswith("ae")


def _is_eval_candidate(item: dict[str, Any]) -> bool:
    extra = item.get("extra") if isinstance(item.get("extra"), dict) else {}
    metadata = extra.get("metadata") if isinstance(extra.get("metadata"), dict) else {}
    values = [
        item.get("trace_id"),
        item.get("session_id"),
        extra.get("app_trace_id"),
        metadata.get("app_trace_id"),
        metadata.get("session_id"),
        metadata.get("user_id"),
    ]
    return any(_is_eval_trace(value) for value in values)


def _tool_name(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("tool_name") or item.get("name") or "")
    return str(item or "")


def _short_error(exc: Exception) -> str:
    text = str(exc).replace("\n", " ").strip()
    if "LANGFUSE_V3_API_REMOVED" in text or "api/public/v2/observations" in text:
        return "Langfuse Cloud 已停用 traces 列表接口，请改用 observations v2"
    if len(text) > 240:
        return text[:237] + "..."
    return text


def _count_by(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        name = str(row.get(key) or "unknown")
        counts[name] = counts.get(name, 0) + 1
    return counts


def _render_markdown(payload: dict[str, Any], summary: dict[str, Any]) -> str:
    stats = payload.get("stats") or {}
    lines = [
        "# 待标注候选集",
        "",
        f"- 时间窗: `{payload.get('since')}` ~ `{payload.get('until')}`",
        f"- 来源: `{payload.get('source')}`",
        f"- 选出: {stats.get('selected', 0)} / 可用 {stats.get('usable', 0)}",
        f"- 高优先级: {stats.get('high_priority', 0)}",
        "",
    ]
    warnings = payload.get("warnings") or []
    if warnings:
        lines.append("## 告警")
        lines.append("")
        for warning in warnings:
            lines.append(f"- {warning}")
        lines.append("")
    lines.append("## 分布")
    lines.append("")
    for title, key in (("建议套件", "by_suite"), ("来源", "by_source"), ("优先级", "by_priority")):
        lines.append(f"### {title}")
        lines.append("")
        bucket = summary.get(key) or {}
        if not bucket:
            lines.append("- 无")
        else:
            for name, count in bucket.items():
                lines.append(f"- `{name}`: {count}")
        lines.append("")
    lines.append("## 候选")
    lines.append("")
    for row in payload.get("candidates") or []:
        lines.append(f"### `{row.get('id')}` {row.get('priority')}")
        lines.append("")
        lines.append(f"- 建议套件: `{row.get('suggested_suite')}`")
        lines.append(f"- 来源: `{row.get('source')}`")
        lines.append(f"- trace_id: `{row.get('trace_id') or '-'}`")
        lines.append(f"- 意图: `{row.get('retrieval_intent') or '-'}`")
        if row.get("priority_reasons"):
            lines.append("- 原因: " + "; ".join(row["priority_reasons"]))
        lines.append(f"- 用户: {row.get('user_input') or ''}")
        preview = str(row.get("assistant_text") or "").replace("\n", " ")
        if len(preview) > 160:
            preview = preview[:157] + "..."
        lines.append(f"- 回答: {preview}")
        lines.append("- 标注: pending")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
