# -*- coding: utf-8 -*-
"""Build evaluation RunContext with RAG cache disabled."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from contracts.domain.context import RequestContext, acl_allow_all_docs
from contracts.composition.run_context import RunContext
from agents.context_factory import (
    build_chat_run_context,
    offline_rag_data_dir,
    resolve_rag_tenant_id,
)

ChatProfile = Literal["dev", "production"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvalStackConfig:
    generation: dict[str, Any]
    judge: dict[str, Any]
    roles: dict[str, Any]
    metrics: dict[str, list[str]]
    output: dict[str, Any]
    ir: dict[str, Any]


from knowledge.rag.config.rag_yaml import load_rag_eval_section


def load_eval_config(config_dir: str | Path = "config") -> EvalStackConfig:
    raw = load_rag_eval_section(config_dir)
    if not raw:
        return EvalStackConfig({}, {}, {}, {}, {}, {})
    return EvalStackConfig(
        generation=dict(raw.get("generation") or {}),
        judge=dict(raw.get("judge") or {}),
        roles=dict(raw.get("roles") or {}),
        metrics=dict(raw.get("metrics") or {}),
        output=dict(raw.get("output") or {}),
        ir=dict(raw.get("ir") or {}),
    )


def _disable_rag_cache(ctx: RunContext) -> None:
    rag = ctx.rag
    if rag is None:
        return
    if hasattr(rag, "_enable_cache"):
        rag._enable_cache = False
    router = getattr(rag, "_router", None)
    if router is not None and hasattr(router, "_enable_cache"):
        router._enable_cache = False
    config = getattr(rag, "_config", None)
    if config is not None and hasattr(config, "enable_cache"):
        try:
            object.__setattr__(config, "enable_cache", False)
        except (AttributeError, TypeError):
            pass


def build_eval_request(
    *,
    sample_tenant_id: str | None,
    default_tenant: str,
    user_id: str,
    session_id: str,
    trace_id: str,
) -> RequestContext:
    tenant = (sample_tenant_id or default_tenant or "default").strip()
    return RequestContext(
        tenant_id=tenant,
        user_id=user_id,
        session_id=session_id,
        trace_id=trace_id,
        channel="rag_eval",
        acl=acl_allow_all_docs(),
    )


def build_eval_run_context(
    request: RequestContext,
    *,
    profile: ChatProfile = "dev",
    config_dir: str = "config",
    data_dir: str = "var/data",
    disable_cache: bool = True,
) -> RunContext:
    """Build chat RunContext for evaluation; optionally disable RAG cache."""
    ctx = build_chat_run_context(
        request,
        profile=profile,
        config_dir=config_dir,
        data_dir=data_dir,
    )
    extra = dict(ctx.extra or {})
    extra["rag_tenant_id"] = resolve_rag_tenant_id(
        request, profile=profile, data_dir=data_dir
    )
    extra["data_dir"] = data_dir
    extra["rag_eval_profile"] = profile
    ctx = replace(ctx, extra=extra)
    if disable_cache:
        _disable_rag_cache(ctx)
    return ctx


def _indexed_tenants(data_dir: str) -> list[str]:
    """离线清单中有文档的租户列表；清单缺失时返回空。"""
    try:
        from knowledge.rag.application.indexing.index_manifest import IndexManifest

        rag_dir = offline_rag_data_dir(data_dir)
        if not (rag_dir / "indexed_by_md5.json").is_file():
            return []
        return IndexManifest.for_data_dir(rag_dir).list_tenants()
    except Exception:
        logger.debug("list indexed tenants failed", exc_info=True)
        return []


def resolve_eval_tenant_id(
    preferred: str | None,
    *,
    data_dir: str,
    profile: ChatProfile = "dev",
    override: str | None = None,
) -> str:
    """
    解析评测检索用 tenant。

    优先级：显式 override → 清单中存在的 preferred → 清单唯一租户 /
    清单中文档最多的租户 → resolve_rag_tenant_id 回退。

    解决 golden 写 default、Web 实际上传到 tenant1 导致评测全空的问题。
    """
    if override and str(override).strip():
        return str(override).strip()

    preferred_id = (preferred or "default").strip() or "default"
    indexed = _indexed_tenants(data_dir)
    if preferred_id in indexed:
        return preferred_id

    if len(indexed) == 1:
        chosen = indexed[0]
        logger.warning(
            "eval tenant remap %s -> %s (only indexed tenant in %s)",
            preferred_id,
            chosen,
            data_dir,
        )
        return chosen

    if indexed:
        try:
            from knowledge.rag.application.indexing.index_manifest import IndexManifest

            man = IndexManifest.for_data_dir(offline_rag_data_dir(data_dir))
            chosen = max(indexed, key=lambda t: man.tenant_doc_count(t))
        except Exception:
            chosen = indexed[0]
        logger.warning(
            "eval tenant remap %s -> %s (preferred missing; indexed=%s)",
            preferred_id,
            chosen,
            indexed,
        )
        return chosen

    from contracts.domain.context import RequestContext as RC

    stub = RC(
        tenant_id=preferred_id,
        user_id="rag_eval",
        session_id="rag-eval",
        trace_id="rag-eval",
        channel="rag_eval",
    )
    return resolve_rag_tenant_id(stub, profile=profile, data_dir=data_dir)


def resolve_sample_rag_request(
    ctx: RunContext,
    sample_tenant_id: str | None,
    *,
    profile: ChatProfile,
    data_dir: str,
) -> RequestContext:
    """Align retrieval tenant via eval remap + resolve_rag_tenant_id."""
    base = ctx.request
    forced = (ctx.extra or {}).get("eval_tenant_id")
    if forced:
        return replace(base, tenant_id=str(forced).strip())

    preferred = (sample_tenant_id or base.tenant_id or "default").strip()
    resolved = resolve_eval_tenant_id(
        preferred,
        data_dir=data_dir,
        profile=profile,
    )
    if resolved != base.tenant_id:
        return replace(base, tenant_id=resolved)
    return base
