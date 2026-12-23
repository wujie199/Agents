import asyncio
from typing import Any, Dict, List, Optional

from contracts.domain.evidence import Evidence, SourceType
from contracts.ports.storage.vector import VectorPort


def source_type_from_backend(backend: str) -> SourceType:
    mapping = {
        "vector": SourceType.VECTOR,
        "sql": SourceType.SQL,
        "graph": SourceType.GRAPH,
        "redis_cache": SourceType.CACHE,
        "cache": SourceType.CACHE,
    }
    return mapping.get(backend, SourceType.VECTOR)


def check_acl(metadata: Dict, acl: Any) -> bool:
    """文档 ACL：默认 fail-closed（空白名单不放行；acl 缺失拒绝）。"""
    if acl is None:
        return False
    meta = metadata or {}
    doc_id = meta.get("doc_id") or meta.get("document_id") or ""
    if hasattr(acl, "can_access_doc"):
        return bool(acl.can_access_doc(str(doc_id).strip() if doc_id else ""))
    return False


def check_owner(metadata: Dict, acl: Any, user_id: str) -> bool:
    """按 owner_user_id 隔离；无归属不再视为共享（需 cross_user_docs 才可读）。"""
    if acl is None:
        return False
    meta = metadata or {}
    owner = str(meta.get("owner_user_id") or "").strip()
    if hasattr(acl, "can_access_owner"):
        # 无归属：仅跨用户管理员可读，避免旧共享库继续泄露
        if not owner:
            return bool(getattr(acl, "cross_user_docs", False))
        return bool(acl.can_access_owner(owner, user_id or ""))
    return True


def filter_evidences_by_acl(
    evidences: List[Evidence],
    acl: Any,
    *,
    user_id: Optional[str] = None,
) -> List[Evidence]:
    """按 ACL（及可选用户归属）过滤证据；acl 为 None 或空白名单（且非 allow_all）→ 无结果。"""
    if acl is None:
        return []
    out: List[Evidence] = []
    for ev in evidences:
        meta = ev.metadata or {}
        if not check_acl(meta, acl):
            continue
        if user_id is not None and not check_owner(meta, acl, user_id):
            continue
        out.append(ev)
    return out


def search_results_to_evidences(
    results: List[Any],
    source_type: SourceType = SourceType.VECTOR,
) -> List[Evidence]:
    evidences = []
    for r in results:
        if isinstance(r, dict):
            meta = dict(r.get("metadata") or {})
            evidences.append(
                Evidence(
                    id=str(r.get("id") or meta.get("chunk_id") or ""),
                    content=str(r.get("content") or ""),
                    source_type=source_type,
                    score=float(r.get("score", 0.0)),
                    citation=meta.get("source_path"),
                    metadata=meta,
                )
            )
            continue
        meta = getattr(r, "metadata", None) or {}
        evidences.append(
            Evidence(
                id=getattr(r, "id", meta.get("chunk_id", "")),
                content=getattr(r, "content", None) or "",
                source_type=source_type,
                score=float(getattr(r, "score", 0.0)),
                citation=meta.get("source_path"),
                metadata=meta,
            )
        )
    return evidences


async def vector_similarity_search(
    vector_port: VectorPort,
    collection: str,
    query_vector: List[float],
    top_k: int,
    tenant_id: str,
    acl: Any,
    *,
    user_id: Optional[str] = None,
) -> List[Evidence]:
    results = await asyncio.to_thread(
        vector_port.similarity_search,
        collection,
        query_vector,
        top_k,
        {"tenant_id": tenant_id},
    )
    evidences = []
    for r in results:
        meta = r.metadata or {}
        if not check_acl(meta, acl):
            continue
        if user_id is not None and not check_owner(meta, acl, user_id):
            continue
        evidences.append(
            Evidence(
                id=r.id,
                content=r.content or "",
                source_type=SourceType.VECTOR,
                score=r.score,
                citation=meta.get("source_path"),
                metadata=meta,
            )
        )
    return evidences


async def cache_get(cache_port: Any, key: str) -> Any:
    value = cache_port.get(key)
    if asyncio.iscoroutine(value):
        return await value
    return value


async def cache_set(cache_port: Any, key: str, value: Any, ttl: Optional[int] = None) -> None:
    result = cache_port.set(key, value, ttl)
    if asyncio.iscoroutine(result):
        await result
