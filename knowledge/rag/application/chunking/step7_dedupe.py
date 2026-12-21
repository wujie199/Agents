"""Step7：去重与父子关系收束（对齐 deepAgents）。"""

import re
from hashlib import md5
from typing import Callable, List, Optional, Set, Tuple

from knowledge.rag.application.chunking.models import ScoredChunk
from knowledge.rag.config.chunk_pipeline import ChunkPipelineConfig
from knowledge.rag.shared.dedupe import _cosine_similarity

_WS = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    return _WS.sub(" ", (text or "").strip())


def content_md5(text: str) -> str:
    return md5(normalize_text(text).encode("utf-8")).hexdigest()


def _info_score(ch: ScoredChunk) -> float:
    if ch.score is not None:
        return float(ch.score)
    dims = ch.dimension_scores or {}
    if dims.get("info_density") is not None:
        return float(dims["info_density"])
    return float(ch.size or len(ch.content or "")) / 1000.0


def better_chunk(a: ScoredChunk, b: ScoredChunk) -> ScoredChunk:
    sa, sb = _info_score(a), _info_score(b)
    if sa != sb:
        return a if sa > sb else b
    la, lb = len(a.content or ""), len(b.content or "")
    if la != lb:
        return a if la > lb else b
    ida = str(a.metadata.get("chunk_id") or "")
    idb = str(b.metadata.get("chunk_id") or "")
    return a if ida <= idb else b


def _embed_text(ch: ScoredChunk) -> str:
    cc = (ch.contextualized_content or "").strip()
    return cc if cc else (ch.content or "")


def _chunk_id(ch: ScoredChunk) -> str:
    return str(ch.metadata.get("chunk_id") or "")


def prune_parents(
    parents: List[ScoredChunk],
    kept_child_ids: Set[str],
) -> List[ScoredChunk]:
    out: List[ScoredChunk] = []
    for p in parents:
        old = list(p.child_ids or [])
        new_ids = [cid for cid in old if cid in kept_child_ids]
        if not new_ids and old:
            continue
        p.child_ids = new_ids
        out.append(p)
    return out


def rebind_child_parents(
    children: List[ScoredChunk],
    parents: List[ScoredChunk],
) -> None:
    alive = {
        str(p.metadata.get("chunk_id") or "")
        for p in parents
        if p.metadata.get("chunk_id")
    }
    for ch in children:
        pid = ch.parent_id or ""
        if pid and pid not in alive:
            ch.parent_id = None
            ch.metadata.pop("parent_id", None)
            ch.metadata["orphan_after_dedup"] = True


def run_step7_dedupe(
    chunks: List[ScoredChunk],
    cfg: ChunkPipelineConfig,
    embed_fn: Optional[Callable[[List[str]], List[List[float]]]] = None,
    has_parent_child: bool = False,
    parents: Optional[List[ScoredChunk]] = None,
) -> Tuple[List[ScoredChunk], List[ScoredChunk]]:
    """精确去重 + 语义去重 + 边界重叠 + 父节点 prune/rebind。"""
    parents = list(parents or [])
    if not chunks:
        return chunks, parents

    # L1 精确去重（规范化 MD5 + better_chunk）
    if cfg.enable_exact_dedupe:
        winners: dict[str, ScoredChunk] = {}
        order: List[str] = []
        for ch in chunks:
            key = content_md5(ch.content) if normalize_text(ch.content) else f"empty:{_chunk_id(ch)}"
            if key not in winners:
                winners[key] = ch
                order.append(key)
            else:
                winners[key] = better_chunk(winners[key], ch)
        deduped = [winners[k] for k in order]
    else:
        deduped = list(chunks)

    # L2 语义去重（贪心 + 择优；优先用 contextualized）
    if cfg.enable_semantic_dedupe and len(deduped) > 1 and embed_fn is not None:
        texts = [_embed_text(c) for c in deduped]
        try:
            vectors = embed_fn(texts)
            kept: List[ScoredChunk] = []
            kept_vecs: List[List[float]] = []
            for ch, vec in zip(deduped, vectors):
                duplicate = False
                for i, (existing_vec, existing_ch) in enumerate(zip(kept_vecs, kept)):
                    if _cosine_similarity(vec, existing_vec) >= cfg.semantic_dedup_threshold:
                        winner = better_chunk(existing_ch, ch)
                        kept[i] = winner
                        if winner is ch:
                            kept_vecs[i] = vec
                        duplicate = True
                        break
                if not duplicate:
                    kept.append(ch)
                    kept_vecs.append(vec)
            deduped = kept
        except Exception:
            pass

    # L3 边界重叠（无父子时）
    if not has_parent_child and cfg.overlap_ratio > 0 and len(deduped) > 1:
        for i in range(len(deduped) - 1):
            left, right = deduped[i], deduped[i + 1]
            overlap_size = int(min(left.size, right.size) * cfg.overlap_ratio)
            if overlap_size <= 0:
                continue
            left.metadata["overlap_tail"] = left.content[-overlap_size:]
            right.metadata["overlap_head"] = right.content[:overlap_size]

    kept_ids = {_chunk_id(c) for c in deduped if _chunk_id(c)}
    if has_parent_child and parents:
        parents = prune_parents(parents, kept_ids)
        rebind_child_parents(deduped, parents)
    else:
        # 无父列表时仅清理悬空 parent_id（不拿 child_id 当 parent）
        for ch in deduped:
            if ch.parent_id and ch.parent_id not in {
                str(p.metadata.get("chunk_id") or "") for p in parents
            }:
                # parents 为空时保留 parent_id（由上层 store 负责）
                if parents:
                    ch.parent_id = None
                    ch.metadata.pop("parent_id", None)

    return deduped, parents
