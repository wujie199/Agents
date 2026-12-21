"""Step4：父子层级（打包 Step3 子块，不再二次切碎）。"""

import hashlib
import re
from typing import Dict, List, Tuple

from knowledge.rag.application.chunking.models import ScoredChunk
from knowledge.rag.application.chunking.text_utils import keyword_set
from knowledge.rag.config.chunk_pipeline import ChunkPipelineConfig

_ATOMIC_TYPES = frozenset({"table", "table_part", "formula"})
_DEFINITION_RE = re.compile(
    r"([\u4e00-\u9fffA-Za-z0-9_\-]{2,20})(?:是指|定义为|是一种|指的是)([^。！？\n]{4,120})"
)


def _parent_id(doc_id: str, content: str, index: int) -> str:
    h = hashlib.md5(content.encode()).hexdigest()[:8]
    return f"{doc_id}_parent_{index}_{h}"


def _child_id(doc_id: str, content: str, index: int) -> str:
    h = hashlib.md5(content.encode()).hexdigest()[:8]
    return f"{doc_id}_child_{index}_{h}"


def _summarize_parent(content: str, max_chars: int) -> str:
    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
    if not lines:
        return content[:max_chars]
    head = lines[0][:80]
    body = content[: max_chars - len(head) - 3].replace("\n", " ")
    return f"{head} — {body}"[:max_chars]


def _extract_entities(text: str) -> List[str]:
    tokens = keyword_set(text)
    return [t for t in tokens if len(t) >= 2][:32]


def parent_path_key(heading_path: str) -> str:
    parts = [p.strip() for p in (heading_path or "").split(">") if p.strip()]
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    return " > ".join(parts[:-1])


def _is_heading_chunk(c: ScoredChunk) -> bool:
    if c.unit_type == "heading":
        return True
    text = (c.content or "").strip()
    return c.size <= 40 and bool(
        re.match(r"^[\d.．、\s]*[\u4e00-\u9fffA-Za-z]{1,30}$", text)
    )


def prepare_child_stream(chunks: List[ScoredChunk]) -> List[ScoredChunk]:
    """标题块并入后续正文，不单独作检索子块。"""
    out: List[ScoredChunk] = []
    pending_heads: List[str] = []
    for c in chunks:
        if _is_heading_chunk(c) and c.unit_type not in _ATOMIC_TYPES:
            pending_heads.append(c.content.strip())
            continue
        prefix = ("\n".join(pending_heads) + "\n\n") if pending_heads else ""
        pending_heads = []
        text = (prefix + c.content).strip()
        out.append(
            ScoredChunk(
                content=text,
                unit_type="paragraph" if c.unit_type == "heading" else c.unit_type,
                heading_path=c.heading_path,
                position=c.position,
                density=c.density,
                entities=list(c.entities),
                size=len(text),
                metadata={**dict(c.metadata), "absorbed_headings": bool(prefix)},
            )
        )
    if pending_heads and out:
        last = out[-1]
        text = (last.content + "\n\n" + "\n".join(pending_heads)).strip()
        last.content = text
        last.size = len(text)
    elif pending_heads:
        text = "\n".join(pending_heads)
        out.append(
            ScoredChunk(
                content=text,
                unit_type="paragraph",
                heading_path=text,
                position=0,
                size=len(text),
            )
        )
    return out


def _build_entity_defs_from_chunks(chunks: List[ScoredChunk]) -> Dict[str, str]:
    index: Dict[str, str] = {}
    for ch in chunks:
        for match in _DEFINITION_RE.finditer(ch.content):
            index[match.group(1)] = match.group(2).strip()
    return index


def _pack_group(
    group: List[ScoredChunk],
    *,
    doc_id: str,
    parent_idx_start: int,
    child_idx_start: int,
    cfg: ChunkPipelineConfig,
    entity_index: Dict[str, str],
) -> Tuple[List[ScoredChunk], List[ScoredChunk], int, int]:
    """顺序打包：受 parent_min/max 与 min/max_children 约束，不二次切碎子块。"""
    parent_min = int(getattr(cfg, "parent_min_chars", cfg.parent_target_chars) or 512)
    parent_max = int(getattr(cfg, "parent_max_chars", max(cfg.parent_target_chars, 1024)) or 1024)
    min_children = int(getattr(cfg, "min_children", 2) or 2)
    max_children = int(getattr(cfg, "max_children", 6) or 6)

    retrieval: List[ScoredChunk] = []
    parents: List[ScoredChunk] = []
    parent_idx = parent_idx_start
    child_idx = child_idx_start

    # 原子表/公式：1 父 1 子
    if len(group) == 1 and group[0].unit_type in _ATOMIC_TYPES:
        ch = group[0]
        pid = _parent_id(doc_id, ch.content, parent_idx)
        cid = _child_id(doc_id, ch.content, child_idx)
        parent = ScoredChunk(
            content=ch.content,
            unit_type=ch.unit_type,
            heading_path=ch.heading_path,
            position=parent_idx,
            density=ch.density,
            size=ch.size,
            child_ids=[cid],
            metadata={"chunk_role": "parent", "chunk_id": pid, **ch.metadata},
            chunk_role="parent",
        )
        child = ScoredChunk(
            content=ch.content,
            unit_type=ch.unit_type,
            heading_path=ch.heading_path,
            position=child_idx,
            density=ch.density,
            size=ch.size,
            parent_id=pid,
            metadata={
                "chunk_role": "retrieval",
                "parent_id": pid,
                "chunk_id": cid,
                **ch.metadata,
            },
            chunk_role="retrieval",
        )
        if cfg.enable_contextual_prefix:
            path = (ch.heading_path or "").strip()
            # 表块勿再塞一份内容摘要（易把 token 翻倍）
            if ch.unit_type in _ATOMIC_TYPES:
                child.contextualized_content = (
                    f"[{path}]\n{ch.content}" if path else ch.content
                )
            else:
                child.contextualized_content = (
                    f"[{path}]\n{_summarize_parent(ch.content, cfg.contextual_prefix_max_chars)}\n---\n{ch.content}"
                    if path
                    else ch.content
                )
        parents.append(parent)
        retrieval.append(child)
        return retrieval, parents, parent_idx + 1, child_idx + 1

    buf: List[ScoredChunk] = []
    buf_size = 0

    def flush(force: bool = False) -> None:
        nonlocal parent_idx, child_idx, buf, buf_size
        if not buf:
            return
        if (
            not force
            and len(buf) < min_children
            and buf_size < parent_min
        ):
            return
        # 若未达 min_children 且后面还会追加，延后；force 时强制
        group_text = "\n\n".join(c.content for c in buf)
        pid = _parent_id(doc_id, group_text, parent_idx)
        child_ids: List[str] = []
        parent_defs = _build_entity_defs_from_chunks(buf)
        for part in buf:
            cid = _child_id(doc_id, part.content, child_idx)
            child = ScoredChunk(
                content=part.content,
                unit_type=part.unit_type,
                heading_path=part.heading_path,
                position=child_idx,
                density=part.density,
                entities=list(part.entities) or _extract_entities(part.content),
                size=len(part.content),
                parent_id=pid,
                metadata={
                    "chunk_role": "retrieval",
                    "parent_id": pid,
                    "chunk_id": cid,
                    **dict(part.metadata),
                },
                chunk_role="retrieval",
            )
            if cfg.enable_contextual_prefix:
                path = (part.heading_path or "").strip()
                head = f"[{path}]\n" if path else ""
                if part.unit_type in _ATOMIC_TYPES:
                    child.contextualized_content = f"{head}{child.content}"
                else:
                    prefix = _summarize_parent(
                        group_text, cfg.contextual_prefix_max_chars
                    )
                    child.contextualized_content = (
                        f"{head}{prefix}\n---\n{child.content}"
                    )
            defs = {**entity_index, **parent_defs}
            child.inherited_entities = {
                e: defs[e]
                for e in _extract_entities(child.content)
                if e in defs and defs[e] not in child.content
            }
            retrieval.append(child)
            child_ids.append(cid)
            child_idx += 1

        parent = ScoredChunk(
            content=group_text,
            unit_type=buf[0].unit_type,
            heading_path=buf[0].heading_path,
            position=parent_idx,
            density=sum(c.density for c in buf) / max(1, len(buf)),
            size=len(group_text),
            child_ids=child_ids,
            metadata={"chunk_role": "parent", "chunk_id": pid},
            chunk_role="parent",
        )
        parents.append(parent)
        parent_idx += 1
        buf = []
        buf_size = 0

    for ch in group:
        next_size = buf_size + ch.size + (2 if buf else 0)
        if buf and (
            len(buf) >= max_children
            or (next_size > parent_max and buf_size >= parent_min)
        ):
            flush(force=True)
        buf.append(ch)
        buf_size += ch.size + (2 if len(buf) > 1 else 0)
        if buf_size >= parent_min and len(buf) >= min_children:
            # 有机会在下一块扩展；若已很大则刷出
            if buf_size >= parent_max or len(buf) >= max_children:
                flush(force=True)

    flush(force=True)
    return retrieval, parents, parent_idx, child_idx


def run_step4_hierarchy(
    chunks: List[ScoredChunk],
    doc_id: str,
    cfg: ChunkPipelineConfig,
) -> Tuple[List[ScoredChunk], List[ScoredChunk]]:
    """构建父子层级，返回 (retrieval_chunks, parent_chunks)。"""
    if not cfg.enable_parent_child or not chunks:
        for ch in chunks:
            ch.chunk_role = "retrieval"
            ch.metadata.setdefault("chunk_role", "retrieval")
        return chunks, []

    entity_index = _build_entity_defs_from_chunks(chunks)

    # FAQ：一题一对
    if cfg.domain == "faq" or all(ch.unit_type == "qa" for ch in chunks):
        retrieval: List[ScoredChunk] = []
        parents: List[ScoredChunk] = []
        for i, ch in enumerate(chunks):
            pid = _parent_id(doc_id, ch.content, i)
            cid = _child_id(doc_id, ch.content, i)
            parent = ScoredChunk(
                content=ch.content,
                unit_type="qa",
                heading_path=ch.heading_path,
                position=i,
                density=ch.density,
                size=len(ch.content),
                child_ids=[cid],
                metadata={"chunk_role": "parent", "chunk_id": pid, **ch.metadata},
                chunk_role="parent",
            )
            child = ScoredChunk(
                content=ch.content,
                unit_type="qa",
                heading_path=ch.heading_path,
                position=i,
                density=ch.density,
                size=len(ch.content),
                parent_id=pid,
                metadata={
                    "chunk_role": "retrieval",
                    "parent_id": pid,
                    "chunk_id": cid,
                    **ch.metadata,
                },
                chunk_role="retrieval",
            )
            if cfg.enable_contextual_prefix:
                child.contextualized_content = ch.content
            child.inherited_entities = {
                e: entity_index[e]
                for e in _extract_entities(child.content)
                if e in entity_index and entity_index[e] not in child.content
            }
            parents.append(parent)
            retrieval.append(child)
        return retrieval, parents

    stream = prepare_child_stream(chunks)

    # 顺序分组（path_key 变化开新组；原子表单独）
    groups: List[List[ScoredChunk]] = []
    cur: List[ScoredChunk] = []
    cur_key: str | None = None
    for c in stream:
        if c.unit_type in _ATOMIC_TYPES:
            if cur:
                groups.append(cur)
                cur = []
                cur_key = None
            groups.append([c])
            continue
        key = parent_path_key(c.heading_path) if c.heading_path else "__flat__"
        if cur_key is None:
            cur_key = key
            cur = [c]
        elif key == cur_key:
            cur.append(c)
        else:
            groups.append(cur)
            cur_key = key
            cur = [c]
    if cur:
        groups.append(cur)

    retrieval_all: List[ScoredChunk] = []
    parents_all: List[ScoredChunk] = []
    parent_idx = 0
    child_idx = 0
    for group in groups:
        r, p, parent_idx, child_idx = _pack_group(
            group,
            doc_id=doc_id,
            parent_idx_start=parent_idx,
            child_idx_start=child_idx,
            cfg=cfg,
            entity_index=entity_index,
        )
        retrieval_all.extend(r)
        parents_all.extend(p)

    return retrieval_all, parents_all
