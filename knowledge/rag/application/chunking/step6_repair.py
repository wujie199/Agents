"""Step6：上下文修复（coref / 实体回填 / 结构，对齐 deepAgents）。"""

import re
from typing import Dict, List, Optional

from knowledge.rag.application.chunking.models import RepairTask, ScoredChunk, StructuralUnit
from knowledge.rag.application.chunking.text_utils import _CN_PRONOUNS, keyword_set
from knowledge.rag.config.chunk_pipeline import ChunkPipelineConfig

_TASK_ORDER = {
    "structure_repair": 0,
    "structure": 0,
    "coref_repair": 1,
    "reference": 1,
    "context_inject": 2,
    "context": 2,
    "entity_backfill": 3,
    "entity": 3,
}


def _build_entity_definition_index(
    original_content: str,
    chunks: List[ScoredChunk],
    units: Optional[List[StructuralUnit]] = None,
    parents: Optional[List[ScoredChunk]] = None,
) -> Dict[str, str]:
    parts = [original_content or ""]
    parts.extend(c.content for c in chunks)
    if parents:
        parts.extend(p.content for p in parents)
    if units:
        parts.extend(u.content for u in units)
    corpus = "\n".join(parts)
    index: Dict[str, str] = {}
    for match in re.finditer(
        r"([\u4e00-\u9fffA-Za-z0-9_\-]{2,20})(?:是指|定义为|是一种|指的是)([^。！？\n]{4,200})",
        corpus,
    ):
        index[match.group(1)] = match.group(2).strip()
    for match in re.finditer(
        r"([\u4e00-\u9fffA-Za-z0-9_\-]{2,20})[（(]([^）)]+)[）)]",
        corpus,
    ):
        index.setdefault(match.group(1), match.group(2).strip())
    return index


def _find_antecedent_snippet(chunks: List[ScoredChunk], idx: int) -> str:
    if idx > 0:
        prev = chunks[idx - 1].content.strip()
        if prev:
            return prev[-80:]
    for j in range(idx - 1, -1, -1):
        if chunks[j].heading_path == chunks[idx].heading_path:
            return chunks[j].content[-120:]
    return ""


def _extract_used_entities(text: str) -> List[str]:
    return [t for t in keyword_set(text) if len(t) >= 2][:16]


def _extract_block_from_original(original: str, hint: str) -> str:
    if not hint or hint not in original:
        return ""
    start = original.find(hint)
    if start < 0:
        return ""
    snippet = original[start : start + 4000]
    # 优先还原完整 HTML 表
    if "<table" in hint.lower() or "<tr" in hint.lower():
        m = re.search(r"(?is)<table\b.*?</table>", original[max(0, start - 200) :])
        if m:
            return m.group(0)
    lines = snippet.splitlines()
    return "\n".join(lines[: min(40, len(lines))]).strip()


def _apply_task(
    ch: ScoredChunk,
    task: RepairTask,
    *,
    chunks: List[ScoredChunk],
    idx: int,
    entity_index: Dict[str, str],
    original_content: str,
    cfg: ChunkPipelineConfig,
) -> None:
    ttype = task.task_type
    if ttype in ("coref_repair", "reference") and _CN_PRONOUNS.search(ch.content or ""):
        snippet = _find_antecedent_snippet(chunks, idx)
        if snippet and len(snippet) < 80:
            ch.content = f"[上下文: {snippet}]\n{ch.content}"
            ch.size = len(ch.content)
        elif snippet:
            ch.metadata.setdefault("reference_context", snippet)

    elif ttype in ("entity_backfill", "entity"):
        used = _extract_used_entities(ch.content)
        defs: Dict[str, str] = dict(ch.inherited_entities)
        appended = 0
        max_append = int(getattr(cfg, "max_entity_append", 3) or 3)
        for ent in used:
            if appended >= max_append:
                break
            if ent in entity_index and entity_index[ent] not in ch.content:
                definition = entity_index[ent]
                if len(definition) <= cfg.entity_definition_max_chars:
                    ch.content += f"\n[定义: {ent} — {definition}]"
                    appended += 1
                else:
                    defs[ent] = definition
        ch.inherited_entities = defs
        ch.size = len(ch.content)

    elif ttype in ("context_inject", "context"):
        if not ch.content.strip().endswith(("。", "！", "？", ".", "!", "?")):
            nxt = chunks[idx + 1].content[:60] if idx + 1 < len(chunks) else ""
            if nxt:
                ch.metadata["tail_context_hint"] = nxt

    elif ttype in ("structure_repair", "structure"):
        if ch.unit_type in ("table", "table_part"):
            block = _extract_block_from_original(original_content, ch.content[:80])
            if block and len(block) > len(ch.content):
                ch.content = block
                ch.size = len(ch.content)
        if ch.unit_type == "code" and "```" not in ch.content:
            pos = original_content.find(ch.content[:40]) if ch.content else -1
            if pos >= 0:
                window = original_content[max(0, pos - 200) : pos + 1200]
                match = re.search(r"```[\s\S]*?```", window)
                if match:
                    ch.content = match.group(0)
                    ch.size = len(ch.content)


def run_step6_repair(
    chunks: List[ScoredChunk],
    repair_tasks: List[RepairTask],
    original_content: str,
    cfg: ChunkPipelineConfig,
    *,
    units: Optional[List[StructuralUnit]] = None,
    parents: Optional[List[ScoredChunk]] = None,
) -> List[ScoredChunk]:
    """指代 / 实体 / 结构修复。"""
    if not cfg.enable_context_repair or not chunks:
        return chunks

    entity_index = _build_entity_definition_index(
        original_content, chunks, units=units, parents=parents
    )
    task_map: Dict[int, List[RepairTask]] = {}
    for task in repair_tasks:
        task_map.setdefault(task.chunk_index, []).append(task)

    # 机会性实体扫描
    if getattr(cfg, "opportunistic_entity_scan", True):
        for idx, ch in enumerate(chunks):
            used = _extract_used_entities(ch.content)
            orphan = [
                e
                for e in used
                if e in entity_index and entity_index[e] not in ch.content
            ]
            if orphan and not any(
                t.task_type in ("entity_backfill", "entity")
                for t in task_map.get(idx, [])
            ):
                task_map.setdefault(idx, []).append(
                    RepairTask(
                        task_type="entity_backfill",
                        chunk_index=idx,
                        detail={"reason": "opportunistic", "priority": 3},
                    )
                )

    for idx, ch in enumerate(chunks):
        tasks = sorted(
            task_map.get(idx, []),
            key=lambda t: _TASK_ORDER.get(t.task_type, 9),
        )
        for task in tasks:
            _apply_task(
                ch,
                task,
                chunks=chunks,
                idx=idx,
                entity_index=entity_index,
                original_content=original_content,
                cfg=cfg,
            )
        if ch.contextualized_content and not ch.contextualized_content.endswith(
            ch.content
        ):
            prefix = ch.contextualized_content.split("\n---\n", 1)[0]
            ch.contextualized_content = f"{prefix}\n---\n{ch.content}"

    return chunks
