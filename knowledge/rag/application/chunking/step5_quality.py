"""Step5：Chunk 质量评分、碎片合并与修复派单（对齐 deepAgents）。"""

import re
from typing import List, Optional, Tuple

from knowledge.rag.application.chunking.models import RepairTask, ScoredChunk
from knowledge.rag.application.chunking.text_utils import _CN_PRONOUNS, keyword_set
from knowledge.rag.config.chunk_pipeline import ChunkPipelineConfig

_PROTECT_TYPES = frozenset({"table", "table_part", "formula"})
_TITLE_LIKE = re.compile(
    r"^[\d.．、\s]*[\u4e00-\u9fffA-Za-z]{1,40}$"
)


def _score_chunk(ch: ScoredChunk, cfg: ChunkPipelineConfig) -> Tuple[float, dict]:
    text = ch.content or ""
    tokens = keyword_set(text)
    char_len = max(1, len(text))

    info_density = min(1.0, len(tokens) / (char_len / 8))

    completeness = 1.0
    if re.match(r"^(但是|因此|所以|然而|另外|而且)", text.strip()):
        completeness -= 0.35
    if re.search(r"(…|\.\.\.|：|:)\s*$", text.strip()):
        completeness -= 0.25
    if "<table" in text.lower() and "</table>" not in text.lower():
        completeness -= 0.4
    if text.count("|") >= 2 and text.count("\n") == 0:
        completeness -= 0.2
    completeness = max(0.0, completeness)

    entities = [t for t in tokens if len(t) >= 2]
    ch.entities = entities[:32]
    entity_richness = min(1.0, len(entities) / 8)

    readability = 1.0
    if re.search(r"[\x00-\x08]", text):
        readability -= 0.5
    weird = sum(1 for c in text if ord(c) > 0xFFFF)
    if weird > 3:
        readability -= 0.3
    readability = max(0.0, readability)

    approx_tokens = char_len // 2
    length_ok = 1.0
    if approx_tokens < cfg.min_chunk_size // 2:
        length_ok = 0.2
    elif approx_tokens > cfg.max_chunk_size:
        length_ok = 0.3

    # 结构完整性：标题样短块压分
    structure_integrity = 1.0
    if len(text) < cfg.min_chunk_size:
        structure_integrity -= 0.25
    if len(text) < cfg.min_chunk_size and _TITLE_LIKE.match(text.strip()):
        structure_integrity -= 0.3
    structure_integrity = max(0.0, structure_integrity)

    dims = {
        "info_density": info_density,
        "completeness": completeness,
        "entity_richness": entity_richness,
        "readability": readability,
        "length_ok": length_ok,
        "structure_integrity": structure_integrity,
    }
    score = (
        0.25 * info_density
        + 0.20 * completeness
        + 0.15 * entity_richness
        + 0.15 * readability
        + 0.10 * length_ok
        + 0.15 * structure_integrity
    )
    return round(score, 4), dims


def _merge_fragments(scored: List[ScoredChunk], cfg: ChunkPipelineConfig) -> List[ScoredChunk]:
    merged: List[ScoredChunk] = []
    for ch in scored:
        title_like = bool(_TITLE_LIKE.match((ch.content or "").strip())) and ch.size < 40
        if merged and (
            ch.size < cfg.min_chunk_size or ch.quality == "low" or title_like
        ):
            prev = merged[-1]
            if prev.parent_id == ch.parent_id and prev.unit_type not in _PROTECT_TYPES:
                prev.content = prev.content + "\n" + ch.content
                prev.size = len(prev.content)
                prev.score = max(prev.score, ch.score)
                score, dims = _score_chunk(prev, cfg)
                prev.score = score
                prev.dimension_scores = dims
                continue
        merged.append(ch)
    return merged


def _emit_repair_tasks(ch: ScoredChunk, idx: int, dims: dict, cfg: ChunkPipelineConfig) -> List[RepairTask]:
    tasks: List[RepairTask] = []
    # 强制派单
    if _CN_PRONOUNS.search(ch.content or ""):
        tasks.append(
            RepairTask(
                task_type="coref_repair",
                chunk_index=idx,
                detail={"reason": "pronoun", "priority": 1},
            )
        )
    if re.search(r"(…|\.\.\.|：|:)\s*$", (ch.content or "").strip()):
        tasks.append(
            RepairTask(
                task_type="context_inject",
                chunk_index=idx,
                detail={"reason": "truncated", "priority": 2},
            )
        )
    if ch.unit_type in ("table", "table_part") and (
        ("<table" in ch.content.lower() and "</table>" not in ch.content.lower())
        or (ch.content.count("|") >= 2 and "\n" not in ch.content.strip())
    ):
        tasks.append(
            RepairTask(
                task_type="structure_repair",
                chunk_index=idx,
                detail={"reason": "broken_table", "priority": 0},
            )
        )
    if ch.unit_type == "list" and ch.size < cfg.min_chunk_size:
        tasks.append(
            RepairTask(
                task_type="structure_repair",
                chunk_index=idx,
                detail={"reason": "broken_list", "priority": 0},
            )
        )

    # 门控派单
    if ch.score < cfg.quality_repair_threshold:
        if dims.get("entity_richness", 1) < 0.4:
            tasks.append(
                RepairTask(
                    task_type="entity_backfill",
                    chunk_index=idx,
                    detail={"reason": "low_entity", "priority": 3},
                )
            )
        if dims.get("completeness", 1) < 0.6:
            tasks.append(
                RepairTask(
                    task_type="context_inject",
                    chunk_index=idx,
                    detail={"reason": "low_completeness", "priority": 2},
                )
            )
    return tasks


def run_step5_quality(
    chunks: List[ScoredChunk],
    cfg: ChunkPipelineConfig,
    parents: Optional[List[ScoredChunk]] = None,
) -> Tuple[List[ScoredChunk], List[RepairTask], List[ScoredChunk]]:
    """质量评分、过滤、碎片合并、生成修复任务；同步 prune parents。"""
    threshold = cfg.quality_hard_filter
    if cfg.domain == "legal":
        threshold = min(threshold, 0.2)
    elif cfg.domain == "narrative":
        threshold = max(threshold, 0.35)

    scored: List[ScoredChunk] = []
    repair_tasks: List[RepairTask] = []

    for ch in chunks:
        score, dims = _score_chunk(ch, cfg)
        ch.score = score
        ch.dimension_scores = dims
        ch.metadata["rank_weight"] = score
        if score < threshold and ch.unit_type not in _PROTECT_TYPES:
            continue
        if score < cfg.quality_soft_filter:
            ch.quality = "low"
        elif score < cfg.quality_repair_threshold:
            ch.quality = "normal"
        else:
            ch.quality = "high"
        scored.append(ch)

    scored = _merge_fragments(scored, cfg)
    for idx, ch in enumerate(scored):
        repair_tasks.extend(_emit_repair_tasks(ch, idx, ch.dimension_scores, cfg))

    # prune parents
    kept_ids = {
        str(c.metadata.get("chunk_id") or "")
        for c in scored
        if c.metadata.get("chunk_id")
    }
    updated_parents: List[ScoredChunk] = []
    for p in parents or []:
        old_ids = list(p.child_ids or [])
        new_ids = [cid for cid in old_ids if cid in kept_ids]
        if not new_ids and old_ids:
            continue
        p.child_ids = new_ids
        updated_parents.append(p)

    return scored, repair_tasks, updated_parents
