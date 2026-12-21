"""Step3：粒度自适应（按 unit 贪心 + hard_ends，对齐 deepAgents）。"""

from typing import Dict, List, Set, Tuple

from knowledge.rag.application.chunking.models import (
    BoundaryResult,
    ScoredChunk,
    SentenceSpan,
    StructuralUnit,
)
from knowledge.rag.application.chunking.text_utils import keyword_set, split_sentences
from knowledge.rag.config.chunk_pipeline import ChunkPipelineConfig

_ATOMIC_TYPES = frozenset(
    {"heading", "table", "table_part", "list", "formula", "asset", "code", "qa"}
)


def _estimate_density(text: str) -> float:
    tokens = keyword_set(text)
    if not text:
        return 0.0
    unique_ratio = len(tokens) / max(1, len(text) / 4)
    entity_hits = len(
        [t for t in tokens if any(ch.isdigit() for ch in t) or len(t) >= 4]
    )
    entity_ratio = entity_hits / max(1, len(tokens))
    return min(1.0, 0.5 * unique_ratio + 0.5 * entity_ratio)


def _target_for_density(density: float, cfg: ChunkPipelineConfig) -> Dict[str, int]:
    if cfg.domain in ("faq", "code"):
        return {"min": 0, "max": 10**9, "ideal": 10**9}
    if density >= cfg.density_high_threshold:
        return {
            "min": max(cfg.target_min, 80),
            "max": min(cfg.target_max, 320),
            "ideal": min(cfg.target_ideal, 200),
        }
    if density <= cfg.density_low_threshold:
        # 低密度也不允许冲到 1500；贴 target_max，避免 embed 截断
        soft_max = min(cfg.max_chunk_size, max(cfg.target_max, int(cfg.target_ideal * 1.5)))
        return {
            "min": max(cfg.target_min, min(200, cfg.target_ideal)),
            "max": soft_max,
            "ideal": min(cfg.target_ideal * 2, soft_max),
        }
    return {"min": cfg.target_min, "max": cfg.target_max, "ideal": cfg.target_ideal}


def _merge_unit_whole(unit: StructuralUnit, position: int) -> ScoredChunk:
    density = _estimate_density(unit.content)
    return ScoredChunk(
        content=unit.content,
        unit_type=unit.unit_type,
        heading_path=unit.heading_path,
        position=position,
        density=density,
        size=len(unit.content),
        metadata=dict(unit.metadata),
    )


def _in_taboo(cut: int, taboo: List[Tuple[int, int]]) -> bool:
    return any(a <= cut < b for a, b in taboo)


def _find_overflow_cut(
    start: int,
    i: int,
    *,
    weak_a: Set[int],
    weak_b: Set[int],
    taboo: List[Tuple[int, int]],
) -> int:
    for j in range(i, start - 1, -1):
        if _in_taboo(j, taboo):
            continue
        if j in weak_a:
            return j
    for j in range(i, start - 1, -1):
        if _in_taboo(j, taboo):
            continue
        if j in weak_b:
            return j
    return i


def greedy_cut_ranges(
    lengths: List[int],
    *,
    confirmed: Set[int],
    weak_a: Set[int],
    weak_b: Set[int],
    taboo: List[Tuple[int, int]],
    target: Dict[str, int],
) -> Tuple[List[Tuple[int, int]], Set[int]]:
    """局部句索引切分；cut=i 表示在句 i 与 i+1 之间断开。"""
    n = len(lengths)
    if n == 0:
        return [], set()
    if n == 1:
        return [(0, 1)], set()

    ranges: List[Tuple[int, int]] = []
    hard_ends: Set[int] = set()
    start = 0
    while start < n:
        cur = 0
        i = start
        closed = False
        while i < n:
            cur += lengths[i]
            if i >= n - 1:
                ranges.append((start, n))
                start = n
                closed = True
                break
            cut = i
            if _in_taboo(cut, taboo):
                i += 1
                continue
            if cut in confirmed:
                end = i + 1
                ranges.append((start, end))
                hard_ends.add(end)
                start = end
                closed = True
                break
            if cur > target["max"]:
                best = _find_overflow_cut(
                    start, i, weak_a=weak_a, weak_b=weak_b, taboo=taboo
                )
                end = best + 1
                ranges.append((start, end))
                start = end
                closed = True
                break
            if cur >= int(target["ideal"] * 0.85) and cut in weak_a:
                end = i + 1
                ranges.append((start, end))
                start = end
                closed = True
                break
            if cur >= target["ideal"] and cut in weak_b:
                end = i + 1
                ranges.append((start, end))
                start = end
                closed = True
                break
            i += 1
        if not closed and start < n:
            ranges.append((start, n))
            break
    return ranges, hard_ends


def _local_boundary_sets(
    boundaries: BoundaryResult,
    global_indices: List[int],
) -> Tuple[Set[int], Set[int], Set[int], List[Tuple[int, int]]]:
    g2l = {g: i for i, g in enumerate(global_indices)}
    conf = {g2l[c.sentence_index] for c in boundaries.confirmed if c.sentence_index in g2l}
    wa = {g2l[c.sentence_index] for c in boundaries.weak_a if c.sentence_index in g2l}
    wb = {g2l[c.sentence_index] for c in boundaries.weak_b if c.sentence_index in g2l}
    taboo: List[Tuple[int, int]] = []
    for fr in boundaries.forbidden:
        local_idxs = [
            g2l[g]
            for g in range(fr.start, fr.end)
            if g in g2l
        ]
        if local_idxs:
            taboo.append((min(local_idxs), max(local_idxs) + 1))
    return conf, wa, wb, taboo


def run_step3_granularity(
    units: List[StructuralUnit],
    sentences: List[SentenceSpan],
    boundaries: BoundaryResult,
    cfg: ChunkPipelineConfig,
) -> List[ScoredChunk]:
    """约束贪心切分：按 unit，confirmed 产生 hard_ends。"""
    if not units:
        return []

    if cfg.domain == "faq" or any(u.unit_type == "qa" for u in units):
        return [
            _merge_unit_whole(u, idx)
            for idx, u in enumerate(units)
            if u.content.strip()
        ]

    # 按 unit 聚合全局句
    by_unit: Dict[int, List[SentenceSpan]] = {}
    for span in sentences:
        by_unit.setdefault(span.unit_index, []).append(span)

    chunks: List[ScoredChunk] = []
    position = 0
    hard_global_ends: Set[int] = set()

    for u_idx, unit in enumerate(units):
        if not unit.content.strip():
            continue
        if unit.unit_type in _ATOMIC_TYPES:
            chunks.append(_merge_unit_whole(unit, position))
            position += 1
            continue

        spans = by_unit.get(u_idx) or []
        if not spans:
            chunks.append(_merge_unit_whole(unit, position))
            position += 1
            continue

        texts = [s.text for s in spans]
        dens = _estimate_density("".join(texts))
        target = _target_for_density(dens, cfg)
        conf, wa, wb, taboo = _local_boundary_sets(
            boundaries, [s.global_index for s in spans]
        )
        ranges, hard_ends = greedy_cut_ranges(
            [len(t) for t in texts],
            confirmed=conf,
            weak_a=wa,
            weak_b=wb,
            taboo=taboo,
            target=target,
        )
        for le, ri in ranges:
            if le >= ri:
                continue
            if ri in hard_ends:
                hard_global_ends.add(spans[ri - 1].global_index + 1)
            text = "".join(texts[le:ri]).strip()
            if not text:
                continue
            density = _estimate_density(text)
            chunks.append(
                ScoredChunk(
                    content=text,
                    unit_type=unit.unit_type,
                    heading_path=unit.heading_path,
                    position=position,
                    density=density,
                    size=len(text),
                    metadata={
                        **dict(unit.metadata),
                        "target_band": target,
                        "hard_cut": ri in hard_ends,
                    },
                )
            )
            position += 1

    # 过小合并：不可跨越 hard 边界标记的 chunk
    merged: List[ScoredChunk] = []
    for ch in chunks:
        if (
            merged
            and ch.size < cfg.min_chunk_size
            and not ch.metadata.get("hard_cut")
            and not merged[-1].metadata.get("hard_cut")
            and ch.unit_type not in _ATOMIC_TYPES
            and merged[-1].unit_type not in _ATOMIC_TYPES
            and (ch.heading_path or "") == (merged[-1].heading_path or "")
        ):
            prev = merged[-1]
            prev.content = prev.content + "\n" + ch.content
            prev.size = len(prev.content)
            prev.density = _estimate_density(prev.content)
            continue
        if (
            merged
            and merged[-1].size < cfg.min_chunk_size
            and not merged[-1].metadata.get("hard_cut")
            and ch.unit_type not in _ATOMIC_TYPES
            and merged[-1].unit_type not in _ATOMIC_TYPES
            and (ch.heading_path or "") == (merged[-1].heading_path or "")
        ):
            prev = merged[-1]
            prev.content = prev.content + "\n" + ch.content
            prev.size = len(prev.content)
            prev.density = _estimate_density(prev.content)
            continue
        merged.append(ch)

    # 过大：用 weak 点二次切（不跨 hard）
    final: List[ScoredChunk] = []
    for ch in merged:
        if ch.size <= cfg.max_chunk_size or ch.unit_type in _ATOMIC_TYPES:
            final.append(ch)
            continue
        sents = split_sentences(ch.content)
        if len(sents) <= 1:
            final.append(ch)
            continue
        sub_buf: List[str] = []
        sub_size = 0
        for sent in sents:
            if sub_buf and sub_size + len(sent) > cfg.max_chunk_size:
                final.append(
                    ScoredChunk(
                        content="".join(sub_buf),
                        unit_type=ch.unit_type,
                        heading_path=ch.heading_path,
                        position=ch.position,
                        density=_estimate_density("".join(sub_buf)),
                        size=sub_size,
                        metadata=dict(ch.metadata),
                    )
                )
                sub_buf = [sent]
                sub_size = len(sent)
            else:
                sub_buf.append(sent)
                sub_size += len(sent)
        if sub_buf:
            final.append(
                ScoredChunk(
                    content="".join(sub_buf),
                    unit_type=ch.unit_type,
                    heading_path=ch.heading_path,
                    position=ch.position,
                    density=_estimate_density("".join(sub_buf)),
                    size=sub_size,
                    metadata=dict(ch.metadata),
                )
            )

    for i, ch in enumerate(final):
        ch.position = i
    return final
