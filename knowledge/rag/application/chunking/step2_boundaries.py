"""Step2：按 unit 做语义边界检测（对齐 deepAgents）。"""

from typing import Callable, List, Optional, Set

from knowledge.rag.application.chunking.models import (
    BoundaryResult,
    CutPoint,
    ForbiddenRange,
    SentenceSpan,
    StructuralUnit,
)
from knowledge.rag.application.chunking.text_utils import (
    _CN_PRONOUNS,
    _DEFINITION,
    _EXAMPLE,
    cosine_similarity,
    jaccard,
    keyword_set,
    split_sentences,
)
from knowledge.rag.config.chunk_pipeline import ChunkPipelineConfig

_ATOMIC_TYPES = frozenset(
    {"heading", "table", "table_part", "list", "formula", "asset", "code", "qa"}
)


def _topic_tiling_cuts(
    texts: List[str],
    window: int,
    threshold: float,
) -> Set[int]:
    if len(texts) < 3:
        return set()
    keyword_sets = [keyword_set(t) for t in texts]
    cuts: Set[int] = set()
    for i in range(1, len(texts)):
        left_start = max(0, i - window)
        right_end = min(len(texts), i + window)
        left: Set[str] = set()
        right: Set[str] = set()
        for j in range(left_start, i):
            left |= keyword_sets[j]
        for j in range(i, right_end):
            right |= keyword_sets[j]
        if jaccard(left, right) < threshold:
            cuts.add(i)
    return cuts


def _embedding_tiling_cuts(
    texts: List[str],
    embed_fn: Callable[[List[str]], List[List[float]]],
    drop_threshold: float,
) -> Set[int]:
    if len(texts) < 3:
        return set()
    vectors = embed_fn(texts)
    if len(vectors) != len(texts):
        return set()
    sims = [
        cosine_similarity(vectors[i], vectors[i + 1])
        for i in range(len(vectors) - 1)
    ]
    cuts: Set[int] = set()
    for i in range(1, len(sims) - 1):
        left, cur, right = sims[i - 1], sims[i], sims[i + 1]
        if cur < left and cur < right and (left - cur) >= drop_threshold:
            cuts.add(i + 1)
    return cuts


def _detect_forbidden_local(texts: List[str]) -> List[ForbiddenRange]:
    forbidden: List[ForbiddenRange] = []
    n = len(texts)
    if n == 0:
        return forbidden

    # 连续列表行
    i = 0
    while i < n:
        if texts[i].lstrip().startswith(("-", "*", "•")) or (
            len(texts[i]) > 2 and texts[i][0].isdigit() and texts[i][1] in ".)、"
        ):
            j = i + 1
            while j < n and (
                texts[j].lstrip().startswith(("-", "*", "•"))
                or (
                    len(texts[j]) > 2
                    and texts[j][0].isdigit()
                    and texts[j][1] in ".)、"
                )
            ):
                j += 1
            if j - i >= 2:
                forbidden.append(
                    ForbiddenRange(start=i, end=j, forbidden_type="list_block")
                )
            i = j
            continue
        i += 1

    for i, text in enumerate(texts):
        if _CN_PRONOUNS.search(text) and i > 0:
            forbidden.append(
                ForbiddenRange(start=i - 1, end=i + 1, forbidden_type="reference")
            )
        if _EXAMPLE.search(text):
            forbidden.append(
                ForbiddenRange(start=i, end=min(n, i + 3), forbidden_type="example")
            )
        if _DEFINITION.search(text):
            forbidden.append(
                ForbiddenRange(start=i, end=i + 1, forbidden_type="definition")
            )

    depth = 0
    open_idx = 0
    for i, text in enumerate(texts):
        depth += text.count("(") + text.count("（")
        depth -= text.count(")") + text.count("）")
        if depth > 0 and open_idx == 0:
            open_idx = i
        if depth <= 0 and open_idx < i:
            forbidden.append(
                ForbiddenRange(start=open_idx, end=i + 1, forbidden_type="structure")
            )
            open_idx = 0
            depth = 0
    return forbidden


def _in_forbidden(index: int, forbidden: List[ForbiddenRange]) -> bool:
    return any(fr.start <= index < fr.end for fr in forbidden)


def _filter_cuts(
    cuts: Set[int],
    confidence: str,
    forbidden: List[ForbiddenRange],
    *,
    offset: int = 0,
) -> List[CutPoint]:
    out: List[CutPoint] = []
    for idx in sorted(cuts):
        global_idx = idx + offset
        if _in_forbidden(idx, forbidden):
            if confidence == "confirmed":
                out.append(
                    CutPoint(
                        sentence_index=global_idx,
                        confidence="weak_A",
                        reason="forbidden_downgrade",
                    )
                )
            continue
        out.append(
            CutPoint(
                sentence_index=global_idx,
                confidence=confidence,
                reason="boundary",
            )
        )
    return out


def _analyze_unit(
    unit: StructuralUnit,
    *,
    global_offset: int,
    cfg: ChunkPipelineConfig,
    embed_fn: Optional[Callable[[List[str]], List[List[float]]]],
    mode: str,
) -> BoundaryResult:
    if unit.unit_type in _ATOMIC_TYPES:
        return BoundaryResult()

    texts = split_sentences(unit.content)
    if len(texts) < max(3, getattr(cfg, "min_boundary_sentences", 3)):
        return BoundaryResult()
    if sum(len(t) for t in texts) < getattr(cfg, "min_boundary_chars", 120):
        return BoundaryResult()

    cuts_b: Set[int] = set()
    cuts_a: Set[int] = set()
    if mode in ("hybrid", "b_only"):
        cuts_b = _topic_tiling_cuts(
            texts,
            window=max(1, cfg.topic_tiling_window),
            threshold=cfg.topic_tiling_threshold,
        )
    if mode in ("hybrid", "a_only") and cfg.use_embedding_boundary and embed_fn is not None:
        try:
            cuts_a = _embedding_tiling_cuts(
                texts, embed_fn=embed_fn, drop_threshold=cfg.embedding_drop_threshold
            )
        except Exception:
            cuts_a = set()

    forbidden_local = _detect_forbidden_local(texts)
    forbidden = [
        ForbiddenRange(
            start=fr.start + global_offset,
            end=fr.end + global_offset,
            forbidden_type=fr.forbidden_type,
        )
        for fr in forbidden_local
    ]

    if mode == "a_only":
        confirmed_idx: Set[int] = set()
        weak_a_idx = cuts_a
        weak_b_idx: Set[int] = set()
    elif mode == "b_only":
        confirmed_idx = set()
        weak_a_idx = set()
        weak_b_idx = cuts_b
    else:
        confirmed_idx = cuts_a & cuts_b
        weak_a_idx = cuts_a - cuts_b
        weak_b_idx = cuts_b - cuts_a

    return BoundaryResult(
        confirmed=_filter_cuts(
            confirmed_idx, "confirmed", forbidden_local, offset=global_offset
        ),
        weak_a=_filter_cuts(weak_a_idx, "weak_A", forbidden_local, offset=global_offset),
        weak_b=_filter_cuts(weak_b_idx, "weak_B", forbidden_local, offset=global_offset),
        forbidden=forbidden,
    )


def run_step2_boundaries(
    units: List[StructuralUnit],
    sentences: List[SentenceSpan],
    cfg: ChunkPipelineConfig,
    embed_fn: Optional[Callable[[List[str]], List[List[float]]]] = None,
) -> BoundaryResult:
    """按 unit 独立检测边界，映射到全局句索引。"""
    mode = str(getattr(cfg, "step2_mode", "hybrid") or "hybrid").lower()
    if mode not in ("hybrid", "a_only", "b_only"):
        mode = "hybrid"

    # FAQ / 全原子：不做边界分析
    if cfg.domain == "faq" or all(u.unit_type in ("qa", "code") for u in units):
        return BoundaryResult()

    confirmed: List[CutPoint] = []
    weak_a: List[CutPoint] = []
    weak_b: List[CutPoint] = []
    forbidden: List[ForbiddenRange] = []

    # 原子单元内部：全局句禁止切
    for i in range(len(sentences) - 1):
        if sentences[i].unit_index == sentences[i + 1].unit_index:
            u = units[sentences[i].unit_index]
            if u.unit_type in _ATOMIC_TYPES:
                forbidden.append(
                    ForbiddenRange(start=i, end=i + 1, forbidden_type="structure")
                )

    # 按 unit 聚合全局 offset
    unit_offsets: dict[int, int] = {}
    for span in sentences:
        unit_offsets.setdefault(span.unit_index, span.global_index)

    for u_idx, unit in enumerate(units):
        offset = unit_offsets.get(u_idx)
        if offset is None:
            continue
        part = _analyze_unit(
            unit,
            global_offset=offset,
            cfg=cfg,
            embed_fn=embed_fn,
            mode=mode,
        )
        confirmed.extend(part.confirmed)
        weak_a.extend(part.weak_a)
        weak_b.extend(part.weak_b)
        forbidden.extend(part.forbidden)

    return BoundaryResult(
        confirmed=confirmed,
        weak_a=weak_a,
        weak_b=weak_b,
        forbidden=forbidden,
    )
