# -*- coding: utf-8 -*-
"""文档结构：标题路径 (heading_path) 与跨页块合并。"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

from knowledge.ocr.labels import (
    ASSET_LABELS,
    BLACKLIST_MARKDOWN_LABELS,
    TABLE_LABEL,
)

DOC_TITLE_LABEL = "doc_title"
PARAGRAPH_TITLE_LABEL = "paragraph_title"

TITLE_LABELS = frozenset({DOC_TITLE_LABEL, PARAGRAPH_TITLE_LABEL})

# 可作为跨页合并候选的正文类标签
MERGEABLE_TEXT_LABELS = frozenset({"text", "list", "aside_text", "content", "abstract", "reference"})

_SENTENCE_END = re.compile(r"[。！？!?；;…」』）)\]]\s*$")
_CHAPTER = re.compile(r"^第[一二三四五六七八九十百千零〇\d]+[章节篇部]")
_NUM_DOT = re.compile(r"^(\d+(?:\.\d+)*)[\s、.．]")


def _region_text(region: dict[str, Any]) -> str:
    content = region.get("content") or {}
    ctype = content.get("type")
    if ctype == "table":
        return (content.get("html") or region.get("text") or "").strip()
    if ctype == "formula":
        return (content.get("latex") or region.get("text") or "").strip()
    return (content.get("text") or region.get("text") or "").strip()


def _region_sort_key(region: dict[str, Any]) -> tuple:
    order = region.get("order")
    coord = region.get("coordinate") or [0, 0, 0, 0]
    if order is None:
        return (1, coord[1] if len(coord) > 1 else 0, coord[0] if coord else 0)
    return (0, order)


def estimate_title_level(label: str, text: str) -> int:
    """估计标题层级：0=文档总标题，1=章，2=节，3=小节…"""
    t = (text or "").strip()
    if label == DOC_TITLE_LABEL:
        return 0
    if _CHAPTER.match(t):
        return 1
    m = _NUM_DOT.match(t)
    if m:
        depth = m.group(1).count(".") + 1
        return min(max(depth, 1), 4)
    if label == PARAGRAPH_TITLE_LABEL:
        return 2
    return 2


def flatten_page_regions(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按页顺序展开 region，附加 page_index，跳过空白与拉黑标签。"""
    flat: list[dict[str, Any]] = []
    for page in pages:
        page_index = int(page.get("page_index") or 0)
        regions = sorted(page.get("regions") or [], key=_region_sort_key)
        for ri, region in enumerate(regions):
            label = region.get("label", "")
            if label in BLACKLIST_MARKDOWN_LABELS:
                continue
            if label in ASSET_LABELS and not _region_text(region):
                continue
            item = dict(region)
            item["page_index"] = page_index
            item["region_index_in_page"] = ri
            item["_block_id"] = f"p{page_index:04d}_r{ri:04d}"
            flat.append(item)
    return flat


def assign_heading_paths(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """为每个块写入 heading_path / heading_stack / title_level。"""
    stack: list[tuple[int, str]] = []  # (level, title)
    out: list[dict[str, Any]] = []

    for block in blocks:
        b = dict(block)
        label = b.get("label", "")
        text = _region_text(b)

        if label in TITLE_LABELS and text:
            level = estimate_title_level(label, text)
            title = re.sub(r"\s+", " ", text)[:120]
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            b["title_level"] = level
            b["is_heading"] = True
            path = " > ".join(t for _, t in stack)
            b["heading_path"] = path
            b["heading_stack"] = [t for _, t in stack]
        else:
            b["is_heading"] = False
            b["title_level"] = None
            if stack:
                b["heading_path"] = " > ".join(t for _, t in stack)
                b["heading_stack"] = [t for _, t in stack]
            else:
                b["heading_path"] = ""
                b["heading_stack"] = []
            # 正文也挂上当前路径，便于 RAG metadata
        out.append(b)
    return out


def build_outline(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """从带 heading 的块生成目录树扁平列表。"""
    outline: list[dict[str, Any]] = []
    for b in blocks:
        if not b.get("is_heading"):
            continue
        outline.append(
            {
                "level": b.get("title_level"),
                "title": _region_text(b)[:120],
                "heading_path": b.get("heading_path") or "",
                "page_index": b.get("page_index"),
                "block_id": b.get("_block_id") or b.get("block_id"),
            }
        )
    return outline


def _x_overlap_ratio(a: dict[str, Any], b: dict[str, Any]) -> float:
    ca = a.get("coordinate") or [0, 0, 0, 0]
    cb = b.get("coordinate") or [0, 0, 0, 0]
    if len(ca) < 4 or len(cb) < 4:
        return 0.0
    ax0, ax1 = float(ca[0]), float(ca[2])
    bx0, bx1 = float(cb[0]), float(cb[2])
    inter = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    union = max(ax1, bx1) - min(ax0, bx0)
    return (inter / union) if union > 1e-6 else 0.0


def _text_sim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a[:200], b[:200]).ratio()


def _should_merge_text(prev: dict[str, Any], nxt: dict[str, Any]) -> bool:
    if prev.get("label") not in MERGEABLE_TEXT_LABELS:
        return False
    if nxt.get("label") not in MERGEABLE_TEXT_LABELS:
        return False
    if prev.get("is_heading") or nxt.get("is_heading"):
        return False
    # 不允许跨不同标题路径合并（已挂 path 时）
    hp = prev.get("heading_path") or ""
    hn = nxt.get("heading_path") or ""
    if hp and hn and hp != hn:
        return False

    pt = _region_text(prev)
    nt = _region_text(nxt)
    if not pt or not nt:
        return False

    # 对齐：同栏近似
    if _x_overlap_ratio(prev, nxt) < 0.35:
        return False

    incomplete = not bool(_SENTENCE_END.search(pt))
    next_lower = nt[:1].islower() if nt else False
    # 中文常见：下一页以连接词/逗号续写
    next_continue = bool(re.match(r"^[，、；：:]", nt)) or next_lower

    if incomplete or next_continue:
        return True
    # 页末很短且与下段相似则不合并（更像独立段）
    if len(pt) < 20 and len(nt) < 20:
        return False
    return incomplete


def _should_merge_table(prev: dict[str, Any], nxt: dict[str, Any]) -> bool:
    if prev.get("label") != TABLE_LABEL or nxt.get("label") != TABLE_LABEL:
        return False
    if (prev.get("heading_path") or "") != (nxt.get("heading_path") or ""):
        # 允许都空
        if prev.get("heading_path") or nxt.get("heading_path"):
            return False
    if _x_overlap_ratio(prev, nxt) < 0.4:
        return False
    pt = _region_text(prev).lower()
    nt = _region_text(nxt).lower()
    if "<table" not in pt or "<table" not in nt:
        return False
    # 表头行相似度（粗糙：取前 200 字符）
    if _text_sim(pt[:300], nt[:300]) >= 0.55:
        return True
    # 上一表无完整收尾常见、下一表无 thead 也可合并
    return True


def _merge_two(prev: dict[str, Any], nxt: dict[str, Any]) -> dict[str, Any]:
    merged = dict(prev)
    pt = _region_text(prev)
    nt = _region_text(nxt)
    label = prev.get("label")

    pages = sorted(
        {
            int(prev.get("page_index") or 0),
            int(nxt.get("page_index") or 0),
            *list(prev.get("page_indices") or []),
            *list(nxt.get("page_indices") or []),
        }
    )
    merged["page_indices"] = pages
    merged["page_index"] = pages[0]
    merged["merged_from"] = [
        *(prev.get("merged_from") or [prev.get("_block_id")]),
        *(nxt.get("merged_from") or [nxt.get("_block_id")]),
    ]
    merged["cross_page"] = True

    if label == TABLE_LABEL:
        # 拼接 HTML：去掉下一表开头的 <table>…第一行 thead 若高度相似则跳过重复表头
        html_a = pt
        html_b = nt
        # 简单拼接
        if html_a.rstrip().endswith("</table>") and html_b.lstrip().lower().startswith("<table"):
            body_b = re.sub(r"(?is)^\s*<table[^>]*>", "", html_b)
            body_b = re.sub(r"(?is)</table>\s*$", "", body_b)
            # 去掉 b 的重复 thead
            thead_b = re.search(r"(?is)<thead>.*?</thead>", body_b)
            thead_a = re.search(r"(?is)<thead>.*?</thead>", html_a)
            if thead_a and thead_b and _text_sim(thead_a.group(0), thead_b.group(0)) > 0.7:
                body_b = body_b.replace(thead_b.group(0), "", 1)
            combined = re.sub(r"(?is)</table>\s*$", "", html_a) + body_b + "</table>"
        else:
            combined = html_a + "\n" + html_b
        merged["text"] = combined
        tr = dict(prev.get("table_result") or {})
        tr["pred_html"] = combined
        merged["table_result"] = tr
        content = dict(merged.get("content") or {})
        content["type"] = "table"
        content["html"] = combined
        merged["content"] = content
    else:
        sep = "" if (pt and nt and not pt[-1].isspace() and not nt[0].isspace()) else " "
        # 中文续页通常直接粘
        if re.search(r"[\u4e00-\u9fff]$", pt) and re.search(r"^[\u4e00-\u9fff]", nt):
            sep = ""
        combined = pt + sep + nt
        merged["text"] = combined
        content = dict(merged.get("content") or {})
        content["type"] = "text"
        content["text"] = combined
        if prev.get("text_source") == "text_layer" and nxt.get("text_source") == "text_layer":
            content["text_source"] = "text_layer"
            merged["text_source"] = "text_layer"
        merged["content"] = content

    # 坐标包络
    ca = prev.get("coordinate") or []
    cb = nxt.get("coordinate") or []
    if len(ca) >= 4 and len(cb) >= 4:
        merged["coordinate"] = [
            min(float(ca[0]), float(cb[0])),
            min(float(ca[1]), float(cb[1])),
            max(float(ca[2]), float(cb[2])),
            max(float(ca[3]), float(cb[3])),
        ]
    return merged


def merge_cross_page_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    仅合并「页末块 ↔ 下页首块」的可续写正文/表格。
    输入应已含 heading_path。
    """
    if len(blocks) < 2:
        return list(blocks)

    first_of_page: dict[int, int] = {}
    for idx, b in enumerate(blocks):
        pi = int(b.get("page_index") or 0)
        if pi not in first_of_page:
            first_of_page[pi] = idx

    result: list[dict[str, Any]] = []
    i = 0
    while i < len(blocks):
        cur = dict(blocks[i])
        while i + 1 < len(blocks):
            nxt = blocks[i + 1]
            pages_cur = list(cur.get("page_indices") or [int(cur.get("page_index") or 0)])
            last_page = max(int(x) for x in pages_cur)
            p1 = int(nxt.get("page_index") or 0)
            if p1 != last_page + 1:
                break
            # 必须是下页的第一个内容块，避免把下页后续段落吞进来
            if first_of_page.get(p1) != i + 1:
                break
            if _should_merge_table(cur, nxt) or _should_merge_text(cur, nxt):
                cur = _merge_two(cur, nxt)
                i += 1
                continue
            break
        result.append(cur)
        i += 1

    for idx, b in enumerate(result):
        base_id = b.get("_block_id") or f"block_{idx:04d}"
        b["block_id"] = f"merged_{idx:04d}" if b.get("cross_page") else base_id
        b.pop("_block_id", None)
    return result


def enrich_document_structure(pages: list[dict[str, Any]]) -> dict[str, Any]:
    """
    对 normalize 后的 pages 做：
    1) 扁平化
    2) heading_path
    3) 跨页合并
    4) 回写 region.heading_path（未合并的仍按页）
    """
    flat = flatten_page_regions(pages)
    with_paths = assign_heading_paths(flat)
    # 回写到原 pages.regions
    by_page: dict[int, list[dict[str, Any]]] = {}
    for b in with_paths:
        by_page.setdefault(int(b.get("page_index") or 0), []).append(b)

    enriched_pages: list[dict[str, Any]] = []
    for page in pages:
        p = dict(page)
        pi = int(p.get("page_index") or 0)
        # 优先 box_index；缺失时退化为 order / 文本 匹配
        enriched_regs = by_page.get(pi, [])
        by_box = {
            r.get("box_index"): r
            for r in enriched_regs
            if r.get("box_index") is not None
        }
        by_order = {r.get("order"): r for r in enriched_regs if r.get("order") is not None}
        new_regions = []
        for r in p.get("regions") or []:
            rr = dict(r)
            hit = None
            if rr.get("box_index") is not None:
                hit = by_box.get(rr.get("box_index"))
            if hit is None and rr.get("order") is not None:
                hit = by_order.get(rr.get("order"))
            if hit:
                rr["heading_path"] = hit.get("heading_path") or ""
                rr["heading_stack"] = hit.get("heading_stack") or []
                rr["is_heading"] = bool(hit.get("is_heading"))
                rr["title_level"] = hit.get("title_level")
            new_regions.append(rr)
        p["regions"] = new_regions
        enriched_pages.append(p)

    merged_blocks = merge_cross_page_blocks(with_paths)
    # 合并后可能改变 heading 边界，再刷一次 path（可选；合并块沿用首块 path）
    outline = build_outline(with_paths)

    return {
        "pages": enriched_pages,
        "blocks": merged_blocks,
        "outline": outline,
        "structure_stats": {
            "raw_blocks": len(with_paths),
            "merged_blocks": len(merged_blocks),
            "cross_page_merges": sum(1 for b in merged_blocks if b.get("cross_page")),
            "outline_nodes": len(outline),
        },
    }
