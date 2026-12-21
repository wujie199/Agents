# -*- coding: utf-8 -*-
"""Native PDF 短路径（实验性，默认关闭）：跳过 Layout，仅文本层建 region。

正式 native 策略见 pipeline：Layout + 文本层填字 + 局部 OCR，仅跳过预处理。
启用：PipelineConfig.enable_native_fastpath=True 或 CLI --native-fastpath。
"""
from __future__ import annotations

import re
import statistics
import time
from pathlib import Path
from typing import Any

from knowledge.ocr.text_layer import TextSpan, extract_spans_image_coords, join_spans_in_reading_order

_CHAPTER = re.compile(r"^第[一二三四五六七八九十百千零〇\d]+[章节篇部]")
_NUM_DOT = re.compile(r"^(\d+(?:\.\d+)*)[\s、.．]")


def _block_text_and_size(block: dict[str, Any]) -> tuple[str, float]:
    """聚合成块文本，并估计字号（取 span 最大字号）。"""
    sizes: list[float] = []
    lines_out: list[str] = []
    for line in block.get("lines") or []:
        parts: list[str] = []
        for sp in line.get("spans") or []:
            t = sp.get("text") or ""
            if not t:
                continue
            parts.append(t)
            try:
                sizes.append(float(sp.get("size") or 0.0))
            except (TypeError, ValueError):
                pass
        if parts:
            lines_out.append("".join(parts).strip())
    text = "\n".join(x for x in lines_out if x)
    size = max(sizes) if sizes else 0.0
    return text, size


def _guess_label(
    text: str,
    size: float,
    median_size: float,
    *,
    is_first: bool,
) -> str:
    t = (text or "").strip()
    if not t:
        return "text"
    short = len(t) <= 80 and "\n" not in t
    large = median_size > 0 and size >= max(median_size * 1.35, median_size + 1.5)
    if short and (_CHAPTER.match(t) or _NUM_DOT.match(t)):
        return "paragraph_title"
    if short and large and is_first and size >= median_size * 1.5:
        return "doc_title"
    if short and large:
        return "paragraph_title"
    if short and is_first and len(t) <= 40 and not t.endswith(("。", "！", "？", ".", "!", "?")):
        return "doc_title"
    return "text"


def _regions_from_raw(
    raw_blocks: list[tuple[str, float, list[float]]],
) -> list[dict[str, Any]]:
    if not raw_blocks:
        return []
    sizes = [s for _, s, _ in raw_blocks if s > 0]
    median_size = float(statistics.median(sizes)) if sizes else 11.0
    ordered = sorted(
        raw_blocks,
        key=lambda item: ((item[2][1] + item[2][3]) / 2.0, item[2][0]),
    )
    regions: list[dict[str, Any]] = []
    for bi, (text, size, coord) in enumerate(ordered):
        label = _guess_label(text, size, median_size, is_first=(bi == 0))
        regions.append(
            {
                "box_index": bi,
                "order": bi,
                "label": label,
                "cls_id": None,
                "layout_score": 1.0,
                "coordinate": coord,
                "text": text,
                "rec_score": None,
                "text_source": "text_layer",
                "font_size": round(size, 2) if size else None,
            }
        )
    return regions


def _extract_pymupdf_regions(
    pdf_path: Path,
    page_index: int,
    *,
    dpi: int,
) -> list[dict[str, Any]] | None:
    try:
        import fitz
    except ImportError:
        return None

    doc = fitz.open(str(pdf_path))
    try:
        if page_index < 0 or page_index >= len(doc):
            return []
        page = doc[page_index]
        scale = dpi / 72.0
        data = page.get_text("dict") or {}
        raw_blocks: list[tuple[str, float, list[float]]] = []
        for block in data.get("blocks") or []:
            if block.get("type", 0) != 0:
                continue
            text, size = _block_text_and_size(block)
            if not text.strip():
                continue
            bbox = block.get("bbox")
            if not bbox or len(bbox) < 4:
                continue
            x0, y0, x1, y1 = bbox[:4]
            coord = [x0 * scale, y0 * scale, x1 * scale, y1 * scale]
            raw_blocks.append((text.strip(), size, coord))
        return _regions_from_raw(raw_blocks)
    finally:
        doc.close()


def _cluster_spans_to_blocks(
    spans: list[TextSpan],
    *,
    gap_factor: float = 1.8,
) -> list[tuple[str, float, list[float]]]:
    """无字号信息时，按行距把 span 聚成段落块。"""
    if not spans:
        return []
    items = sorted(spans, key=lambda s: ((s.bbox[1] + s.bbox[3]) / 2.0, s.bbox[0]))
    heights = [max(1.0, s.bbox[3] - s.bbox[1]) for s in items]
    med_h = float(statistics.median(heights)) if heights else 12.0
    gap_tol = med_h * gap_factor

    clusters: list[list[TextSpan]] = [[items[0]]]
    for sp in items[1:]:
        prev = clusters[-1][-1]
        prev_cy = (prev.bbox[1] + prev.bbox[3]) / 2.0
        cy = (sp.bbox[1] + sp.bbox[3]) / 2.0
        if cy - prev_cy > gap_tol:
            clusters.append([sp])
        else:
            clusters[-1].append(sp)

    raw: list[tuple[str, float, list[float]]] = []
    for group in clusters:
        text = join_spans_in_reading_order(group)
        if not text.strip():
            continue
        xs0 = [s.bbox[0] for s in group]
        ys0 = [s.bbox[1] for s in group]
        xs1 = [s.bbox[2] for s in group]
        ys1 = [s.bbox[3] for s in group]
        coord = [min(xs0), min(ys0), max(xs1), max(ys1)]
        raw.append((text.strip(), 0.0, coord))
    return raw


def _extract_pypdfium2_regions(
    pdf_path: Path,
    page_index: int,
    *,
    dpi: int,
) -> list[dict[str, Any]]:
    spans = extract_spans_image_coords(pdf_path, page_index, dpi=dpi)
    return _regions_from_raw(_cluster_spans_to_blocks(spans))


def extract_native_regions(
    pdf_path: Path,
    page_index: int,
    *,
    dpi: int = 72,
) -> list[dict[str, Any]] | None:
    """
    从 PDF 文本层提取块级 region。
    优先 PyMuPDF（有字号）；否则 pypdfium2 按行距聚块。
    抽取异常返回 None。
    """
    try:
        regions = _extract_pymupdf_regions(pdf_path, page_index, dpi=dpi)
        if regions is not None:
            return regions
        return _extract_pypdfium2_regions(pdf_path, page_index, dpi=dpi)
    except Exception:
        return None


def process_native_page(
    *,
    pdf_path: Path,
    page_index: int,
    dpi: int = 72,
    page_signals: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """
    Native 短路径整页结果。成功则返回可直接 QC 的 page dict；
    无文本块或抽取失败返回 None。
    """
    t0 = time.perf_counter()
    print(f"\nNative 短路径: page_{page_index:04d} (跳过渲图/Layout)")
    regions = extract_native_regions(pdf_path, page_index, dpi=dpi)
    if regions is None:
        print("  文本层不可用，回退视觉链")
        return None
    if not regions:
        print("  无文本块，回退视觉链")
        return None

    titles = sum(1 for r in regions if r["label"] in ("doc_title", "paragraph_title"))
    chars = sum(len(r.get("text") or "") for r in regions)
    elapsed = time.perf_counter() - t0
    print(
        f"  块={len(regions)} 标题块={titles} 字符≈{chars} 耗时={elapsed:.2f}s"
    )

    out: dict[str, Any] = {
        "page_index": page_index,
        "image": None,
        "regions": regions,
        "page_type": "native",
        "processing_path": "native_fastpath",
        "source_image": None,
        "processed_image": None,
        "attempt": 0,
        "preprocess": {
            "orientation_angle": None,
            "orientation_applied": False,
            "unwarp_applied": False,
            "skipped": True,
            "effective_mode": "off",
        },
    }
    if page_signals:
        out["page_signals"] = page_signals
    return out
