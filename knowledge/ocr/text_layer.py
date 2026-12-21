# -*- coding: utf-8 -*-
"""原生 PDF 文本层：抽取带 bbox 的 span，并匹配到版面块。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


@dataclass
class TextSpan:
    text: str
    bbox: tuple[float, float, float, float]  # x0,y0,x1,y1 图像坐标系（左上原点）
    page_index: int = 0

    @property
    def center(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.bbox
        return ((x0 + x1) / 2.0, (y0 + y1) / 2.0)


def _point_in_box(cx: float, cy: float, box: Sequence[float], *, pad: float = 2.0) -> bool:
    if len(box) < 4:
        return False
    x0, y0, x1, y1 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    return (x0 - pad) <= cx <= (x1 + pad) and (y0 - pad) <= cy <= (y1 + pad)


def extract_spans_image_coords(
    pdf_path: Path,
    page_index: int,
    *,
    dpi: int,
) -> list[TextSpan]:
    """抽取文本层 span，坐标转换到与 dpi 渲染图一致的像素坐标系。"""
    spans = _extract_pymupdf(pdf_path, page_index, dpi=dpi)
    if spans is not None:
        return spans
    return _extract_pypdfium2(pdf_path, page_index, dpi=dpi)


def _extract_pymupdf(pdf_path: Path, page_index: int, *, dpi: int) -> list[TextSpan] | None:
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
        spans: list[TextSpan] = []
        data = page.get_text("dict") or {}
        for block in data.get("blocks") or []:
            if block.get("type", 0) != 0:
                continue
            for line in block.get("lines") or []:
                for sp in line.get("spans") or []:
                    text = sp.get("text") or ""
                    if not text.strip():
                        continue
                    bbox = sp.get("bbox")
                    if not bbox or len(bbox) < 4:
                        continue
                    x0, y0, x1, y1 = bbox[:4]
                    spans.append(
                        TextSpan(
                            text=text,
                            bbox=(x0 * scale, y0 * scale, x1 * scale, y1 * scale),
                            page_index=page_index,
                        )
                    )
        return spans
    finally:
        doc.close()


def _extract_pypdfium2(pdf_path: Path, page_index: int, *, dpi: int) -> list[TextSpan]:
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(pdf_path))
    page = doc[page_index]
    page_h = float(page.get_height())
    scale = dpi / 72.0
    textpage = page.get_textpage()
    n = textpage.count_chars()
    spans: list[TextSpan] = []
    buf: list[str] = []
    box_acc: list[tuple[float, float, float, float]] = []

    def flush() -> None:
        nonlocal buf, box_acc
        if not buf:
            box_acc = []
            return
        text = "".join(buf)
        xs0 = [b[0] for b in box_acc]
        ys0 = [b[1] for b in box_acc]
        xs1 = [b[2] for b in box_acc]
        ys1 = [b[3] for b in box_acc]
        spans.append(
            TextSpan(
                text=text,
                bbox=(min(xs0), min(ys0), max(xs1), max(ys1)),
                page_index=page_index,
            )
        )
        buf = []
        box_acc = []

    for i in range(n):
        ch = textpage.get_text_range(i, 1)
        if ch is None:
            continue
        try:
            left, bottom, right, top = textpage.get_charbox(i)
        except Exception:
            continue
        x0 = float(left) * scale
        x1 = float(right) * scale
        y0 = (page_h - float(top)) * scale
        y1 = (page_h - float(bottom)) * scale
        if ch.isspace():
            flush()
            continue
        buf.append(ch)
        box_acc.append((x0, y0, x1, y1))
    flush()
    return spans


def join_spans_in_reading_order(
    spans: list[TextSpan],
    *,
    line_y_tol: float = 8.0,
) -> str:
    if not spans:
        return ""
    items = sorted(spans, key=lambda s: ((s.bbox[1] + s.bbox[3]) / 2.0, s.bbox[0]))
    lines: list[list[TextSpan]] = []
    for sp in items:
        cy = (sp.bbox[1] + sp.bbox[3]) / 2.0
        if not lines:
            lines.append([sp])
            continue
        last = lines[-1]
        last_cy = (last[0].bbox[1] + last[0].bbox[3]) / 2.0
        if abs(cy - last_cy) <= line_y_tol:
            last.append(sp)
        else:
            lines.append([sp])

    out_lines: list[str] = []
    for line in lines:
        line.sort(key=lambda s: s.bbox[0])
        parts: list[str] = []
        for sp in line:
            t = sp.text
            if not parts:
                parts.append(t)
                continue
            prev = parts[-1]
            if prev and t and (
                (prev[-1].isascii() and prev[-1].isalnum())
                and (t[0].isascii() and t[0].isalnum())
            ):
                parts.append(" ")
            parts.append(t)
        out_lines.append("".join(parts).strip())
    return "\n".join(x for x in out_lines if x)


def fill_text_for_box(
    spans: list[TextSpan],
    coordinate: Sequence[float] | None,
    *,
    line_y_tol: float = 8.0,
) -> str:
    if not coordinate or len(coordinate) < 4:
        return ""
    hit = [s for s in spans if _point_in_box(*s.center, coordinate)]
    return join_spans_in_reading_order(hit, line_y_tol=line_y_tol)


def apply_text_layer_to_regions(
    regions: list[dict[str, Any]],
    spans: list[TextSpan],
    *,
    text_labels: frozenset[str],
) -> list[dict[str, Any]]:
    """对可走文本层的标签区域填充 text；返回更新后的 regions。"""
    out: list[dict[str, Any]] = []
    for region in regions:
        r = dict(region)
        label = r.get("label", "")
        if label not in text_labels:
            out.append(r)
            continue
        text = fill_text_for_box(spans, r.get("coordinate"))
        if text.strip():
            r["text"] = text
            r["rec_score"] = 1.0
            r["text_source"] = "text_layer"
        out.append(r)
    return out
