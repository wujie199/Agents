# -*- coding: utf-8 -*-
"""页级 PDF 类型判别：native / hybrid / scanned。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

PageType = Literal["native", "hybrid", "scanned"]


@dataclass(frozen=True)
class PageClassifyThresholds:
    char_high: int = 200
    char_low: int = 40
    char_mid: int = 80
    image_ratio_high: float = 0.55
    image_ratio_mid: float = 0.25
    density_low: float = 1e-4
    garble_high: float = 0.15


@dataclass
class PageSignals:
    page_index: int
    char_count: int
    char_density: float
    image_area_ratio: float
    garble_ratio: float
    fullpage_image: bool
    page_type: PageType

    def to_dict(self) -> dict:
        return {
            "page_index": self.page_index,
            "char_count": self.char_count,
            "char_density": round(self.char_density, 8),
            "image_area_ratio": round(self.image_area_ratio, 4),
            "garble_ratio": round(self.garble_ratio, 4),
            "fullpage_image": self.fullpage_image,
            "page_type": self.page_type,
        }


def _garble_ratio(text: str) -> float:
    if not text:
        return 0.0
    bad = 0
    total = 0
    for ch in text:
        if ch.isspace():
            continue
        total += 1
        o = ord(ch)
        if ch == "\ufffd" or o < 32:
            bad += 1
            continue
        # Private Use Area / 常见乱码区
        if 0xE000 <= o <= 0xF8FF or 0xF0000 <= o <= 0xFFFFD:
            bad += 1
    return (bad / total) if total else 0.0


def _signals_pymupdf(
    pdf_path: Path,
    page_index: int,
    thresholds: PageClassifyThresholds,
) -> PageSignals | None:
    try:
        import fitz
    except ImportError:
        return None

    doc = fitz.open(str(pdf_path))
    try:
        if page_index < 0 or page_index >= len(doc):
            return None
        page = doc[page_index]
        text = page.get_text("text") or ""
        chars = sum(1 for c in text if not c.isspace())
        rect = page.rect
        area = max(float(rect.width * rect.height), 1.0)
        density = chars / area

        img_area = 0.0
        fullpage = False
        for info in page.get_image_info(xrefs=True) or []:
            bbox = info.get("bbox")
            if not bbox or len(bbox) < 4:
                continue
            x0, y0, x1, y1 = bbox[:4]
            a = max(0.0, (x1 - x0) * (y1 - y0))
            img_area += a
            if a / area >= 0.85:
                fullpage = True
        image_ratio = min(1.0, img_area / area)
        garble = _garble_ratio(text)
        page_type = decide_page_type(
            char_count=chars,
            char_density=density,
            image_area_ratio=image_ratio,
            garble_ratio=garble,
            fullpage_image=fullpage,
            thresholds=thresholds,
        )
        return PageSignals(
            page_index=page_index,
            char_count=chars,
            char_density=density,
            image_area_ratio=image_ratio,
            garble_ratio=garble,
            fullpage_image=fullpage,
            page_type=page_type,
        )
    finally:
        doc.close()


def _signals_pypdfium2(
    pdf_path: Path,
    page_index: int,
    thresholds: PageClassifyThresholds,
) -> PageSignals:
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(pdf_path))
    page = doc[page_index]
    w, h = float(page.get_width()), float(page.get_height())
    area = max(w * h, 1.0)
    textpage = page.get_textpage()
    try:
        raw = textpage.get_text_bounded() or ""
    except Exception:
        raw = ""
    chars = sum(1 for c in raw if not c.isspace())
    density = chars / area
    garble = _garble_ratio(raw)
    # pypdfium2 无稳妥的图框 API 时用弱启发：字极少视为偏扫描
    image_ratio = 0.0
    fullpage = False
    if chars < thresholds.char_low:
        image_ratio = 0.7
        fullpage = True
    page_type = decide_page_type(
        char_count=chars,
        char_density=density,
        image_area_ratio=image_ratio,
        garble_ratio=garble,
        fullpage_image=fullpage,
        thresholds=thresholds,
    )
    return PageSignals(
        page_index=page_index,
        char_count=chars,
        char_density=density,
        image_area_ratio=image_ratio,
        garble_ratio=garble,
        fullpage_image=fullpage,
        page_type=page_type,
    )


def decide_page_type(
    *,
    char_count: int,
    char_density: float,
    image_area_ratio: float,
    garble_ratio: float,
    fullpage_image: bool,
    thresholds: PageClassifyThresholds | None = None,
) -> PageType:
    t = thresholds or PageClassifyThresholds()
    if garble_ratio >= t.garble_high:
        return "scanned"
    if char_count < t.char_low and (image_area_ratio >= 0.5 or fullpage_image):
        return "scanned"
    if char_count < t.char_low and char_density < t.density_low:
        return "scanned"
    if char_count >= t.char_high and image_area_ratio < t.image_ratio_mid:
        return "native"
    if char_count >= t.char_mid:
        if image_area_ratio >= t.image_ratio_mid or fullpage_image:
            return "hybrid"
        return "native"
    if image_area_ratio >= t.image_ratio_high or fullpage_image:
        return "scanned"
    return "hybrid"


def classify_page(
    pdf_path: Path,
    page_index: int,
    *,
    thresholds: PageClassifyThresholds | None = None,
) -> PageSignals:
    t = thresholds or PageClassifyThresholds()
    sig = _signals_pymupdf(pdf_path, page_index, t)
    if sig is not None:
        return sig
    return _signals_pypdfium2(pdf_path, page_index, t)


def classify_pdf(
    pdf_path: Path,
    *,
    thresholds: PageClassifyThresholds | None = None,
) -> list[PageSignals]:
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(pdf_path))
    n = len(doc)
    return [classify_page(pdf_path, i, thresholds=thresholds) for i in range(n)]


def aggregate_document_type(page_types: list[PageType]) -> PageType:
    if not page_types:
        return "scanned"
    n = len(page_types)
    scanned_ratio = sum(1 for p in page_types if p == "scanned") / n
    native_ratio = sum(1 for p in page_types if p == "native") / n
    if scanned_ratio >= 0.7:
        return "scanned"
    if native_ratio >= 0.8 and scanned_ratio == 0:
        return "native"
    return "hybrid"
