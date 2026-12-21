# -*- coding: utf-8 -*-
"""Native 短路径单元测试。"""
from __future__ import annotations

from pathlib import Path

import pytest

from knowledge.ocr.native_path import _guess_label, extract_native_regions, process_native_page


def test_guess_label_chapter():
    assert _guess_label("第一章 总则", 14.0, 11.0, is_first=True) == "paragraph_title"
    assert _guess_label("1.2 范围", 12.0, 11.0, is_first=False) == "paragraph_title"
    assert _guess_label("这是普通正文段落内容。", 11.0, 11.0, is_first=False) == "text"


def test_extract_native_from_pdf(tmp_path: Path):
    # 优先用 pymupdf 写样例
    fitz = pytest.importorskip("fitz", reason="需要 pymupdf 生成样例 PDF")
    pdf = tmp_path / "native_sample.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "第一章 总则", fontsize=16)
    page.insert_text((72, 120), "本合同适用于甲乙双方。", fontsize=11)
    page.insert_text((72, 150), "双方应严格履行义务。", fontsize=11)
    doc.save(str(pdf))
    doc.close()

    regions = extract_native_regions(pdf, 0, dpi=72)
    assert regions is not None
    assert len(regions) >= 2
    assert all(r.get("text_source") == "text_layer" for r in regions)
    assert any("第一章" in (r.get("text") or "") for r in regions)

    page_out = process_native_page(pdf_path=pdf, page_index=0, dpi=72)
    assert page_out is not None
    assert page_out["processing_path"] == "native_fastpath"
    assert page_out["page_type"] == "native"
    assert len(page_out["regions"]) >= 2


def test_extract_from_repo_test_pdf():
    """若仓库带 test.pdf 且有 pypdfium2，则短路径应能抽到块。"""
    pytest.importorskip("pypdfium2")
    pdf = Path(__file__).resolve().parents[1] / "knowledge" / "ocr" / "test.pdf"
    if not pdf.exists():
        pytest.skip("无 knowledge/ocr/test.pdf")
    regions = extract_native_regions(pdf, 0, dpi=72)
    assert regions is not None
    assert len(regions) >= 1
    assert any((r.get("text") or "").strip() for r in regions)
