# -*- coding: utf-8 -*-
"""目录树与跨页合并单元测试。"""
from __future__ import annotations

from knowledge.ocr.structure import (
    assign_heading_paths,
    estimate_title_level,
    flatten_page_regions,
    merge_cross_page_blocks,
)


def test_estimate_title_level():
    assert estimate_title_level("doc_title", "员工手册") == 0
    assert estimate_title_level("paragraph_title", "第一章 总则") == 1
    assert estimate_title_level("paragraph_title", "1.2 范围") == 2
    assert estimate_title_level("paragraph_title", "1.2.3 细则") == 3


def test_heading_path_assignment():
    blocks = [
        {"label": "doc_title", "text": "手册", "content": {"type": "text", "text": "手册"}, "page_index": 0},
        {"label": "paragraph_title", "text": "第一章 总则", "content": {"type": "text", "text": "第一章 总则"}, "page_index": 0},
        {"label": "text", "text": "本手册适用于…", "content": {"type": "text", "text": "本手册适用于…"}, "page_index": 0},
        {"label": "paragraph_title", "text": "1.2 适用范围", "content": {"type": "text", "text": "1.2 适用范围"}, "page_index": 0},
        {"label": "text", "text": "细则文字", "content": {"type": "text", "text": "细则文字"}, "page_index": 0},
    ]
    out = assign_heading_paths(blocks)
    assert out[0]["heading_path"] == "手册"
    assert out[2]["heading_path"] == "手册 > 第一章 总则"
    assert out[4]["heading_path"] == "手册 > 第一章 总则 > 1.2 适用范围"


def test_enrich_document_ir():
    from knowledge.ocr.document_ir import build_document_ir, document_to_markdown
    from pathlib import Path

    pages = [
        {
            "page_index": 0,
            "regions": [
                {
                    "label": "paragraph_title",
                    "text": "第一章",
                    "box_index": 0,
                    "order": 0,
                    "coordinate": [10, 10, 200, 40],
                },
                {
                    "label": "text",
                    "text": "页末未完",
                    "box_index": 1,
                    "order": 1,
                    "coordinate": [10, 700, 400, 740],
                },
            ],
            "qc": {"status": "pass"},
        },
        {
            "page_index": 1,
            "regions": [
                {
                    "label": "text",
                    "text": "的续写内容。",
                    "box_index": 0,
                    "order": 0,
                    "coordinate": [10, 80, 400, 120],
                },
            ],
            "qc": {"status": "pass"},
        },
    ]
    doc = build_document_ir(
        source=Path("fake.pdf"),
        pages=pages,
        pipeline_version="1.2.0",
    )
    assert "outline" in doc and len(doc["outline"]) == 1
    assert doc["outline"][0]["title"] == "第一章"
    assert doc["structure_stats"]["cross_page_merges"] >= 1
    assert any(b.get("cross_page") for b in doc["blocks"])
    md = document_to_markdown(doc)
    assert "目录" in md
    assert "第一章" in md
    assert "页末未完" in md and "续写" in md


def test_cross_page_text_merge():
    blocks = [
        {
            "label": "text",
            "text": "本合同自签署之日起",
            "content": {"type": "text", "text": "本合同自签署之日起"},
            "page_index": 0,
            "coordinate": [50, 700, 500, 740],
            "heading_path": "第三章",
            "_block_id": "p0",
        },
        {
            "label": "text",
            "text": "生效，各方应严格履行。",
            "content": {"type": "text", "text": "生效，各方应严格履行。"},
            "page_index": 1,
            "coordinate": [50, 80, 500, 120],
            "heading_path": "第三章",
            "_block_id": "p1",
        },
    ]
    with_path = assign_heading_paths(
        [
            {**blocks[0], "is_heading": False},
            {**blocks[1], "is_heading": False},
        ]
    )
    # assign will clear path without titles — set manually
    for b in with_path:
        b["heading_path"] = "第三章"
        b["is_heading"] = False
    merged = merge_cross_page_blocks(with_path)
    assert len(merged) == 1
    assert merged[0].get("cross_page") is True
    assert "签署之日起" in merged[0]["content"]["text"]
    assert "生效" in merged[0]["content"]["text"]


def test_no_merge_when_sentence_complete():
    blocks = [
        {
            "label": "text",
            "text": "第一段已经完结。",
            "content": {"type": "text", "text": "第一段已经完结。"},
            "page_index": 0,
            "coordinate": [50, 700, 500, 740],
            "heading_path": "A",
            "_block_id": "a",
            "is_heading": False,
        },
        {
            "label": "text",
            "text": "这是下一段的开头。",
            "content": {"type": "text", "text": "这是下一段的开头。"},
            "page_index": 1,
            "coordinate": [50, 80, 500, 120],
            "heading_path": "A",
            "_block_id": "b",
            "is_heading": False,
        },
    ]
    merged = merge_cross_page_blocks(blocks)
    assert len(merged) == 2


def test_flatten_skips_blacklist():
    pages = [
        {
            "page_index": 0,
            "regions": [
                {"label": "header", "text": "页眉", "box_index": 0, "content": {"type": "text", "text": "页眉"}},
                {"label": "text", "text": "正文", "box_index": 1, "order": 1, "content": {"type": "text", "text": "正文"}},
            ],
        }
    ]
    flat = flatten_page_regions(pages)
    assert len(flat) == 1
    assert flat[0]["label"] == "text"
