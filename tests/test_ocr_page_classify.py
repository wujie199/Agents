# -*- coding: utf-8 -*-
"""页级分流与文本层无模型单元测试。"""
from __future__ import annotations

from knowledge.ocr.page_classify import PageClassifyThresholds, decide_page_type
from knowledge.ocr.text_layer import TextSpan, fill_text_for_box, join_spans_in_reading_order


def test_decide_native():
    assert (
        decide_page_type(
            char_count=500,
            char_density=0.01,
            image_area_ratio=0.05,
            garble_ratio=0.0,
            fullpage_image=False,
        )
        == "native"
    )


def test_decide_scanned_low_chars():
    assert (
        decide_page_type(
            char_count=10,
            char_density=1e-6,
            image_area_ratio=0.8,
            garble_ratio=0.0,
            fullpage_image=True,
        )
        == "scanned"
    )


def test_decide_hybrid():
    assert (
        decide_page_type(
            char_count=300,
            char_density=0.005,
            image_area_ratio=0.4,
            garble_ratio=0.0,
            fullpage_image=False,
        )
        == "hybrid"
    )


def test_decide_garble():
    assert (
        decide_page_type(
            char_count=400,
            char_density=0.01,
            image_area_ratio=0.05,
            garble_ratio=0.2,
            fullpage_image=False,
            thresholds=PageClassifyThresholds(garble_high=0.15),
        )
        == "scanned"
    )


def test_join_spans():
    spans = [
        TextSpan("Hello", (10, 10, 40, 20)),
        TextSpan("World", (45, 10, 80, 20)),
        TextSpan("下一行", (10, 30, 60, 40)),
    ]
    text = join_spans_in_reading_order(spans)
    assert "Hello" in text and "World" in text
    assert "下一行" in text


def test_fill_text_for_box():
    spans = [
        TextSpan("标题", (10, 10, 50, 25)),
        TextSpan("正文", (10, 100, 80, 120)),
    ]
    assert fill_text_for_box(spans, [0, 0, 60, 30]) == "标题"
    assert fill_text_for_box(spans, [0, 90, 100, 130]) == "正文"
    assert fill_text_for_box(spans, [200, 200, 300, 300]) == ""
