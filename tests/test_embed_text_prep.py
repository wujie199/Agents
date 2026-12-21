"""Embed 文本准备：去 HTML / 压 OCR 空格。"""

from knowledge.rag.application.embedding.text_prep import (
    normalize_embed_text,
    prepare_texts,
)
from knowledge.rag.config.embedding import EmbeddingConfig


def test_normalize_strips_html_and_cjk_spaces():
    raw = (
        "[ 1. 概 述 > 地 方 规 范 ]\n"
        "<html><body><table><tr><td>序号</td><td>数量</td></tr></table></body></html>"
    )
    out = normalize_embed_text(raw)
    assert "<table" not in out.lower()
    assert "概述" in out
    assert "地方规范" in out
    assert "序号" in out


def test_prepare_texts_doc_normalizes_before_truncate():
    cfg = EmbeddingConfig(max_tokens=512)
    html = "<table><tr><td>" + ("指标" * 20) + "</td></tr></table>"
    prepared = prepare_texts([html], cfg, "doc")
    assert len(prepared.items) == 1
    assert "<" not in prepared.items[0].text
