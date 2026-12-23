# -*- coding: utf-8 -*-
"""版面 label 常量（qc / adapter / document_ir 共用）。"""

ASSET_LABELS = frozenset(
    {
        "image",
        "chart",
        "seal",
        "footer_image",
        "header_image",
    }
)

# 版面层直接丢弃，不参与 OCR 与正文拼接
DROP_LABELS = frozenset(
    {
        "header",
        "footer",
        "number",
        "footnote",
        "footer_image",
        "header_image",
        "watermark",
    }
)

FORMULA_LABELS = frozenset({"inline_formula", "display_formula"})

TABLE_LABEL = "table"

TITLE_LABELS = frozenset(
    {
        "doc_title",
        "paragraph_title",
        "figure_title",
        "table_title",
    }
)

DIRECT_REC_LABELS = frozenset(
    {
        "header",
        "footer",
        "paragraph_title",
        "doc_title",
        "figure_title",
        "table_title",
        "number",
        "footnote",
        "formula_number",
    }
)

SKIP_RECOGNITION_LABELS = ASSET_LABELS | DROP_LABELS

# 进 Markdown / structure 扁平化前拉黑（页眉页脚页码等）
BLACKLIST_MARKDOWN_LABELS = frozenset(
    {
        "header",
        "footer",
        "number",
        "footnote",
        "formula_number",
        "footer_image",
        "header_image",
        "watermark",
    }
)

# 原生/混合链可用文本层填充的正文标签（表/公式仍走专用识别）
TEXT_LAYER_LABELS = frozenset(
    {
        "text",
        "paragraph_title",
        "doc_title",
        "figure_title",
        "table_title",
        "list",
        "header",
        "footer",
        "number",
        "footnote",
        "formula_number",
        "aside_text",
        "reference",
        "content",
        "abstract",
    }
)

# 混合页仍强制 OCR/专用引擎的标签
FORCE_OCR_LABELS = frozenset({TABLE_LABEL}) | FORMULA_LABELS
