# -*- coding: utf-8 -*-
"""统一 Document IR：与业务领域无关的结构化输出。"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from knowledge.ocr.labels import (
    ASSET_LABELS,
    BLACKLIST_MARKDOWN_LABELS,
    DROP_LABELS,
    FORMULA_LABELS,
    TABLE_LABEL,
)
from knowledge.ocr.structure import enrich_document_structure


def _region_content(region: dict[str, Any]) -> dict[str, Any]:
    label = region.get("label", "")
    if label == TABLE_LABEL:
        tr = region.get("table_result") or {}
        return {
            "type": "table",
            "html": tr.get("pred_html") or region.get("text") or "",
            "table_type": tr.get("table_type"),
        }
    if label in FORMULA_LABELS:
        return {
            "type": "formula",
            "latex": region.get("text") or "",
            "rec_score": region.get("rec_score"),
        }
    if label in ASSET_LABELS:
        return {"type": "asset", "label": label}
    if region.get("text"):
        out = {
            "type": "text",
            "text": region.get("text") or "",
            "rec_score": region.get("rec_score"),
        }
        if region.get("text_source"):
            out["text_source"] = region.get("text_source")
        return out
    return {"type": "unknown", "label": label}


def normalize_region(region: dict[str, Any]) -> dict[str, Any]:
    """在原有字段上附加 content，保持向后兼容。"""
    out = dict(region)
    out["content"] = _region_content(region)
    return out


def normalize_page(page: dict[str, Any]) -> dict[str, Any]:
    out = dict(page)
    out["regions"] = [normalize_region(r) for r in page.get("regions") or []]
    return out


def _region_sort_key(region: dict[str, Any]) -> tuple:
    order = region.get("order")
    coord = region.get("coordinate") or [0, 0, 0, 0]
    if order is None:
        return (1, coord[1] if len(coord) > 1 else 0, coord[0] if coord else 0)
    return (0, order)


def build_document_ir(
    *,
    source: Path,
    pages: list[dict[str, Any]],
    pipeline_version: str,
    config_summary: dict[str, Any] | None = None,
    enable_structure: bool = True,
) -> dict[str, Any]:
    normalized_pages = [normalize_page(p) for p in pages]
    page_count = len(normalized_pages)
    qc_pass = 0
    qc_fail = 0
    recovered_by_retry = 0
    for p in normalized_pages:
        qc = p.get("qc") or {}
        status = qc.get("status")
        attempt = int(p.get("attempt") or 0)
        if status == "pass":
            qc_pass += 1
            if attempt > 0:
                recovered_by_retry += 1
        elif status == "fail":
            qc_fail += 1

    try:
        src = str(source.resolve())
    except OSError:
        src = str(source)

    doc: dict[str, Any] = {
        "schema": "document_ir/1.1",
        "pipeline_version": pipeline_version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": src,
        "source_name": source.name,
        "page_count": page_count,
        "qc_summary": {
            "pass_pages": qc_pass,
            "fail_pages": qc_fail,
            "recovered_by_retry": recovered_by_retry,
        },
        "config": config_summary or {},
        "pages": normalized_pages,
    }

    if enable_structure:
        structured = enrich_document_structure(normalized_pages)
        doc["pages"] = structured["pages"]
        doc["blocks"] = structured["blocks"]
        doc["outline"] = structured["outline"]
        doc["structure_stats"] = structured["structure_stats"]

    return doc


def region_to_markdown(region: dict[str, Any]) -> str:
    label = region.get("label", "")
    # DROP_LABELS 与 BLACKLIST 并存：DROP 为版面层硬丢弃，BLACKLIST 控制 Markdown
    if label in DROP_LABELS or label in BLACKLIST_MARKDOWN_LABELS:
        return ""

    content = region.get("content") or _region_content(region)
    ctype = content.get("type")
    path = region.get("heading_path") or ""

    if ctype == "table":
        html = content.get("html") or ""
        if html:
            prefix = f"\n<!-- heading_path: {path} -->\n" if path else "\n"
            return f"{prefix}**[table]**\n\n{html}\n"
        return ""

    if ctype == "formula":
        latex = content.get("latex") or ""
        if latex:
            return f"\n**[{label}]** $${latex}$$\n"
        return ""

    if ctype == "text":
        text = content.get("text") or ""
        if not text:
            return ""
        if region.get("is_heading"):
            level = int(
                region.get("title_level")
                if region.get("title_level") is not None
                else 2
            )
            md_level = min(max(level + 2, 2), 6)
            hashes = "#" * md_level
            return f"\n{hashes} {text}\n"
        prefix = f"\n<!-- heading_path: {path} -->\n" if path else "\n"
        return f"{prefix}**[{label}]** {text}\n"

    return ""


def block_to_markdown(block: dict[str, Any]) -> str:
    """输出合并后的逻辑块（优先用于分块前视图）。"""
    return region_to_markdown(block)


def document_to_markdown(
    document: dict[str, Any],
    *,
    title: str | None = None,
    use_blocks: bool = True,
) -> str:
    name = title or document.get("source_name") or "document"
    lines = [f"# OCR: {name}\n"]

    outline = document.get("outline") or []
    if outline:
        lines.append("\n## 目录\n")
        for node in outline:
            level = int(node.get("level") or 1)
            indent = "  " * max(level - 1, 0)
            page = int(node.get("page_index") or 0) + 1
            lines.append(f"{indent}- {node.get('title', '')} （p.{page}）\n")

    blocks = document.get("blocks") if use_blocks else None
    if blocks:
        lines.append("\n## 正文（逻辑块）\n")
        for b in blocks:
            lines.append(block_to_markdown(b))
        return "".join(lines)

    for page in document.get("pages") or []:
        lines.append(f"\n## 第 {page.get('page_index', 0) + 1} 页\n")
        qc = page.get("qc", {})
        if qc.get("status") and qc["status"] != "pass":
            lines.append(f"\n> QC: {qc['status']} ({qc.get('issue_count', 0)} issues)\n")
        regions = sorted(page.get("regions") or [], key=_region_sort_key)
        for r in regions:
            lines.append(region_to_markdown(r))
    return "".join(lines)


def source_fingerprint(path: Path) -> str:
    """源文件哈希，可用于去重缓存（调用方按需使用）。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]
