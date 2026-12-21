"""Step1：结构识别与预分割。"""

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from knowledge.rag.config.chunk_pipeline import ChunkPipelineConfig
from knowledge.rag.application.chunking.models import StructuralUnit
from knowledge.rag.shared.data_cleaner import _is_table_like_text, _merge_ocr_lines

_log = logging.getLogger("rag.chunking.step1")


_MD_HEADER = re.compile(r"^(#{1,6})\s+(.+)$")
_CODE_FENCE = re.compile(r"^```")
_LIST_ITEM = re.compile(r"^(\s*)([-*+]|\d+[.)])\s+")
# 弱编号列表（仅「1. 概述」）不再当作 FAQ；需问号 / Q: / OCR **题干
_FAQ_Q_WITH_MARK = re.compile(
    r"(?:^|\n)\s*(?:Q[:：]\s*\d*[.、．)]?\s*|"
    r"\d{1,3}[、.．)]\s*(?:\*\*\s*)?[^\n]{0,100}[？?])",
    re.MULTILINE,
)
_FAQ_OCR_MARKDOWN = re.compile(r"(?:^|\n)\d+\.\s*\*\*", re.MULTILINE)


def _detect_doc_format(metadata: Optional[Dict[str, Any]], content: str) -> str:
    meta = metadata or {}
    ext = str(meta.get("format") or meta.get("file_ext") or "").lower().lstrip(".")
    if ext in ("md", "markdown"):
        return "markdown"
    if ext in ("html", "htm"):
        return "html"
    if ext in ("doc", "docx"):
        return "word"
    if ext == "pdf":
        return "pdf"
    if content.lstrip().startswith("#"):
        return "markdown"
    if "<html" in content[:500].lower():
        return "html"
    return "plain"


def _faq_signals_from_path(source: str) -> bool:
    """文件名/路径启发式：100问、常见问题、N问。"""
    if not source:
        return False
    name = Path(source).name if source else source
    blob = f"{source} {name}"
    if "常见问题" in blob or "100问" in blob:
        return True
    return bool(re.search(r"\d+问", blob))


def is_faq_document(content: str, metadata: Optional[Dict[str, Any]] = None) -> bool:
    """对外：是否应按 FAQ 一题一切（强制 domain=faq，禁止 IR 兜底）。"""
    return _is_faq_document(content or "", metadata)


def _is_faq_document(content: str, metadata: Optional[Dict[str, Any]]) -> bool:
    """判断是否强制 FAQ 一题一切。

    不再把无问号编号列表（如「1. 概述」）当成 FAQ；需显式标记、文件名信号，
    或正文具备 ``N. **题干**`` / 「编号+问号」强形态。
    """
    meta = metadata or {}
    if meta.get("force_faq_domain"):
        return True
    source = str(
        meta.get("source_path")
        or meta.get("source_name")
        or meta.get("filename")
        or ""
    )
    if _faq_signals_from_path(source):
        return True
    ir = meta.get("document_ir")
    if isinstance(ir, dict):
        if _faq_signals_from_path(str(ir.get("source_name") or ir.get("source") or "")):
            return True
    sample = content[:8000]
    if len(_FAQ_OCR_MARKDOWN.findall(sample)) >= 3:
        return True
    # 「1. 为什么…？」/「Q: …？」≥2；不含无问号的「1. 概述」
    return len(_FAQ_Q_WITH_MARK.findall(sample)) >= 2


def _effective_chunking_content(
    content: str,
    metadata: Optional[Dict[str, Any]],
) -> str:
    from knowledge.rag.shared.ocr_ingest_text import rebuild_content_from_document_ir

    meta = metadata or {}
    if meta.get("ingest_backend") == "ocr_processor":
        ir_text = rebuild_content_from_document_ir(meta)
        if ir_text:
            return ir_text
    return content


def _faq_items_to_units(items: list, heading_path: str) -> List[StructuralUnit]:
    units: List[StructuralUnit] = []
    for idx, item in enumerate(items):
        path_parts = [p for p in (item.faq_category, item.faq_section) if p]
        unit_path = " > ".join(path_parts) if path_parts else heading_path
        units.append(
            StructuralUnit(
                unit_type="qa",
                content=item.content,
                heading_path=unit_path,
                position=idx,
                metadata={
                    "faq_number": item.faq_number,
                    "faq_category": item.faq_category,
                    "faq_section": item.faq_section,
                },
            )
        )
    return units


def _split_faq_units(
    content: str,
    heading_path: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> List[StructuralUnit]:
    from knowledge.rag.application.indexing.faq_chunker import (
        split_faq_items,
        split_faq_items_from_document_ir,
    )

    # 强制 FAQ：禁止宽松 plain 数字回退（避免「12 个月」「3 年」误切）。
    # allow_plain_fallback=False 仍会走 OCR「N. **」或安全 plain（同行含？）。
    items = split_faq_items(content, allow_plain_fallback=False)
    if items:
        return _faq_items_to_units(items, heading_path)

    meta = metadata or {}
    ir = meta.get("document_ir")
    if isinstance(ir, dict):
        ir_items = split_faq_items_from_document_ir(ir)
        if ir_items:
            _log.info("Step1 FAQ：正文题号未切出，改用 document_ir 区域切分")
            return _faq_items_to_units(ir_items, heading_path)
    return []


def _parse_markdown_units(content: str) -> List[StructuralUnit]:
    lines = content.splitlines()
    units: List[StructuralUnit] = []
    heading_stack: List[Tuple[int, str]] = []
    buffer: List[str] = []
    in_code = False
    position = 0

    def flush_paragraph() -> None:
        nonlocal position
        text = "\n".join(buffer).strip()
        buffer.clear()
        if not text:
            return
        path = " > ".join(h for _, h in heading_stack)
        units.append(
            StructuralUnit(
                unit_type="paragraph",
                content=text,
                heading_path=path,
                position=position,
            )
        )
        position += 1

    def flush_code(code_lines: List[str]) -> None:
        nonlocal position
        text = "\n".join(code_lines).strip()
        if not text:
            return
        path = " > ".join(h for _, h in heading_stack)
        units.append(
            StructuralUnit(
                unit_type="code",
                content=text,
                heading_path=path,
                position=position,
            )
        )
        position += 1

    code_buf: List[str] = []
    list_buf: List[str] = []

    def flush_list() -> None:
        nonlocal position
        if not list_buf:
            return
        text = "\n".join(list_buf).strip()
        list_buf.clear()
        path = " > ".join(h for _, h in heading_stack)
        units.append(
            StructuralUnit(
                unit_type="list",
                content=text,
                heading_path=path,
                position=position,
            )
        )
        position += 1

    for line in lines:
        if _CODE_FENCE.match(line.strip()):
            if in_code:
                code_buf.append(line)
                flush_code(code_buf)
                code_buf = []
                in_code = False
            else:
                flush_paragraph()
                flush_list()
                in_code = True
                code_buf = [line]
            continue
        if in_code:
            code_buf.append(line)
            continue

        header_match = _MD_HEADER.match(line)
        if header_match:
            flush_paragraph()
            flush_list()
            level = len(header_match.group(1))
            title = header_match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            path = " > ".join(h for _, h in heading_stack)
            units.append(
                StructuralUnit(
                    unit_type="heading",
                    content=title,
                    heading_path=path,
                    position=position,
                )
            )
            position += 1
            continue

        if _LIST_ITEM.match(line):
            flush_paragraph()
            list_buf.append(line)
            continue
        if list_buf:
            flush_list()

        buffer.append(line)

    flush_paragraph()
    flush_list()
    if in_code and code_buf:
        flush_code(code_buf)

    # 二次扫描：把连续 table-like 段落提升为 table 单元
    merged: List[StructuralUnit] = []
    i = 0
    while i < len(units):
        u = units[i]
        if u.unit_type == "paragraph" and _is_table_like_text(u.content):
            merged.append(
                StructuralUnit(
                    unit_type="table",
                    content=u.content,
                    heading_path=u.heading_path,
                    position=u.position,
                )
            )
        else:
            merged.append(u)
        i += 1
    return merged


def _split_plain_units(content: str) -> List[StructuralUnit]:
    text = _merge_ocr_lines(content) if "\n" in content else content
    blocks = re.split(r"\n\s*\n", text)
    units: List[StructuralUnit] = []
    for idx, block in enumerate(blocks):
        block = block.strip()
        if not block:
            continue
        unit_type = "paragraph"
        if _is_table_like_text(block):
            unit_type = "table"
        elif _CODE_FENCE.search(block):
            unit_type = "code"
        elif _LIST_ITEM.search(block):
            unit_type = "list"
        units.append(
            StructuralUnit(
                unit_type=unit_type,
                content=block,
                heading_path="",
                position=idx,
            )
        )
    return units


def _split_long_paragraph(unit: StructuralUnit, max_chars: int) -> List[StructuralUnit]:
    if unit.unit_type in ("table", "list", "code", "qa", "heading"):
        return [unit]
    if len(unit.content) <= max_chars:
        return [unit]
    from knowledge.rag.application.chunking.text_utils import split_sentences

    sentences = split_sentences(unit.content)
    parts: List[StructuralUnit] = []
    buf: List[str] = []
    length = 0
    pos = unit.position
    for sent in sentences:
        if buf and length + len(sent) > max_chars:
            parts.append(
                StructuralUnit(
                    unit_type="paragraph",
                    content="".join(buf),
                    heading_path=unit.heading_path,
                    position=pos,
                )
            )
            pos += 1
            buf = [sent]
            length = len(sent)
        else:
            buf.append(sent)
            length += len(sent)
    if buf:
        parts.append(
            StructuralUnit(
                unit_type="paragraph",
                content="".join(buf),
                heading_path=unit.heading_path,
                position=pos,
            )
        )
    return parts


def _split_table_by_row_groups(unit: StructuralUnit, max_chars: int) -> List[StructuralUnit]:
    if len(unit.content) <= max_chars:
        return [unit]
    lines = [ln for ln in unit.content.splitlines() if ln.strip()]
    if len(lines) < 3:
        return [unit]
    header = lines[0]
    rows = lines[1:]
    groups: List[StructuralUnit] = []
    buf = [header]
    size = len(header)
    pos = unit.position
    for row in rows:
        if buf and size + len(row) > max_chars:
            groups.append(
                StructuralUnit(
                    unit_type="table",
                    content="\n".join(buf),
                    heading_path=unit.heading_path,
                    position=pos,
                    metadata={"table_partial": True},
                )
            )
            pos += 1
            buf = [header, row]
            size = len(header) + len(row)
        else:
            buf.append(row)
            size += len(row)
    if len(buf) > 1:
        groups.append(
            StructuralUnit(
                unit_type="table",
                content="\n".join(buf),
                heading_path=unit.heading_path,
                position=pos,
                metadata={"table_partial": True},
            )
        )
    return groups or [unit]


def _finalize_units(
    units: List[StructuralUnit],
    cfg: ChunkPipelineConfig,
) -> List[StructuralUnit]:
    max_unit = min(
        int(getattr(cfg, "max_table_chars", 0) or cfg.target_max or cfg.max_chunk_size),
        int(cfg.max_chunk_size or 1000),
    )
    max_unit = max(200, max_unit)
    expanded: List[StructuralUnit] = []
    for unit in units:
        if unit.unit_type in ("table", "table_part") and cfg.preserve_tables:
            expanded.extend(_split_table_by_row_groups(unit, max_unit))
        elif unit.unit_type == "paragraph":
            expanded.extend(
                _split_long_paragraph(
                    unit, min(cfg.target_max or max_unit, cfg.max_unit_chars or max_unit)
                )
            )
        else:
            expanded.append(unit)
    for unit in expanded:
        if len(unit.content) < cfg.min_unit_size:
            unit.is_fragment = True
    return expanded


def run_step1_structure(
    content: str,
    cfg: ChunkPipelineConfig,
    metadata: Optional[Dict[str, Any]] = None,
) -> List[StructuralUnit]:
    """结构识别与预分割。"""
    meta = metadata or {}
    effective_content = _effective_chunking_content(content, meta)
    faq_doc = bool(cfg.preserve_faq_pairs) and _is_faq_document(
        effective_content, meta
    )

    from knowledge.rag.application.chunking.ir_to_structure import (
        get_document_ir_from_metadata,
        units_from_document_ir,
    )

    # FAQ：强制题号切分；禁止 document_ir 段落合并兜底
    if faq_doc:
        meta["force_faq_domain"] = True
        meta["chunk_domain"] = "faq"
        meta["forbid_document_ir_chunking"] = True
        units = _split_faq_units(
            effective_content, heading_path="FAQ", metadata=meta
        )
        if units:
            _log.info("Step1 FAQ 专路: %d qa units (IR 切块已禁用)", len(units))
            return _finalize_units(units, cfg)
        # 题号未切出：退回 markdown/plain，仍不走 IR
        _log.warning(
            "Step1 FAQ 题号切分结果为空，回退正文结构切分（仍禁止 IR） source=%s",
            meta.get("source_path") or meta.get("source_name"),
        )
        doc_format = _detect_doc_format(meta, effective_content)
        if doc_format == "markdown":
            units = _parse_markdown_units(effective_content)
        else:
            units = _split_plain_units(effective_content)
        return _finalize_units(units, cfg)

    # 非 FAQ 才允许 IR → StructuralUnit
    if meta.get("forbid_document_ir_chunking"):
        document_ir = None
    else:
        document_ir = get_document_ir_from_metadata(meta)
    if document_ir and (
        meta.get("ingest_backend") == "ocr_processor" or meta.get("document_ir")
    ):
        units = units_from_document_ir(
            document_ir,
            default_heading=str(meta.get("doc_title") or ""),
            max_unit_chars=int(getattr(cfg, "max_unit_chars", 1200) or 1200),
            max_table_rows=int(getattr(cfg, "max_table_rows", 10) or 10),
            max_table_chars=int(getattr(cfg, "max_table_chars", 900) or 900),
            prefer_html_tables=bool(getattr(cfg, "prefer_html_tables", True)),
            merge_heading_with_first_paragraph=bool(
                getattr(cfg, "merge_heading_with_first_paragraph", True)
            ),
            merge_incomplete_text=bool(getattr(cfg, "merge_incomplete_text", True)),
            unwrap_cjk=bool(getattr(cfg, "unwrap_cjk_linebreaks", True)),
            min_unit_size=cfg.min_unit_size,
        )
        if units:
            for unit in units:
                if len(unit.content) < cfg.min_unit_size:
                    unit.is_fragment = True
            return units

    doc_format = _detect_doc_format(meta, effective_content)
    if doc_format == "markdown":
        units = _parse_markdown_units(effective_content)
    else:
        units = _split_plain_units(effective_content)
    return _finalize_units(units, cfg)
