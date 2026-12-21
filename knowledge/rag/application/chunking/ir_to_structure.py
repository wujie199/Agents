"""从 OCR document_ir 构建七步分块 Step1 结构单元（对齐 deepAgents Step1）。"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterator, List, Optional

from knowledge.ocr.labels import (
    BLACKLIST_MARKDOWN_LABELS,
    DROP_LABELS,
    FORMULA_LABELS,
    TABLE_LABEL,
    TITLE_LABELS,
)
from knowledge.rag.application.chunking.models import StructuralUnit

_NUMBERED_FAQ_HEAD = re.compile(r"^\d{1,3}[\.．、)]\s*(\*\*)?")
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+)$")
_CN_SECTION = re.compile(r"^[#\s]*[一二三四五六七八九十百]+[、．.]")
_SENTENCE_SPLIT = re.compile(r"(?<=[。！？；!?;…])\s*")
_SENTENCE_END = re.compile(r"[。！？!?；;…」』）)\]]\s*$")
_NEW_PARA_START = re.compile(
    r"^(?:"
    r"第[一二三四五六七八九十百千零〇\d]+[章节篇部]|"
    r"\d+(?:\.\d+)+[\s、.．]|"
    r"[（(][一二三四五六七八九十\d]+[）)]|"
    r"[一二三四五六七八九十]+[、.]|"
    r"附\s*录|"
    r"参考文献"
    r")"
)
_CJK_LINEBREAK = re.compile(r"(?<=[\u4e00-\u9fff])\s*\n\s*(?=[\u4e00-\u9fff])")
_TR_RE = re.compile(r"(?is)<tr\b[^>]*>.*?</tr>")
_THEAD_RE = re.compile(r"(?is)<thead\b[^>]*>.*?</thead>")
_TABLE_OPEN_RE = re.compile(r"(?is)<table\b[^>]*>")

_SKIP_LABELS = DROP_LABELS | BLACKLIST_MARKDOWN_LABELS | frozenset({"seal"})
_HEADING_LABELS = TITLE_LABELS | frozenset({"doc_title", "paragraph_title"})


def _html_table_to_markdown(html: str) -> str:
    if not html or "<table" not in html.lower():
        return html
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.I | re.S)
    lines: List[str] = []
    for row in rows:
        cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.I | re.S)
        if not cells:
            continue
        text_cells = [re.sub(r"<[^>]+>", "", c).strip() for c in cells]
        lines.append("| " + " | ".join(text_cells) + " |")
    if len(lines) >= 2:
        ncol = lines[0].count("|") - 1
        sep = "| " + " | ".join(["---"] * max(1, ncol)) + " |"
        lines.insert(1, sep)
    return "\n".join(lines)


def _is_numbered_faq_line(text: str) -> bool:
    t = text.strip()
    if _NUMBERED_FAQ_HEAD.match(t):
        return True
    if re.match(r"^\d{1,3}\.", t) and ("？" in t or "?" in t):
        return True
    return False


def unwrap_cjk_linebreaks(text: str) -> str:
    if not text or "\n" not in text:
        return text
    parts = re.split(r"\n\s*\n", text)
    fixed = [_CJK_LINEBREAK.sub("", p) for p in parts]
    out_parts = []
    for p in fixed:
        p2 = re.sub(
            r"(?<=[\u4e00-\u9fff，、；：》」』])\s*\n\s*(?=[\u4e00-\u9fff])", "", p
        )
        p2 = re.sub(r"(?<=[\u4e00-\u9fff])\s*\n\s*(?=[，、；：])", "", p2)
        out_parts.append(p2)
    return "\n\n".join(out_parts)


def _iter_blocks(document_ir: Dict[str, Any]) -> List[Dict[str, Any]]:
    blocks = document_ir.get("blocks")
    if isinstance(blocks, list) and blocks:
        return list(blocks)
    out: List[Dict[str, Any]] = []
    for page in document_ir.get("pages") or []:
        pi = page.get("page_index")
        for r in page.get("regions") or []:
            item = dict(r)
            item.setdefault("page_index", pi)
            out.append(item)
    return out


def _block_content(block: Dict[str, Any]) -> tuple[str, str]:
    content = block.get("content") or {}
    ctype = (content.get("type") or "").strip()
    label = (block.get("label") or "").strip()

    if ctype == "table" or label == TABLE_LABEL:
        html = content.get("html") or block.get("text") or ""
        return "table", html.strip()
    if ctype == "formula" or label in FORMULA_LABELS:
        latex = content.get("latex") or block.get("text") or ""
        return "formula", latex.strip()
    text = (content.get("text") or block.get("text") or "").strip()
    if block.get("is_heading") or label in _HEADING_LABELS:
        if _is_numbered_faq_line(text):
            return "paragraph", text
        return "heading", text
    if label == "list":
        return "list", text
    if label in ("code", "algorithm"):
        return "code", text
    if ctype == "asset":
        return "asset", text
    if ctype == "text" or text:
        return "paragraph", text
    return label or "paragraph", text


def _base_meta(block: Dict[str, Any], *, source_name: str, source: str) -> Dict[str, Any]:
    pages = block.get("page_indices")
    if not pages and block.get("page_index") is not None:
        pages = [block.get("page_index")]
    page_nums = [int(p) + 1 for p in pages] if pages else []
    return {
        "source_name": source_name,
        "source": source,
        "block_type": block.get("label"),
        "block_id": block.get("block_id") or block.get("_block_id"),
        "page": page_nums[0] if page_nums else None,
        "page_indices": list(pages) if pages else [],
        "cross_page": bool(block.get("cross_page")),
        "bbox": block.get("coordinate"),
        "text_source": block.get("text_source")
        or (block.get("content") or {}).get("text_source"),
        "source_ir": "document_ir",
    }


def _split_by_sentences(text: str, max_chars: int) -> List[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text]
    parts = [p for p in _SENTENCE_SPLIT.split(text) if p.strip()]
    if not parts:
        return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]
    chunks: List[str] = []
    buf = ""
    for sent in parts:
        s = sent.strip()
        if not s:
            continue
        if not buf:
            buf = s if len(s) <= max_chars else ""
            if len(s) > max_chars:
                chunks.extend(s[i : i + max_chars] for i in range(0, len(s), max_chars))
            continue
        joined = buf + s
        if len(joined) <= max_chars:
            buf = joined
            continue
        chunks.append(buf)
        buf = "" if len(s) > max_chars else s
        if len(s) > max_chars:
            chunks.extend(s[i : i + max_chars] for i in range(0, len(s), max_chars))
    if buf:
        chunks.append(buf)
    return chunks or [text[:max_chars]]


def _assemble_table_html(
    *,
    table_open: str,
    thead: str,
    header_row: str,
    body_rows: List[str],
) -> str:
    if thead:
        return f"{table_open}{thead}<tbody>{''.join(body_rows)}</tbody></table>"
    return f"{table_open}<tbody>{header_row}{''.join(body_rows)}</tbody></table>"


def _table_content_from_html(html: str, *, prefer_html: bool) -> str:
    """表块入库正文：prefer_html=False 时转 Markdown（每块自带表头行）。"""
    if prefer_html:
        return html
    md = _html_table_to_markdown(html)
    return md or re.sub(r"<[^>]+>", " ", html)


def _expand_table(
    html: str,
    path: str,
    meta: Dict[str, Any],
    *,
    max_table_rows: int,
    max_table_chars: int = 900,
    prefer_html: bool,
) -> Iterator[StructuralUnit]:
    """按行数与字符预算切表；每块重复表头。prefer_html=False 时输出 Markdown。"""
    html = (html or "").strip()
    if not html:
        return
    is_html_table = "<table" in html.lower()
    display = (
        html
        if prefer_html
        else (_html_table_to_markdown(html) if is_html_table else html)
    )
    rows = _TR_RE.findall(html) if is_html_table else []
    char_budget = max(200, int(max_table_chars or 900))
    row_budget = max(1, int(max_table_rows or 10))

    def _emit(
        content: str,
        *,
        part_index: Optional[int] = None,
        part_rows: Optional[int] = None,
        html_piece: str = "",
    ) -> StructuralUnit:
        part_meta = dict(meta)
        if part_index is not None:
            part_meta["table_part_index"] = part_index
            part_meta["table_partial"] = True
        if part_rows is not None:
            part_meta["table_part_rows"] = part_rows
        if html_piece and not prefer_html:
            # 检索正文用 MD；原始 HTML 留 metadata 供展示
            part_meta["table_html"] = html_piece
        return StructuralUnit(
            unit_type="table" if part_index is None else "table_part",
            content=content,
            heading_path=path,
            metadata=part_meta,
        )

    if not rows:
        # 非 HTML 表：按字符硬切
        if len(display) <= char_budget:
            yield _emit(display)
            return
        for i in range(0, len(display), char_budget):
            yield _emit(
                display[i : i + char_budget],
                part_index=i // char_budget,
            )
        return

    if len(rows) <= row_budget and len(display) <= char_budget:
        content = _table_content_from_html(html, prefer_html=prefer_html)
        u = _emit(content, html_piece=html if not prefer_html else "")
        u.unit_type = "table"
        u.metadata.pop("table_partial", None)
        u.metadata.pop("table_part_index", None)
        yield u
        return

    thead_m = _THEAD_RE.search(html)
    thead = thead_m.group(0) if thead_m else ""
    body_rows = rows
    header_row = ""
    if thead:
        header_trs = _TR_RE.findall(thead)
        header_row = "".join(header_trs)
        tbody_m = re.search(r"(?is)<tbody\b[^>]*>(.*?)</tbody>", html)
        if tbody_m:
            body_rows = _TR_RE.findall(tbody_m.group(1))
        else:
            body_rows = rows[len(header_trs) :] if header_trs else rows[1:]
    else:
        header_row = rows[0]
        body_rows = rows[1:]

    open_m = _TABLE_OPEN_RE.search(html)
    table_open = open_m.group(0) if open_m else "<table>"

    # 按行数 + 字符预算双约束打包（预算按最终入库文本长度计）
    part_idx = 0
    buf: List[str] = []
    for row in body_rows:
        candidate = buf + [row]
        piece = _assemble_table_html(
            table_open=table_open,
            thead=thead,
            header_row=header_row,
            body_rows=candidate,
        )
        piece_text = _table_content_from_html(piece, prefer_html=prefer_html)
        over_rows = len(candidate) > row_budget
        over_chars = len(piece_text) > char_budget
        if buf and (over_rows or over_chars):
            done = _assemble_table_html(
                table_open=table_open,
                thead=thead,
                header_row=header_row,
                body_rows=buf,
            )
            content = _table_content_from_html(done, prefer_html=prefer_html)
            yield _emit(
                content,
                part_index=part_idx,
                part_rows=len(buf),
                html_piece=done,
            )
            part_idx += 1
            buf = [row]
        else:
            buf = candidate
    if buf:
        done = _assemble_table_html(
            table_open=table_open,
            thead=thead,
            header_row=header_row,
            body_rows=buf,
        )
        content = _table_content_from_html(done, prefer_html=prefer_html)
        # 单行仍超长：按字符再切（MD 行尽量保持表头）
        if len(content) > char_budget * 2 and len(buf) == 1:
            lines = content.splitlines()
            header_lines = lines[:2] if len(lines) >= 2 and "---" in lines[1] else lines[:1]
            body_lines = lines[len(header_lines) :]
            if not body_lines:
                for i in range(0, len(content), char_budget):
                    yield _emit(
                        content[i : i + char_budget],
                        part_index=part_idx,
                        html_piece=done,
                    )
                    part_idx += 1
            else:
                chunk_body: List[str] = []
                size = sum(len(x) for x in header_lines)
                for ln in body_lines:
                    if chunk_body and size + len(ln) > char_budget:
                        yield _emit(
                            "\n".join(header_lines + chunk_body),
                            part_index=part_idx,
                            html_piece=done,
                        )
                        part_idx += 1
                        chunk_body = [ln]
                        size = sum(len(x) for x in header_lines) + len(ln)
                    else:
                        chunk_body.append(ln)
                        size += len(ln)
                if chunk_body:
                    yield _emit(
                        "\n".join(header_lines + chunk_body),
                        part_index=part_idx,
                        html_piece=done,
                    )
                    part_idx += 1
        else:
            yield _emit(
                content,
                part_index=part_idx,
                part_rows=len(buf),
                html_piece=done,
            )


def _block_to_units(
    block: Dict[str, Any],
    *,
    max_unit_chars: int,
    max_table_rows: int,
    max_table_chars: int,
    prefer_html_tables: bool,
    source_name: str,
    source: str,
) -> Iterator[StructuralUnit]:
    label = (block.get("label") or "").strip()
    if label in _SKIP_LABELS:
        return

    unit_type, body = _block_content(block)
    if unit_type == "asset" and not body:
        return

    path = str(block.get("heading_path") or "")
    meta = _base_meta(block, source_name=source_name, source=source)

    if unit_type == "table":
        yield from _expand_table(
            body,
            path,
            meta,
            max_table_rows=max_table_rows,
            max_table_chars=max_table_chars,
            prefer_html=prefer_html_tables,
        )
        return

    if unit_type in ("list", "formula", "heading", "code"):
        yield StructuralUnit(
            unit_type=unit_type,
            content=body,
            heading_path=path,
            metadata=dict(meta),
        )
        return

    if len(body) <= max_unit_chars:
        yield StructuralUnit(
            unit_type="paragraph",
            content=body,
            heading_path=path,
            metadata=dict(meta),
        )
        return

    for part in _split_by_sentences(body, max_unit_chars):
        yield StructuralUnit(
            unit_type="paragraph",
            content=part,
            heading_path=path,
            metadata=dict(meta),
        )


def _merge_heading_with_first_paragraph(units: List[StructuralUnit]) -> List[StructuralUnit]:
    if not units:
        return units
    out: List[StructuralUnit] = []
    i = 0
    while i < len(units):
        u = units[i]
        if (
            u.unit_type == "heading"
            and i + 1 < len(units)
            and units[i + 1].unit_type == "paragraph"
        ):
            nxt = units[i + 1]
            hp = nxt.heading_path or u.heading_path
            if (not u.heading_path) or hp.startswith(u.heading_path) or hp == u.heading_path:
                out.append(
                    StructuralUnit(
                        unit_type="paragraph",
                        content=f"{u.content}\n\n{nxt.content}".strip(),
                        heading_path=hp,
                        position=u.position,
                        metadata={
                            **dict(u.metadata),
                            **dict(nxt.metadata),
                            "merged_heading": True,
                        },
                    )
                )
                i += 2
                continue
        out.append(u)
        i += 1
    return out


def _text_incomplete(text: str) -> bool:
    t = (text or "").rstrip()
    if not t:
        return False
    return not bool(_SENTENCE_END.search(t))


def _looks_like_new_paragraph(text: str) -> bool:
    t = (text or "").lstrip()
    if not t:
        return True
    return bool(_NEW_PARA_START.match(t))


def _join_text_parts(a: str, b: str) -> str:
    a = (a or "").rstrip()
    b = (b or "").lstrip()
    if not a:
        return b
    if not b:
        return a
    if re.search(r"[\u4e00-\u9fff]$", a) and re.search(r"^[\u4e00-\u9fff]", b):
        return a + b
    if re.match(r"^[，、；：,.]", b):
        return a + b
    if a[-1].isascii() and a[-1].isalnum() and b[0].isascii() and b[0].isalnum():
        return a + " " + b
    return a + b


def _should_merge_incomplete(prev: StructuralUnit, nxt: StructuralUnit) -> bool:
    if prev.unit_type != "paragraph" or nxt.unit_type != "paragraph":
        return False
    if (prev.heading_path or "") != (nxt.heading_path or ""):
        return False
    if not _text_incomplete(prev.content):
        return False
    if _looks_like_new_paragraph(nxt.content):
        return False
    return True


def _merge_incomplete_text_units(units: List[StructuralUnit]) -> List[StructuralUnit]:
    if len(units) < 2:
        return units
    out: List[StructuralUnit] = []
    i = 0
    while i < len(units):
        cur = units[i]
        while i + 1 < len(units) and _should_merge_incomplete(cur, units[i + 1]):
            nxt = units[i + 1]
            meta = {**dict(cur.metadata), **dict(nxt.metadata), "merged_incomplete": True}
            cur = StructuralUnit(
                unit_type="paragraph",
                content=_join_text_parts(cur.content, nxt.content),
                heading_path=cur.heading_path or nxt.heading_path,
                position=cur.position,
                metadata=meta,
            )
            i += 1
        out.append(cur)
        i += 1
    return out


def _fill_heading_stack_fallback(units: List[StructuralUnit]) -> List[StructuralUnit]:
    """无 heading_path 时用标题栈补全（兼容旧 pages 路径）。"""
    stack: List[str] = []
    out: List[StructuralUnit] = []
    for u in units:
        uu = StructuralUnit(
            unit_type=u.unit_type,
            content=u.content,
            heading_path=u.heading_path,
            position=u.position,
            is_fragment=u.is_fragment,
            metadata=dict(u.metadata),
        )
        if uu.unit_type == "heading":
            title = uu.content.strip()[:120]
            level = 1
            m = _MD_HEADING.match(uu.content.strip())
            if m:
                level = len(m.group(1))
                title = m.group(2).strip()[:120]
            elif _CN_SECTION.match(uu.content.strip()):
                level = 2
            while len(stack) >= level:
                stack.pop()
            stack.append(title)
            uu.heading_path = " > ".join(stack)
        elif not uu.heading_path:
            uu.heading_path = " > ".join(stack)
        out.append(uu)
    return out


def units_from_document_ir(
    document_ir: Dict[str, Any],
    *,
    default_heading: str = "",
    max_unit_chars: int = 800,
    max_table_rows: int = 10,
    max_table_chars: int = 900,
    prefer_html_tables: bool = True,
    merge_heading_with_first_paragraph: bool = True,
    merge_incomplete_text: bool = True,
    unwrap_cjk: bool = True,
    min_unit_size: int = 40,
) -> List[StructuralUnit]:
    """将 document_ir（优先 blocks）转为 StructuralUnit。"""
    source_name = str(document_ir.get("source_name") or "")
    source = str(document_ir.get("source") or "")
    raw: List[StructuralUnit] = []
    pos = 0
    for block in _iter_blocks(document_ir):
        for u in _block_to_units(
            block,
            max_unit_chars=max_unit_chars,
            max_table_rows=max_table_rows,
            max_table_chars=max_table_chars,
            prefer_html_tables=prefer_html_tables,
            source_name=source_name,
            source=source,
        ):
            if not (u.content or "").strip():
                continue
            if not u.heading_path and default_heading:
                u.heading_path = default_heading
            u.position = pos
            raw.append(u)
            pos += 1

    if not any(u.heading_path for u in raw):
        raw = _fill_heading_stack_fallback(raw)

    if merge_heading_with_first_paragraph:
        raw = _merge_heading_with_first_paragraph(raw)
    if merge_incomplete_text:
        raw = _merge_incomplete_text_units(raw)
    if unwrap_cjk:
        for u in raw:
            if u.unit_type in ("paragraph", "heading", "list"):
                u.content = unwrap_cjk_linebreaks(u.content)

    for i, u in enumerate(raw):
        u.position = i
        u.is_fragment = len((u.content or "").strip()) < min_unit_size
    return raw


def get_document_ir_from_metadata(metadata: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not metadata:
        return None
    ir = metadata.get("document_ir")
    if isinstance(ir, dict) and (ir.get("pages") or ir.get("blocks")):
        return ir
    return None
