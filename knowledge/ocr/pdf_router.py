# -*- coding: utf-8 -*-
"""PDF 混合路由：原生抽字 / Layout+文本层 / 扫描 OCR → 合并 document_ir。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from knowledge.ocr.document_ir import build_document_ir, normalize_page
from knowledge.ocr.ir_postprocess import postprocess_document_ir, regions_to_plain_text
from knowledge.ocr.pdf_classifier import (
    PdfClassification,
    PdfPageRoute,
    PdfRouteConfig,
    classify_pdf,
)
from knowledge.ocr.pdf_native import extract_native_page, extract_native_pages
from knowledge.ocr.pdf_utils import resolve_image_paths
from knowledge.rag.shared.debug_trace import (
    preview_text,
    summarize_ocr_regions,
    trace_pipeline_step,
)

# skip_layout: native 页直接文本层抽字（Agents 旧行为）
# layout_text_layer: native 仍走 Layout + 文本层填字 + 局部 OCR
NativeMode = str  # "skip_layout" | "layout_text_layer"


def _route_to_page_type(route: PdfPageRoute) -> str:
    if route == PdfPageRoute.NATIVE:
        return "native"
    if route == PdfPageRoute.HYBRID:
        return "hybrid"
    return "scanned"


def process_pdf_with_routing(
    pdf_path: Path,
    *,
    ocr_page_fn: Callable[..., Dict[str, Any]],
    dpi: int = 200,
    pdf_threads: int = 1,
    max_pages: Optional[int] = None,
    route_cfg: Optional[PdfRouteConfig] = None,
    layout_out: Optional[Path] = None,
    crops_dir: Optional[Path] = None,
    scratch_root: Optional[Path] = None,
    native_mode: NativeMode = "skip_layout",
    enable_structure: bool = True,
    pipeline_version: str = "1.1.0-routed",
    config_summary: Optional[Dict[str, Any]] = None,
) -> tuple[Dict[str, Any], PdfClassification]:
    """
    按页路由 native / scan / hybrid。

    native_mode:
      - skip_layout: native 页跳过 Layout，仅 pdf_native 抽字
      - layout_text_layer: native 页走 ocr_page_fn（Layout+文本层+局部OCR）
    hybrid 始终走 ocr_page_fn。
    """
    classification = classify_pdf(pdf_path, route_cfg)
    mode = (native_mode or "skip_layout").strip().lower()
    if mode not in ("skip_layout", "layout_text_layer"):
        mode = "skip_layout"

    # #region agent log
    trace_pipeline_step(
        "ocr",
        "pdf_classify",
        "PDF 页路由分类",
        data={
            "pdf": str(pdf_path),
            "total_pages": len(classification.pages),
            "native_mode": mode,
            "native_pages": sum(
                1 for p in classification.pages if p.route == PdfPageRoute.NATIVE
            ),
            "scan_pages": sum(
                1 for p in classification.pages if p.route == PdfPageRoute.SCAN
            ),
            "hybrid_pages": sum(
                1 for p in classification.pages if p.route == PdfPageRoute.HYBRID
            ),
        },
        artifact={
            "classification": classification.to_dict(),
            "native_mode": mode,
            "page_routes": [
                {
                    "page_index": p.page_index,
                    "route": p.route.value,
                    "char_count": p.char_count,
                    "encrypted": p.encrypted,
                }
                for p in classification.pages
            ],
        },
        hypothesis_id="H2",
    )
    # #endregion

    pages_dir = (scratch_root / "pages") if scratch_root else pdf_path.parent / "_pages"
    image_paths = resolve_image_paths(
        pdf_path,
        pages_dir,
        dpi=dpi,
        pdf_threads=pdf_threads,
        max_pages=max_pages,
    )
    # #region agent log
    trace_pipeline_step(
        "ocr",
        "pdf_render",
        "PDF 转页图完成",
        data={
            "pdf": str(pdf_path),
            "dpi": dpi,
            "page_images": len(image_paths),
        },
        artifact={"image_paths": [str(p) for p in image_paths]},
        hypothesis_id="H2",
    )
    # #endregion

    native_indices = [
        p.page_index
        for p in classification.pages
        if p.route == PdfPageRoute.NATIVE and mode == "skip_layout"
    ]
    native_by_index = (
        extract_native_pages(pdf_path, native_indices) if native_indices else {}
    )

    raw_pages: List[Dict[str, Any]] = []
    for page_index, image_path in enumerate(image_paths):
        sig = classification.pages[page_index] if page_index < len(classification.pages) else None
        route = sig.route if sig else PdfPageRoute.SCAN
        page_type = _route_to_page_type(route)

        use_skip_layout_native = (
            route == PdfPageRoute.NATIVE and mode == "skip_layout"
        )

        if use_skip_layout_native:
            page = native_by_index.get(page_index) or extract_native_page(
                pdf_path, page_index
            )
            page = normalize_page(page)
            page["image"] = str(image_path.resolve())
            page["route"] = "native"
            page["page_type"] = "native"
            page["native_mode"] = mode
        else:
            page = ocr_page_fn(
                image_path=image_path,
                page_index=page_index,
                layout_out=layout_out,
                crops_dir=crops_dir,
                scratch_dir=(
                    (scratch_root / f"page_{page_index:04d}") if scratch_root else None
                ),
                pdf_path=pdf_path,
                page_type=page_type,
            )
            page = normalize_page(page)
            page["route"] = (
                "native"
                if route == PdfPageRoute.NATIVE
                else ("hybrid" if route == PdfPageRoute.HYBRID else "scan")
            )
            page["page_type"] = page.get("page_type") or page_type
            page["native_mode"] = mode
            page.setdefault("image", str(image_path.resolve()))

        raw_pages.append(page)
        # #region agent log
        trace_pipeline_step(
            "ocr",
            f"page_{page_index:04d}_{route.value if sig else 'scan'}",
            f"PDF 第 {page_index + 1} 页处理完成",
            data={
                "page_index": page_index,
                "route": page.get("route"),
                "page_type": page.get("page_type"),
                "native_mode": mode,
                "regions": len(page.get("regions") or []),
                "qc_status": (page.get("qc") or {}).get("status"),
            },
            artifact={
                "page_index": page_index,
                "route": page.get("route"),
                "image": page.get("image"),
                "qc": page.get("qc"),
                "regions": summarize_ocr_regions(page.get("regions") or []),
            },
            hypothesis_id="H2",
        )
        # #endregion

    summary = dict(config_summary or {})
    summary.update(
        {
            "pdf_routing": classification.to_dict(),
            "dpi": dpi,
            "native_mode": mode,
            "enable_structure": enable_structure,
        }
    )
    document = build_document_ir(
        source=pdf_path,
        pages=raw_pages,
        pipeline_version=pipeline_version,
        config_summary=summary,
        enable_structure=enable_structure,
    )
    document["pdf_classification"] = classification.to_dict()
    document = postprocess_document_ir(document)
    document["_plain_text"] = regions_to_plain_text(document.get("pages") or [])
    # #region agent log
    trace_pipeline_step(
        "ocr",
        "pdf_document_ir",
        "PDF document_ir 合并完成",
        data={
            "pdf": str(pdf_path),
            "pages": len(document.get("pages") or []),
            "structure_blocks": len(document.get("blocks") or []),
            "plain_text_chars": len(document.get("_plain_text") or ""),
            "plain_text_preview": preview_text(document.get("_plain_text") or "", 500),
        },
        artifact={
            "pipeline_version": document.get("pipeline_version"),
            "config_summary": document.get("config"),
            "pdf_classification": document.get("pdf_classification"),
            "structure_stats": document.get("structure_stats"),
            "page_summaries": [
                {
                    "page_index": p.get("page_index"),
                    "route": p.get("route"),
                    "page_type": p.get("page_type"),
                    "region_count": len(p.get("regions") or []),
                    "qc_status": (p.get("qc") or {}).get("status"),
                }
                for p in (document.get("pages") or [])
            ],
        },
        hypothesis_id="H2",
    )
    # #endregion
    return document, classification
