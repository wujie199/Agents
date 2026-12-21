from dataclasses import dataclass, field
from typing import List, Optional


@dataclass(frozen=True)
class IngestConfig:
    routing: str = "simplified"
    mode: str = "ocr_only"
    plain_text_formats: List[str] = field(default_factory=lambda: ["txt", "md"])
    ocr_backend: str = "auto"
    language: str = "ch"
    word_to_pdf: bool = True
    word_converter: str = "libreoffice"
    pdf_dpi: int = 200
    ocr_use_layout: bool = True
    enable_cleaning: bool = True
    ocr_postprocess: bool = True
    # OCR + document_ir：跳过 CompositeCleaner，仅轻量去噪并保留 Markdown/FAQ 结构
    ocr_preserve_structure: bool = True
    cleaning_level: str = "standard"
    ocr_model_root: Optional[str] = None
    ocr_device: str = "cpu"
    ocr_preprocess: str = "auto"
    ocr_enable_formula: bool = True
    ocr_formula_model: Optional[str] = None
    ocr_max_attempts: int = 3
    ocr_layout_threshold: float = 0.5
    ocr_layout_score_threshold: float = 0.5
    ocr_fast: bool = False
    ocr_table_e2e: bool = False
    ocr_enable_mkldnn: bool = True
    enable_header_footer_dedup: bool = False
    header_footer_threshold: float = 0.3
    pdf_threads: int = 1
    # Layout 后用 PDF 文本层填字（native/hybrid）；扫描件多为空 spans
    enable_text_layer: bool = True
    # 结构 enrich：heading_path / 跨页合并块
    enable_structure: bool = True
    # 实验性：native 跳过 Layout 仅文本层（默认关）
    enable_native_fastpath: bool = False
    # skip_layout | layout_text_layer
    native_mode: str = "layout_text_layer"
