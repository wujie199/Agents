"""文档 OCR：版面分析、文字、表格与公式识别（UniversalOcrPipeline）。"""

from knowledge.ocr.load_ocr import get_model_root, validate_core_models
from knowledge.ocr.processor import OCRProcessor, create_processor
from knowledge.ocr.pipeline import UniversalOcrPipeline

__all__ = [
    "OCRProcessor",
    "UniversalOcrPipeline",
    "create_processor",
    "get_model_root",
    "validate_core_models",
]
