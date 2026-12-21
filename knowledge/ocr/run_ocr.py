# -*- coding: utf-8 -*-
"""
通用文档 OCR：PDF/Word/图片 → 页级分流 → 文本层/OCR → QC → Document IR。

页策略::
    native  — 跳过全页预处理；Layout + 文本层填字 + 局部 OCR
    hybrid  — 同左，表/扫描插图等更依赖 OCR
    scanned — 可预处理 + Layout + 全块 OCR

运行::

    pip install -r knowledge/ocr/requirements.txt
    cd /path/to/Agents
    python -m document.ocr.run_ocr --device cpu -i your.pdf
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]  # Agents 仓库根
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

os.environ.setdefault("DISABLE_MODEL_SOURCE_CHECK", "True")

from knowledge.ocr.document_ir import build_document_ir, document_to_markdown
from knowledge.ocr.load_ocr import (
    DET_MODEL_NAME,
    DOC_ORI_MODEL_NAME,
    FORMULA_MODEL_NAME,
    LAYOUT_MODEL_NAME,
    REC_MODEL_NAME,
    TABLE_CELL_WIRED_MODEL_NAME,
    TABLE_CELL_WIRELESS_MODEL_NAME,
    TABLE_CLS_MODEL_NAME,
    TABLE_STRUCT_MODEL_NAME,
    UVDOC_MODEL_NAME,
    get_model_root,
    validate_model_dir,
)

MODEL_ROOT = get_model_root()

REC_THRESHOLD_PRESETS = {
    "strict": 0.9,
    "normal": 0.85,
    "relaxed": 0.75,
}
from knowledge.ocr.normalize import IMAGE_SUFFIXES, normalize_input_to_pdf
from knowledge.ocr.ocr_adapter import PipelineConfig
from knowledge.ocr.page_classify import aggregate_document_type, classify_pdf
from knowledge.ocr.pipeline import UniversalOcrPipeline

_PKG_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = _PKG_DIR / "test.pdf"
DEFAULT_OUTPUT_DIR = _PKG_DIR / "output"

PDF_SUFFIX = ".pdf"


def _default_input() -> Path:
    return DEFAULT_INPUT


def _pick_device(requested: str | None) -> str:
    if requested:
        return requested
    try:
        import paddle

        if paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0:
            return "gpu:0"
    except Exception:
        pass
    return "cpu"


def _configure_cpu_threads(threads: int | None) -> None:
    if not threads or threads < 1:
        return
    s = str(threads)
    os.environ["OMP_NUM_THREADS"] = s
    os.environ["MKL_NUM_THREADS"] = s


def _render_pdf_page(args: tuple[int, str, str, int]) -> str:
    import pypdfium2 as pdfium

    index, pdf_str, out_dir_str, dpi = args
    out_dir = Path(out_dir_str)
    doc = pdfium.PdfDocument(pdf_str)
    page = doc[index]
    bitmap = page.render(scale=dpi / 72.0)
    img_path = out_dir / f"page_{index:04d}.png"
    bitmap.to_pil().save(img_path)
    return str(img_path)


def render_one_pdf_page(
    pdf_path: Path,
    page_index: int,
    out_dir: Path,
    *,
    dpi: int,
) -> Path:
    """按需渲染单页；已存在则直接返回。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    img_path = out_dir / f"page_{page_index:04d}.png"
    if img_path.exists():
        return img_path
    path = _render_pdf_page((page_index, str(pdf_path), str(out_dir), dpi))
    return Path(path)


def pdf_to_images(
    pdf_path: Path,
    out_dir: Path,
    *,
    dpi: int,
    pdf_threads: int,
) -> list[Path]:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    import pypdfium2 as pdfium

    out_dir.mkdir(parents=True, exist_ok=True)
    doc = pdfium.PdfDocument(str(pdf_path))
    n = len(doc)

    if pdf_threads > 1 and n > 1:
        tasks = [(i, str(pdf_path), str(out_dir), dpi) for i in range(n)]
        paths_map: dict[int, Path] = {}
        with ThreadPoolExecutor(max_workers=min(pdf_threads, n)) as pool:
            for fut in as_completed(pool.submit(_render_pdf_page, t) for t in tasks):
                p = Path(fut.result())
                idx = int(p.stem.split("_")[1])
                paths_map[idx] = p
                print(f"  PDF 第 {idx + 1}/{n} 页 → {p.name}")
        return [paths_map[i] for i in range(n)]

    paths: list[Path] = []
    scale = dpi / 72.0
    for i in range(n):
        bitmap = doc[i].render(scale=scale)
        img_path = out_dir / f"page_{i:04d}.png"
        bitmap.to_pil().save(img_path)
        paths.append(img_path)
        print(f"  PDF 第 {i + 1}/{n} 页 → {img_path.name}")
    return paths


def resolve_image_paths(
    input_path: Path,
    pages_dir: Path,
    *,
    dpi: int,
    pdf_threads: int,
) -> list[Path]:
    suffix = input_path.suffix.lower()
    if suffix == PDF_SUFFIX:
        print(f"PDF 转图片: {input_path.resolve()} (dpi={dpi})")
        return pdf_to_images(input_path, pages_dir, dpi=dpi, pdf_threads=pdf_threads)
    if suffix in IMAGE_SUFFIXES:
        return [input_path]
    raise ValueError(f"不支持的输入格式: {suffix}")


_MP_PIPELINE: UniversalOcrPipeline | None = None


def _mp_init(cfg_dict: dict[str, Any]) -> None:
    global _MP_PIPELINE
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    cfg = PipelineConfig(
        model_root=Path(cfg_dict["model_root"]),
        **{k: v for k, v in cfg_dict.items() if k != "model_root"},
    )
    _configure_cpu_threads(cfg.crop_threads if cfg.device == "cpu" else None)
    _MP_PIPELINE = UniversalOcrPipeline(cfg)


def _mp_process_page(task: dict[str, Any]) -> dict[str, Any]:
    assert _MP_PIPELINE is not None
    scratch = Path(task["scratch_dir"])
    scratch.mkdir(parents=True, exist_ok=True)
    pdf_path = Path(task["pdf_path"]) if task.get("pdf_path") else None
    pages_dir = Path(task["pages_dir"]) if task.get("pages_dir") else None
    dpi = int(task.get("dpi") or 200)

    def _fallback(page_index: int) -> str:
        if pdf_path is None or pages_dir is None:
            raise FileNotFoundError("缺少 pdf_path/pages_dir，无法按需渲图")
        return str(
            render_one_pdf_page(pdf_path, page_index, pages_dir, dpi=dpi)
        )

    image_path = Path(task["image_path"]) if task.get("image_path") else None
    return _MP_PIPELINE.process_single_page(
        image_path=image_path,
        page_index=task["page_index"],
        layout_out=Path(task["layout_out"]) if task.get("layout_out") else None,
        crops_dir=Path(task["crops_dir"]) if task.get("crops_dir") else None,
        scratch_dir=scratch,
        pdf_path=pdf_path,
        page_type=task.get("page_type"),
        page_signals=task.get("page_signals"),
        render_fallback=_fallback if pdf_path is not None else None,
    )



def _cfg_to_dict(cfg: PipelineConfig) -> dict[str, Any]:
    return {
        "model_root": str(cfg.model_root),
        "device": cfg.device,
        "threshold": cfg.threshold,
        "fast": cfg.fast,
        "rec_batch_size": cfg.rec_batch_size,
        "crop_threads": cfg.crop_threads,
        "enable_mkldnn": cfg.enable_mkldnn,
        "table_e2e": cfg.table_e2e,
        "preprocess_mode": cfg.preprocess_mode,
        "enable_formula": cfg.enable_formula,
        "formula_model_name": cfg.formula_model_name,
        "max_attempts": cfg.max_attempts,
        "rec_score_threshold": cfg.rec_score_threshold,
        "layout_score_threshold": cfg.layout_score_threshold,
        "low_confidence_page_ratio": cfg.low_confidence_page_ratio,
        "pipeline_version": cfg.pipeline_version,
        "enable_text_layer": cfg.enable_text_layer,
        "pdf_dpi": cfg.pdf_dpi,
        "enable_native_fastpath": cfg.enable_native_fastpath,
        "enable_structure": cfg.enable_structure,
    }


def _validate_models(
    model_root: Path,
    *,
    preprocess_mode: str,
    enable_formula: bool,
    require_table: bool,
) -> None:
    checks: list[tuple[str, Path]] = [
        ("版面", model_root / LAYOUT_MODEL_NAME),
        ("文本检测", model_root / DET_MODEL_NAME),
        ("文本识别", model_root / REC_MODEL_NAME),
    ]
    mode = preprocess_mode.lower()
    if mode in ("on", "auto"):
        checks.append(("文档朝向", model_root / DOC_ORI_MODEL_NAME))
    if mode in ("on", "auto"):
        checks.append(("曲面矫正", model_root / UVDOC_MODEL_NAME))
    if enable_formula:
        checks.append(("公式", model_root / FORMULA_MODEL_NAME))
        try:
            import ftfy  # noqa: F401
        except ImportError:
            print(
                "公式识别需要 ftfy，请执行: pip install ftfy",
                file=sys.stderr,
            )
            sys.exit(1)
    if require_table:
        checks.extend(
            [
                ("表格分类", model_root / TABLE_CLS_MODEL_NAME),
                ("表格结构", model_root / TABLE_STRUCT_MODEL_NAME),
                ("有线表单元格", model_root / TABLE_CELL_WIRED_MODEL_NAME),
                ("无线表单元格", model_root / TABLE_CELL_WIRELESS_MODEL_NAME),
            ]
        )

    for label, path in checks:
        missing = validate_model_dir(path)
        if missing:
            print(f"{label}模型不完整: {path}\n缺少: {', '.join(missing)}", file=sys.stderr)
            sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="通用文档 OCR：页级分流 → 文本层/OCR → QC → Document IR"
    )
    parser.add_argument("--image", "-i", type=Path, default=None)
    parser.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    parser.add_argument("--output", "-o", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default="cpu", help="默认 cpu")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument(
        "--no-fast",
        action="store_true",
        help="关闭快速模式：保存版面可视化与 crops 到 output/",
    )
    parser.add_argument("--rec-batch-size", type=int, default=8, help="行级识别 batch")
    parser.add_argument(
        "--table-e2e",
        action="store_true",
        help="表格默认用 SLANet 端到端（QC 重试时也会按需启用）",
    )
    parser.add_argument(
        "--preprocess",
        choices=("auto", "off", "on"),
        default="auto",
        help="预处理：auto=QC失败加重, on=始终朝向+矫正, off=关闭（原生/混合页仍强制跳过全页预处理）",
    )
    parser.add_argument(
        "--no-formula",
        action="store_true",
        help="关闭公式区域识别",
    )
    parser.add_argument(
        "--no-text-layer",
        action="store_true",
        help="关闭原生/混合页文本层抽字（强制全书 OCR）",
    )
    parser.add_argument(
        "--native-fastpath",
        action="store_true",
        help="实验性：native 页跳过 Layout，仅文本层抽字（默认关闭；默认是 Layout+文本层+局部OCR）",
    )
    parser.add_argument(
        "--no-structure",
        action="store_true",
        help="关闭 heading_path / 跨页合并结构 enrich",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="每页最大尝试次数（含预处理加重）",
    )
    parser.add_argument("--rec-score-threshold", type=float, default=0.85)
    parser.add_argument("--layout-score-threshold", type=float, default=0.5)
    parser.add_argument("--low-conf-ratio", type=float, default=0.3, help="页级低置信占比阈值")
    parser.add_argument(
        "--rec-threshold-preset",
        choices=tuple(REC_THRESHOLD_PRESETS),
        default=None,
        help="识别置信 QC 预设: strict=0.9, normal=0.85, relaxed=0.75",
    )
    parser.add_argument(
        "--require-table",
        action="store_true",
        help="启动时校验全部表格模型（含 paddlex[ocr]）",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="PDF 多页并行进程数（每进程各加载一套模型，内存占用高）",
    )
    parser.add_argument("--pdf-threads", type=int, default=2, help="PDF 转图线程数")
    parser.add_argument("--crop-threads", type=int, default=4, help="版面块裁剪线程数")
    parser.add_argument("--cpu-threads", type=int, default=0, help="OMP/MKL 线程数，0=不修改")
    parser.add_argument("--no-mkldnn", action="store_true", help="关闭 MKL-DNN")
    args = parser.parse_args()

    input_image = args.image if args.image is not None else _default_input()
    if not input_image.exists():
        print(f"输入不存在: {input_image.resolve()}", file=sys.stderr)
        sys.exit(1)

    _validate_models(
        args.model_root,
        preprocess_mode=args.preprocess,
        enable_formula=not args.no_formula,
        require_table=args.require_table,
    )
    if args.require_table:
        from knowledge.ocr.load_ocr import ensure_table_deps

        ensure_table_deps()

    if args.preprocess == "off":
        print(
            "提示: preprocess=off 时 QC 无法触发朝向/UVDoc 矫正，"
            "扫描件建议用默认 auto"
        )

    device = _pick_device(args.device)
    _configure_cpu_threads(args.cpu_threads if args.cpu_threads > 0 else None)

    rec_threshold = args.rec_score_threshold
    if args.rec_threshold_preset:
        rec_threshold = REC_THRESHOLD_PRESETS[args.rec_threshold_preset]

    cfg = PipelineConfig(
        model_root=args.model_root,
        device=device,
        threshold=args.threshold,
        fast=not args.no_fast,
        rec_batch_size=max(1, args.rec_batch_size),
        crop_threads=max(1, args.crop_threads),
        enable_mkldnn=not args.no_mkldnn,
        table_e2e=args.table_e2e,
        preprocess_mode=args.preprocess,
        enable_formula=not args.no_formula,
        max_attempts=max(1, args.max_attempts),
        rec_score_threshold=rec_threshold,
        layout_score_threshold=args.layout_score_threshold,
        low_confidence_page_ratio=args.low_conf_ratio,
        enable_text_layer=not args.no_text_layer,
        pdf_dpi=args.dpi,
        enable_native_fastpath=bool(args.native_fastpath),
        enable_structure=not args.no_structure,
    )

    print(f"模型根目录: {cfg.model_root.resolve()}")
    print(f"推理设备: {cfg.device}  MKLDNN: {cfg.enable_mkldnn and cfg.device.startswith('cpu')}")
    print(
        f"快速模式: {cfg.fast}  预处理: {cfg.preprocess_mode}  "
        f"文本层: {cfg.enable_text_layer}  "
        f"native短路径: {cfg.enable_native_fastpath}  "
        f"公式: {cfg.enable_formula}  "
        f"max_attempts: {cfg.max_attempts}  workers: {args.workers}"
    )
    if not cfg.enable_native_fastpath:
        print(
            "  native 策略: Layout + 文本层填字 + 局部 OCR（仅跳过全页预处理）"
        )

    args.output.mkdir(parents=True, exist_ok=True)
    pages_dir = args.output / "pages"
    layout_out = None if cfg.fast else args.output / "layout"
    crops_dir = None if cfg.fast else args.output / "crops"
    if layout_out:
        layout_out.mkdir(parents=True, exist_ok=True)
    if crops_dir:
        crops_dir.mkdir(parents=True, exist_ok=True)

    try:
        work_path, kind = normalize_input_to_pdf(input_image, args.output)
    except (ValueError, RuntimeError) as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)

    pdf_path: Path | None = None
    page_types: list[str] | None = None
    page_signals_list: list[dict[str, Any]] | None = None

    try:
        if kind in ("pdf", "converted_pdf"):
            pdf_path = work_path
            print(f"页级类型判别: {pdf_path.name}")
            signals = classify_pdf(pdf_path)
            page_types = [s.page_type for s in signals]
            page_signals_list = [s.to_dict() for s in signals]
            doc_type = aggregate_document_type(page_types)  # type: ignore[arg-type]
            counts = {
                "native": page_types.count("native"),
                "hybrid": page_types.count("hybrid"),
                "scanned": page_types.count("scanned"),
            }
            print(
                f"  文档倾向={doc_type}  "
                f"native={counts['native']} hybrid={counts['hybrid']} scanned={counts['scanned']}"
            )
            n_pages = len(page_types)
            pages_dir.mkdir(parents=True, exist_ok=True)
            # 默认：全部预渲染。仅 --native-fastpath 时 native 页可跳过渲图
            image_paths: list[Path | None] = [None] * n_pages
            need_render = [
                i
                for i, pt in enumerate(page_types)
                if not (
                    pt == "native"
                    and cfg.enable_native_fastpath
                    and cfg.enable_text_layer
                )
            ]
            if len(need_render) == n_pages:
                print(f"PDF 转图片: 全部 {n_pages} 页 (dpi={args.dpi})")
            elif need_render:
                print(
                    f"PDF 转图片: {len(need_render)}/{n_pages} 页 "
                    f"(dpi={args.dpi}；native 短路径跳过 {n_pages - len(need_render)} 页)"
                )
            else:
                print(f"全部 {n_pages} 页走 native 短路径，跳过 PDF 转图片")
            for i in need_render:
                image_paths[i] = render_one_pdf_page(
                    pdf_path, i, pages_dir, dpi=args.dpi
                )
                print(f"  PDF 第 {i + 1}/{n_pages} 页 → {image_paths[i].name}")
        else:
            image_paths = resolve_image_paths(
                work_path, pages_dir, dpi=args.dpi, pdf_threads=max(1, args.pdf_threads)
            )
            page_types = ["scanned"] * len(image_paths)
            print("  图片输入：按 scanned 链处理")
    except ValueError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)

    t_all = time.perf_counter()
    scratch_root = args.output / "scratch"
    scratch_root.mkdir(parents=True, exist_ok=True)

    def _render_fallback(page_index: int) -> str:
        if pdf_path is None:
            raise FileNotFoundError("无 PDF，无法按需渲图")
        return str(
            render_one_pdf_page(pdf_path, page_index, pages_dir, dpi=args.dpi)
        )

    use_mp = args.workers > 1 and len(image_paths) > 1
    if use_mp:
        print(f"多进程处理 {len(image_paths)} 页 (workers={args.workers})")
        tasks = []
        for page_index, image_path in enumerate(image_paths):
            tasks.append(
                {
                    "page_index": page_index,
                    "image_path": str(image_path) if image_path else None,
                    "scratch_dir": str(scratch_root / f"page_{page_index:04d}"),
                    "layout_out": str(layout_out) if layout_out else None,
                    "crops_dir": str(crops_dir) if crops_dir else None,
                    "pdf_path": str(pdf_path) if pdf_path else None,
                    "pages_dir": str(pages_dir),
                    "dpi": args.dpi,
                    "page_type": page_types[page_index] if page_types else None,
                    "page_signals": (
                        page_signals_list[page_index] if page_signals_list else None
                    ),
                }
            )
        with ProcessPoolExecutor(
            max_workers=min(args.workers, len(image_paths)),
            initializer=_mp_init,
            initargs=(_cfg_to_dict(cfg),),
        ) as pool:
            pages = list(pool.map(_mp_process_page, tasks))
        document = build_document_ir(
            source=input_image,
            pages=sorted(pages, key=lambda p: p["page_index"]),
            pipeline_version=cfg.pipeline_version,
            config_summary=cfg.summary(),
        )
    else:
        pipeline = UniversalOcrPipeline(cfg)
        document = pipeline.process_all_pages(
            image_paths,
            source=input_image,
            layout_out=layout_out,
            crops_dir=crops_dir,
            scratch_root=scratch_root,
            pdf_path=pdf_path,
            page_types=page_types,  # type: ignore[arg-type]
            page_signals_list=page_signals_list,
            render_fallback=_render_fallback if pdf_path is not None else None,
        )

    if page_signals_list:
        document["page_classification"] = {
            "pages": page_signals_list,
            "document_type": aggregate_document_type(
                [s["page_type"] for s in page_signals_list]  # type: ignore[arg-type]
            ),
        }

    doc_json = args.output / "knowledge.json"
    doc_json.write_text(
        json.dumps(document, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    (args.output / "knowledge.md").write_text(
        document_to_markdown(document, title=input_image.name),
        encoding="utf-8",
    )

    plain_lines: list[str] = []
    for page in document.get("pages") or []:
        for region in page.get("regions") or []:
            content = region.get("content") or {}
            text = content.get("text") or content.get("latex") or content.get("html") or ""
            if text.strip():
                plain_lines.append(text.strip())
    if plain_lines:
        (args.output / "knowledge.txt").write_text(
            "\n\n".join(plain_lines),
            encoding="utf-8",
        )

    qc = document.get("qc_summary", {})
    print(
        f"\n完成: {len(image_paths)} 页, 总耗时 {time.perf_counter() - t_all:.1f}s"
    )
    print(
        f"  QC: pass={qc.get('pass_pages', '?')} fail={qc.get('fail_pages', '?')} "
        f"retry_ok={qc.get('recovered_by_retry', '?')}"
    )
    print(f"  → {doc_json.resolve()}")


if __name__ == "__main__":
    main()
