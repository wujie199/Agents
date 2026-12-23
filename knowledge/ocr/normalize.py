# -*- coding: utf-8 -*-
"""Office / 异型格式归一化为 PDF。"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

WORD_SUFFIXES = {".doc", ".docx", ".wps", ".odt", ".rtf"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
PDF_SUFFIX = ".pdf"


def find_libreoffice() -> str | None:
    for name in ("soffice", "libreoffice"):
        path = shutil.which(name)
        if path:
            return path
    # Windows 常见安装路径（含本机解压目录）
    candidates = [
        Path(r"C:\Program Files\LibreOffice\program\soffice.exe"),
        Path(r"C:\Program Files (x86)\LibreOffice\program\soffice.exe"),
        Path(r"D:\AI_coding\LibreOffice\program\soffice.exe"),
    ]
    for p in candidates:
        if p.is_file():
            return str(p)
    return None


def convert_office_to_pdf(src: Path, out_dir: Path) -> Path:
    """Word/WPS 等转 PDF。需要本机安装 LibreOffice。"""
    src = src.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    soffice = find_libreoffice()
    if not soffice:
        raise RuntimeError(
            "未找到 LibreOffice (soffice)。请安装后重试，或先手动将 Word 转为 PDF。"
        )
    cmd = [
        soffice,
        "--headless",
        "--nologo",
        "--nofirststartwizard",
        "--convert-to",
        "pdf",
        "--outdir",
        str(out_dir),
        str(src),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(
            f"LibreOffice 转换失败 (code={proc.returncode}): {proc.stderr or proc.stdout}"
        )
    expected = out_dir / f"{src.stem}.pdf"
    if expected.is_file():
        return expected
    # 部分版本可能改名
    pdfs = sorted(out_dir.glob("*.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)
    if pdfs:
        return pdfs[0]
    raise RuntimeError(f"转换完成但未找到 PDF: {out_dir}")


def normalize_input_to_pdf(input_path: Path, work_dir: Path) -> tuple[Path, str]:
    """
    将输入归一化为 PDF 路径。
    返回 (pdf_or_image_path, kind) kind in pdf|image|converted_pdf
    """
    suffix = input_path.suffix.lower()
    work_dir.mkdir(parents=True, exist_ok=True)
    if suffix == PDF_SUFFIX:
        return input_path, "pdf"
    if suffix in IMAGE_SUFFIXES:
        return input_path, "image"
    if suffix in WORD_SUFFIXES:
        print(f"Office → PDF: {input_path.name}")
        pdf = convert_office_to_pdf(input_path, work_dir / "converted")
        return pdf, "converted_pdf"
    raise ValueError(f"不支持的输入格式: {suffix}")
