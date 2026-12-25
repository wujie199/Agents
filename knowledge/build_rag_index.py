#!/usr/bin/env python3
"""
离线 RAG 建库 — 全流程在本文件可见

  ┌─────────────────────────────────────────────────────────────────┐
  │  [1] 读配置    config/rag.yml → RagPipelineConfig                 │
  │  [2] 摄取      PDF/Word/图/HTML → OCR；txt/md → 直读           │
  │  [3] 清理      postprocess_ocr + CompositeCleaner              │
  │  [4] 打标      规则/关键词 metadata（config/rag.yml → metadata.rules）│
  │  [5] 切块      SevenStepChunkPipeline（Step1–Step7，IndexService 内）│
  │  [6] 向量入库   Embedder → Chroma (data/.../chroma_dev)         │
  │  [6b] BM25     同步写入 var/data/.../bm25_index/{collection}.json │
  └─────────────────────────────────────────────────────────────────┘
  步骤 middleware（Logging + Timing）包裹 ingest/clean/metadata/
  purge_reindex/chunk_embed_write/manifest，汇总见日志
  build_step_timing_summary 与 pipeline_trace/.../build_step_timing_summary.json

实现模块：knowledge/rag/bootstrap、application/*、adapters/*、ocr/*

用法:
  conda activate py3.11
  pip install aiosqlite chromadb sentence-transformers  # 按需

  python knowledge/build_rag_index.py
  python knowledge/build_rag_index.py --profile faq data/test_docs/*100问*.pdf
  python knowledge/query_rag.py "你的问题"
  python knowledge/run_rag_e2e.py path/to/doc.txt
  python knowledge/run_rag_eval.py --profile dev --sample-limit 3
  python knowledge/run_ragas_web.py --port 7862
  python knowledge/build_rag_eval_dataset.py --merge-txt
  python knowledge/replay_embedding_dlq.py --dry-run
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# 无命令行 path 时使用：扫描该目录下的 PDF 并建库
DEFAULT_SCAN_PATH = REPO_ROOT / "var" / "data" / "test_docs"
DEFAULT_SCAN_GLOB = "*.pdf"

from contracts.ports.index import IndexProfile, IndexResult
from contracts.ports.ingest import IngestResult, IngestStatus
from knowledge.rag.config import (
    RagPipelineConfig,
    compute_index_config_hash,
    detect_rag_profile_for_path,
    load_rag_pipeline_config,
    resolve_rag_pipeline_config_path,
)
from knowledge.rag.application.cleaning_pipeline import apply_ingest_cleaning
from knowledge.rag.application.metadata_pipeline import apply_metadata_enrichment
from knowledge.rag.application.retrieval.tag_filter import merge_tags_into_metadata
from knowledge.rag.application.ingest_factory import detect_format
from knowledge.rag.application.indexing.index_manifest import (
    IndexManifest,
    doc_id_from_file_md5,
    file_md5_hex,
)
from knowledge.rag.bootstrap.offline import (
    build_offline_ingest_port,
    create_offline_index_service,
    load_offline_config,
)
from knowledge.rag.bootstrap.query import rebuild_bm25_from_chroma
from knowledge.rag.application.indexing.build_middleware import (
    default_build_middlewares,
    emit_build_timing_summary,
    run_build_step,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("build_rag_index")
# 建库 middleware 与主流程同级可见
logging.getLogger("rag.build.middleware").setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# 六步流水线（打开本文件即可阅读主流程）
# ---------------------------------------------------------------------------


def step1_load_config(
    config_dir: str,
    *,
    config_path: Optional[str] = None,
    profile: Optional[str] = None,
) -> RagPipelineConfig:
    """[1/6] 加载 rag*.yml（profile / RAG_CONFIG / 默认）。"""
    resolved = config_path or resolve_rag_pipeline_config_path(
        config_dir=config_dir,
        profile=profile,
    )
    cfg = load_offline_config(config_dir, config_path=resolved, profile=profile)
    log.info(
        "[1/6] config  path=%s  collection=%s  ingest.mode=%s  cleaning=%s  metadata=%s  chunk=%s/%s strategy=%s",
        resolved,
        cfg.collection_name,
        cfg.ingest.mode,
        cfg.ingest.enable_cleaning,
        cfg.metadata.enabled,
        cfg.chunk_size,
        cfg.chunk_overlap,
        cfg.chunk_strategy,
    )
    return cfg


def step2_ingest_file(
    file_path: Path,
    doc_id: str,
    tenant_id: str,
    cfg: RagPipelineConfig,
    ingest_port,
    file_md5: Optional[str] = None,
    owner_user_id: Optional[str] = None,
) -> IngestResult:
    """[2/6] 文件 → 正文（OCR 或纯文本）。"""
    md5 = file_md5 or file_md5_hex(file_path)
    metadata = {
        "tenant_id": tenant_id,
        "doc_id": doc_id,
        "file_md5": md5,
        "source_path": str(file_path.resolve()),
    }
    owner = (owner_user_id or "").strip()
    if owner:
        metadata["owner_user_id"] = owner
    result = ingest_port.ingest_from_path(
        str(file_path.resolve()),
        doc_id,
        metadata=metadata,
    )
    backend = result.metadata.get("ingest_backend", "?")
    log.info(
        "[2/6] ingest  file=%s  status=%s  backend=%s  chars=%d  pages=%d",
        file_path.name,
        result.status.value,
        backend,
        len(result.content or ""),
        len(result.pages),
    )
    return result


def step3_clean_text(
    ingest: IngestResult,
    file_path: Path,
    cfg: RagPipelineConfig,
) -> IngestResult:
    """[3/6] OCR 后处理 + 企业清洗链。"""
    if ingest.status == IngestStatus.FAILED:
        log.warning("[3/6] clean  skipped (ingest failed)")
        return ingest
    doc_format = detect_format(str(file_path))
    before_chars = len(ingest.content or "")
    chars = apply_ingest_cleaning(ingest, doc_format, cfg)
    # #region agent log
    from knowledge.rag.shared.debug_trace import debug_trace, preview_text

    debug_trace(
        "build_rag_index.py:step3_clean",
        "清洗完成",
        data={
            "doc_id": ingest.metadata.get("doc_id"),
            "format": doc_format.value,
            "cleaned": ingest.metadata.get("cleaned", False),
            "before_chars": before_chars,
            "after_chars": chars,
            "preview": preview_text(ingest.content or "", 500),
        },
        hypothesis_id="H5",
    )
    # #endregion
    log.info(
        "[3/6] clean  format=%s  cleaned=%s  chars=%d",
        doc_format.value,
        ingest.metadata.get("cleaned", False),
        chars,
    )
    return ingest


def step4_tag_metadata(
    ingest: IngestResult,
    file_path: Path,
    cfg: RagPipelineConfig,
    extra_tags: Optional[List[str]] = None,
) -> IngestResult:
    """[4/6] 规则/关键词 metadata 打标（tags、categories、matched_rules）。"""
    if ingest.status == IngestStatus.FAILED:
        log.warning("[4/6] metadata  skipped (ingest failed)")
        return ingest
    if cfg.metadata.enabled:
        doc_format = detect_format(str(file_path))
        ingest = apply_metadata_enrichment(ingest, doc_format, cfg)
    elif extra_tags:
        ingest.metadata = merge_tags_into_metadata(ingest.metadata, extra_tags)
        log.info("[4/6] metadata  disabled; applied manual tags=%s", extra_tags)
        return ingest
    else:
        log.info("[4/6] metadata  disabled")
        return ingest
    if extra_tags:
        ingest.metadata = merge_tags_into_metadata(ingest.metadata, extra_tags)
    log.info(
        "[4/6] metadata  tags=%s  rules=%s",
        ingest.metadata.get("tags"),
        ingest.metadata.get("matched_rules"),
    )
    return ingest


async def step5_chunk_embed_write(
    ingest: IngestResult,
    doc_id: str,
    tenant_id: str,
    cfg: RagPipelineConfig,
    index_service,
    index_profile: IndexProfile,
    previous_fingerprints: Optional[dict] = None,
) -> IndexResult:
    """[5/6][6/6] 切块 → Embedding → 写入 Chroma（IndexService 内聚 5+6）。"""
    if ingest.status == IngestStatus.FAILED:
        raise ValueError(f"ingest failed: {ingest.errors}")
    index_result = await index_service.index_from_ingest(
        ingest,
        tenant_id=tenant_id,
        doc_id=doc_id,
        profile=index_profile,
        previous_fingerprints=previous_fingerprints,
    )
    log.info(
        "[5/6] chunk  doc_id=%s  chunks=%d",
        doc_id,
        index_result.chunk_count,
    )
    log.info(
        "[6/6] index  vectors=%d  collection=%s  profile=%s",
        index_result.vectors_written,
        index_result.collection,
        index_result.profile.value,
    )
    return index_result

@dataclass
class BuildReport:
    success: bool
    file_path: Path
    doc_id: str
    skipped: bool = False
    file_md5: Optional[str] = None
    ingest: Optional[IngestResult] = None
    index: Optional[IndexResult] = None
    chroma_dir: Optional[str] = None
    errors: List[str] = field(default_factory=list)
    step_timing: List[dict] = field(default_factory=list)
    step_timing_summary: Optional[dict] = None


async def purge_superseded_same_filename(
    index_service: Any,
    manifest: IndexManifest,
    tenant_id: str,
    file_path: Path,
    file_md5: str,
    *,
    owner_user_id: Optional[str] = None,
) -> int:
    """同文件名、不同 MD5 时删除旧 doc 向量，避免孤儿 chunk（仅同归属范围内）。"""
    removed = 0
    tenants = manifest._data.get("tenants", {}).get(tenant_id, {})
    target_name = file_path.name
    owner = (owner_user_id or "").strip()
    for old_key, entry in list(tenants.items()):
        old_md5 = str(entry.get("file_md5") or "")
        if old_md5 == file_md5:
            continue
        entry_owner = str(entry.get("owner_user_id") or "").strip()
        if entry_owner != owner:
            continue
        old_source = entry.get("source_path") or ""
        if Path(old_source).name != target_name:
            continue
        old_doc_id = entry.get("doc_id")
        if not old_doc_id:
            continue
        if await index_service.delete_document(old_doc_id, tenant_id):
            removed += 1
        manifest.remove(tenant_id, old_md5, owner_user_id=owner or None)
        log.info(
            "Purged superseded doc_id=%s (md5=%s) for filename %s owner=%s",
            old_doc_id,
            old_md5[:12],
            target_name,
            owner or "-",
        )
    return removed


async def build_one_document(
    file_path: Path,
    doc_id: str,
    tenant_id: str,
    data_dir: Path,
    config_dir: str,
    index_profile: IndexProfile,
    cfg: Optional[RagPipelineConfig] = None,
    ingest_port=None,
    index_service=None,
    chroma_dir: Optional[str] = None,
    manifest: Optional[IndexManifest] = None,
    skip_indexed: bool = True,
    force_reindex: bool = False,
    extra_tags: Optional[List[str]] = None,
    config_path: Optional[str] = None,
    profile: Optional[str] = None,
    owner_user_id: Optional[str] = None,
) -> BuildReport:
    """
    单文件离线建库 — 六步顺序执行（本函数即主流程入口）。
    默认按文件 MD5 跳过已索引（见 data_dir/indexed_by_md5.json）。
    owner_user_id 非空时按用户隔离清单键与 doc_id / 向量 metadata。
    """
    if cfg is None:
        cfg = step1_load_config(config_dir, config_path=config_path, profile=profile)

    owner = (owner_user_id or "").strip() or None

    try:
        file_md5 = file_md5_hex(file_path)
    except OSError as exc:
        return BuildReport(
            success=False,
            file_path=file_path,
            doc_id=doc_id,
            errors=[f"无法读取文件计算 MD5: {exc}"],
        )

    # 有归属时用含用户的稳定 doc_id，避免不同用户同文件互相覆盖
    if owner:
        from knowledge.rag.application.indexing.index_manifest import doc_id_from_file_md5

        doc_id = doc_id_from_file_md5(file_md5, owner)

    manifest = manifest or IndexManifest.for_data_dir(data_dir)
    config_hash = compute_index_config_hash(cfg)
    if (
        skip_indexed
        and not force_reindex
        and manifest.matches_index_config(
            tenant_id,
            file_md5,
            model_version=cfg.model_version,
            config_hash=config_hash,
            owner_user_id=owner,
        )
    ):
        entry = manifest.get_entry(tenant_id, file_md5, owner_user_id=owner) or {}
        log.info(
            "=== SKIP %s (MD5 已索引 doc_id=%s indexed_at=%s owner=%s) ===",
            file_path.name,
            entry.get("doc_id"),
            entry.get("indexed_at"),
            owner or "-",
        )
        return BuildReport(
            success=True,
            skipped=True,
            file_path=file_path,
            doc_id=str(entry.get("doc_id") or doc_id),
            file_md5=file_md5,
            chroma_dir=chroma_dir,
        )

    log.info(
        "=== build %s (doc_id=%s md5=%s owner=%s) ===",
        file_path.name,
        doc_id,
        file_md5[:12],
        owner or "-",
    )

    middlewares = default_build_middlewares()
    build_ctx: dict = {
        "doc_id": doc_id,
        "source": file_path.name,
        "tenant_id": tenant_id,
        "file_md5": file_md5,
        "owner_user_id": owner or "",
    }

    def _timing_fields() -> dict:
        summary = emit_build_timing_summary(build_ctx)
        return {
            "step_timing": list(build_ctx.get("step_timing") or []),
            "step_timing_summary": summary,
        }

    # [2] 摄取
    if ingest_port is None:
        ingest_port = build_offline_ingest_port(cfg)
    try:
        ingest = await run_build_step(
            middlewares,
            "ingest",
            step2_ingest_file,
            build_ctx,
            file_path,
            doc_id,
            tenant_id,
            cfg,
            ingest_port,
            file_md5=file_md5,
            owner_user_id=owner,
        )
    except Exception as exc:
        log.error("[2/6] ingest raised: %s", exc)
        return BuildReport(
            success=False,
            file_path=file_path,
            doc_id=doc_id,
            chroma_dir=chroma_dir,
            errors=[str(exc)],
            **_timing_fields(),
        )
    if ingest.status == IngestStatus.FAILED:
        return BuildReport(
            success=False,
            file_path=file_path,
            doc_id=doc_id,
            ingest=ingest,
            chroma_dir=chroma_dir,
            errors=list(ingest.errors) or ["ingest failed"],
            **_timing_fields(),
        )

    # [3] 清理
    ingest = await run_build_step(
        middlewares,
        "clean",
        step3_clean_text,
        build_ctx,
        ingest,
        file_path,
        cfg,
    )

    # [4] 元数据打标
    ingest = await run_build_step(
        middlewares,
        "metadata",
        step4_tag_metadata,
        build_ctx,
        ingest,
        file_path,
        cfg,
        extra_tags=extra_tags,
    )

    # [5][6] 切块 + 向量入库
    if index_service is None:
        index_service, chroma_dir = create_offline_index_service(
            data_dir,
            cfg,
            config_dir=config_dir,
            index_profile=index_profile,
        )

    async def _purge_and_prepare():
        await purge_superseded_same_filename(
            index_service,
            manifest,
            tenant_id,
            file_path,
            file_md5,
            owner_user_id=owner,
        )
        prev = None
        entry = manifest.get_entry(tenant_id, file_md5, owner_user_id=owner)
        if entry and cfg.embedding.enable_chunk_incremental:
            prev = entry.get("chunk_fingerprints")
        if force_reindex:
            full_delete = cfg.embedding.force_full_delete_on_reindex or not (
                cfg.embedding.enable_chunk_incremental
                and cfg.embedding.incremental_on_reindex
            )
            if full_delete:
                deleted = await index_service.delete_document(doc_id, tenant_id)
                if deleted:
                    log.info("[5/6] force-reindex 已删除旧索引 doc_id=%s", doc_id)
                prev = None
            else:
                log.info(
                    "[5/6] force-reindex 增量模式 doc_id=%s fingerprints=%d",
                    doc_id,
                    len(prev or {}),
                )
        return prev

    previous_fingerprints = await run_build_step(
        middlewares,
        "purge_reindex",
        _purge_and_prepare,
        build_ctx,
    )

    try:
        index_result = await run_build_step(
            middlewares,
            "chunk_embed_write",
            step5_chunk_embed_write,
            build_ctx,
            ingest,
            doc_id,
            tenant_id,
            cfg,
            index_service,
            index_profile,
            previous_fingerprints=previous_fingerprints,
        )
    except Exception as exc:
        log.error("[5/6] index failed: %s", exc)
        return BuildReport(
            success=False,
            file_path=file_path,
            doc_id=doc_id,
            ingest=ingest,
            chroma_dir=chroma_dir,
            errors=[str(exc)],
            **_timing_fields(),
        )

    await run_build_step(
        middlewares,
        "manifest",
        manifest.register,
        build_ctx,
        tenant_id,
        file_md5,
        doc_id=doc_id,
        source_path=str(file_path.resolve()),
        model_version=cfg.model_version,
        config_hash=config_hash,
        chunk_count=index_result.chunk_count,
        vectors_written=index_result.vectors_written,
        chunk_fingerprints=index_result.chunk_fingerprints,
        owner_user_id=owner,
    )
    timing = _timing_fields()
    log.info("=== OK %s (manifest updated) ===", file_path.name)
    return BuildReport(
        success=True,
        file_path=file_path,
        doc_id=doc_id,
        file_md5=file_md5,
        ingest=ingest,
        index=index_result,
        chroma_dir=chroma_dir,
        **timing,
    )


# ---------------------------------------------------------------------------
# CLI：批量调度
# ---------------------------------------------------------------------------


def _collect_files(target: Path, glob_pattern: str) -> List[Path]:
    if target.is_file():
        return [target]
    if not target.is_dir():
        raise FileNotFoundError(f"路径不存在: {target}")
    return sorted(target.glob(glob_pattern))


def _parse_index_profile(name: str) -> IndexProfile:
    return {
        "vector_only": IndexProfile.VECTOR_ONLY,
        "sql_sidecar": IndexProfile.SQL_SIDECAR,
        "graph_sidecar": IndexProfile.GRAPH_SIDECAR,
        "full": IndexProfile.FULL,
    }.get(name.lower(), IndexProfile.VECTOR_ONLY)


async def run_build(
    paths: List[Path],
    tenant_id: str,
    doc_id: Optional[str],
    data_dir: Path,
    config_dir: str,
    index_profile_name: str,
    skip_indexed: bool = True,
    force_reindex: bool = False,
    extra_tags: Optional[List[str]] = None,
    profile: Optional[str] = None,
    config_path: Optional[str] = None,
) -> int:
    cfg = step1_load_config(config_dir, config_path=config_path, profile=profile)
    ingest_port = build_offline_ingest_port(cfg)
    index_profile = _parse_index_profile(index_profile_name)
    index_service, chroma_dir = create_offline_index_service(
        data_dir,
        cfg,
        config_dir=config_dir,
        index_profile=index_profile,
    )
    manifest = IndexManifest.for_data_dir(data_dir)
    log.info("Chroma 目录: %s", chroma_dir)
    log.info("索引清单: %s (skip_indexed=%s)", data_dir / "indexed_by_md5.json", skip_indexed)

    ok = 0
    skipped = 0
    failed = 0
    for i, path in enumerate(paths):
        if doc_id and len(paths) == 1:
            fid = doc_id
        else:
            fid = doc_id_from_file_md5(file_md5_hex(path))
        report = await build_one_document(
            path,
            fid,
            tenant_id,
            data_dir,
            config_dir,
            index_profile,
            cfg=cfg,
            ingest_port=ingest_port,
            index_service=index_service,
            chroma_dir=chroma_dir,
            manifest=manifest,
            skip_indexed=skip_indexed,
            force_reindex=force_reindex,
            extra_tags=extra_tags,
            profile=profile,
            config_path=config_path,
        )
        if report.skipped:
            skipped += 1
            ok += 1
        elif report.success:
            ok += 1
        else:
            failed += 1
            log.error("FAIL %s: %s", path.name, report.errors)

    built = ok - skipped
    log.info(
        "完成 成功=%d (新建=%d 跳过=%d) 失败=%d 总计=%d → %s",
        ok,
        built,
        skipped,
        failed,
        len(paths),
        chroma_dir,
    )
    return 0 if failed == 0 else 1


async def run_rebuild_bm25(
    data_dir: Path,
    config_dir: str,
    tenant_id: str,
) -> int:
    n, path = rebuild_bm25_from_chroma(
        data_dir,
        config_dir=config_dir,
        tenant_id=tenant_id,
    )
    log.info("BM25 重建完成: %d chunks → %s", n, path)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="离线 RAG 建库（六步流程见本文件顶部与 build_one_document）"
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=str(DEFAULT_SCAN_PATH),
        help=f"源文件或目录（默认 {DEFAULT_SCAN_PATH}）",
    )
    parser.add_argument("--tenant", default="tenant1")
    parser.add_argument("--doc-id", default=None)
    parser.add_argument(
        "--data-dir",
        default=str(REPO_ROOT / "var" / "data" / "rag_offline"),
    )
    parser.add_argument(
        "--config-dir",
        default=str(REPO_ROOT / "config"),
    )
    parser.add_argument(
        "--profile",
        default=None,
        choices=["faq", "general", "contract"],
        help="建库 profile，加载 config/rag.{profile}.yml；缺省可由文件名自动推断",
    )
    parser.add_argument(
        "--index-profile",
        default="vector_only",
        choices=["vector_only", "sql_sidecar", "graph_sidecar", "full"],
    )
    parser.add_argument(
        "--glob",
        default=DEFAULT_SCAN_GLOB,
        help=f"目录扫描 glob（默认 {DEFAULT_SCAN_GLOB}）",
    )
    parser.add_argument(
        "--skip-indexed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="文件 MD5 已在 indexed_by_md5.json 中则跳过（默认开启）",
    )
    parser.add_argument(
        "--force-reindex",
        action="store_true",
        help="忽略 MD5 清单，强制重新建库",
    )
    parser.add_argument(
        "--tag",
        action="append",
        default=None,
        dest="extra_tags",
        help="建库时附加 metadata 标签（可重复；与规则打标合并）",
    )
    parser.add_argument(
        "--rebuild-bm25",
        action="store_true",
        help="从 Chroma 全量重建 BM25 索引（不跑建库）",
    )
    args = parser.parse_args()

    if args.rebuild_bm25:
        sys.exit(
            asyncio.run(
                run_rebuild_bm25(
                    Path(args.data_dir),
                    args.config_dir,
                    args.tenant,
                )
            )
        )

    target = Path(args.path).resolve()
    log.info("扫描路径: %s  glob=%s", target, args.glob)
    files = _collect_files(target, args.glob)
    if not files:
        log.error("未找到文件: %s", target)
        sys.exit(1)

    sys.exit(
        asyncio.run(
            run_build(
                files,
                args.tenant,
                args.doc_id,
                Path(args.data_dir),
                args.config_dir,
                args.index_profile,
                skip_indexed=args.skip_indexed,
                force_reindex=args.force_reindex,
                extra_tags=args.extra_tags,
                profile=args.profile,
            )
        )
    )


if __name__ == "__main__":
    main()
