# -*- coding: utf-8 -*-
"""LangGraph Checkpointer：MemorySaver / SQLite / PostgreSQL（与 L2 同库）。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional, TYPE_CHECKING

from memory.adapters.config_loader import load_memory_config
from memory.adapters.pg_conn import (
    build_postgres_conn_string,
    is_postgresql_archive,
)

if TYPE_CHECKING:
    from contracts.composition.run_context import RunContext

logger = logging.getLogger(__name__)

_CHECKPOINTER: Any = None
_PG_SAVER: Any = None
_PG_CM: Any = None
_SQLITE_SAVER: Any = None
_SQLITE_CM: Any = None
_LAST_BACKEND: str = "uninitialized"
_EPHEMERAL: bool = True

_INSTALL_HINT = (
    "pip install 'agents[langgraph]' "
    "或: pip install langgraph-checkpoint-sqlite aiosqlite"
)


def checkpointer_is_ephemeral() -> bool:
    """True 表示当前为 MemorySaver，进程重启后图状态丢失。"""
    return _EPHEMERAL


def checkpointer_backend_name() -> str:
    return _LAST_BACKEND


def get_chat_checkpointer(
    *,
    sqlite_path: Optional[str | Path] = None,
) -> Any:
    """返回 LangGraph BaseCheckpointSaver。优先 SQLite，否则 MemorySaver。"""
    global _CHECKPOINTER, _LAST_BACKEND, _EPHEMERAL

    if sqlite_path is not None:
        return _build_sqlite_checkpointer(str(sqlite_path))

    if _CHECKPOINTER is None:
        from langgraph.checkpoint.memory import MemorySaver

        _CHECKPOINTER = MemorySaver()
        _LAST_BACKEND = "memory"
        _EPHEMERAL = True
        logger.error(
            "LangGraph Checkpointer 使用 MemorySaver（无持久化路径）。"
            "会话图状态在进程重启后会丢失。建议配置 langgraph_checkpoint_path。"
        )
    return _CHECKPOINTER


def _build_sqlite_checkpointer(sqlite_path: str) -> Any:
    """同步侧：优先 Sync SqliteSaver；异步 CM 留给 async resolver。"""
    global _LAST_BACKEND, _EPHEMERAL

    path = Path(sqlite_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # 1) sync SqliteSaver（compile 时可直接用，无需 async with）
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
        import sqlite3

        conn = sqlite3.connect(str(path), check_same_thread=False)
        saver = SqliteSaver(conn)
        _LAST_BACKEND = "sqlite"
        _EPHEMERAL = False
        logger.info("LangGraph SqliteSaver 已启用 path=%s", path)
        return saver
    except ImportError:
        pass
    except Exception as exc:
        logger.warning("SqliteSaver 初始化失败，尝试其他后端: %s", exc)

    # 2) 仅安装了 aio 包时：无法在同步路径安全持有，回退 Memory 并 ERROR
    try:
        import langgraph.checkpoint.sqlite.aio  # noqa: F401

        logger.error(
            "检测到 langgraph.checkpoint.sqlite.aio，但同步入口无法持有 "
            "AsyncSqliteSaver。请改用 resolve_chat_checkpointer_async，"
            "或安装同步 SqliteSaver。当前回退 MemorySaver（重启丢状态）。%s",
            _INSTALL_HINT,
        )
    except ImportError:
        logger.error(
            "langgraph-checkpoint-sqlite 未安装，回退 MemorySaver（重启丢状态）。"
            "安装: %s",
            _INSTALL_HINT,
        )

    from langgraph.checkpoint.memory import MemorySaver

    _LAST_BACKEND = "memory"
    _EPHEMERAL = True
    return MemorySaver()


async def setup_sqlite_checkpointer(sqlite_path: str) -> Any:
    """异步初始化 AsyncSqliteSaver 并长期持有 CM（与 PG 同模式）。"""
    global _SQLITE_SAVER, _SQLITE_CM, _LAST_BACKEND, _EPHEMERAL
    if _SQLITE_SAVER is not None:
        return _SQLITE_SAVER

    path = Path(sqlite_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    except ImportError:
        return _build_sqlite_checkpointer(str(path))

    try:
        _SQLITE_CM = AsyncSqliteSaver.from_conn_string(str(path))
        _SQLITE_SAVER = await _SQLITE_CM.__aenter__()
        setup = getattr(_SQLITE_SAVER, "setup", None)
        if callable(setup):
            result = setup()
            if hasattr(result, "__await__"):
                await result
        _LAST_BACKEND = "sqlite_aio"
        _EPHEMERAL = False
        logger.info("LangGraph AsyncSqliteSaver 已启用 path=%s", path)
        return _SQLITE_SAVER
    except Exception as exc:
        logger.error(
            "AsyncSqliteSaver 初始化失败，回退同步/Memory: %s", exc
        )
        _SQLITE_CM = None
        _SQLITE_SAVER = None
        return _build_sqlite_checkpointer(str(path))


async def teardown_sqlite_checkpointer() -> None:
    global _SQLITE_SAVER, _SQLITE_CM
    if _SQLITE_CM is not None:
        try:
            await _SQLITE_CM.__aexit__(None, None, None)
        except Exception as exc:
            logger.debug("sqlite checkpointer teardown: %s", exc)
    _SQLITE_SAVER = None
    _SQLITE_CM = None


async def setup_postgres_checkpointer(conn_string: str) -> Any:
    """初始化 PostgreSQL Checkpointer（与 L2 共用 DSN）。"""
    global _PG_SAVER, _PG_CM, _LAST_BACKEND, _EPHEMERAL
    if _PG_SAVER is not None:
        return _PG_SAVER
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    _PG_CM = AsyncPostgresSaver.from_conn_string(conn_string)
    _PG_SAVER = await _PG_CM.__aenter__()
    await _PG_SAVER.setup()
    _LAST_BACKEND = "postgres"
    _EPHEMERAL = False
    logger.info("LangGraph AsyncPostgresSaver 已连接（与 L2 同库）")
    return _PG_SAVER


async def teardown_postgres_checkpointer() -> None:
    global _PG_SAVER, _PG_CM, _LAST_BACKEND, _EPHEMERAL
    if _PG_CM is not None:
        await _PG_CM.__aexit__(None, None, None)
    _PG_SAVER = None
    _PG_CM = None
    await teardown_sqlite_checkpointer()


def _memory_cfg_from_ctx(run_ctx: "RunContext") -> dict:
    extra = run_ctx.extra or {}
    summary = extra.get("memory_config_summary") or {}
    if summary.get("archive_backend"):
        cfg = load_memory_config()
        cfg["archive_backend"] = summary["archive_backend"]
        return cfg
    return load_memory_config()


def _annotate_ctx(run_ctx: Optional["RunContext"], cp: Any) -> Any:
    if run_ctx is not None and isinstance(getattr(run_ctx, "extra", None), dict):
        run_ctx.extra["langgraph_checkpointer_backend"] = _LAST_BACKEND
        run_ctx.extra["langgraph_checkpointer_ephemeral"] = _EPHEMERAL
    return cp


async def resolve_chat_checkpointer_async(
    run_ctx: Optional["RunContext"] = None,
) -> Any:
    """企业 PG：AsyncPostgresSaver 与 L2 archive 同 DSN；否则 SQLite aio。"""
    if run_ctx is None:
        return _annotate_ctx(run_ctx, get_chat_checkpointer())

    cfg = _memory_cfg_from_ctx(run_ctx)
    if is_postgresql_archive(cfg):
        conn = build_postgres_conn_string(cfg)
        if conn:
            try:
                cp = await setup_postgres_checkpointer(conn)
                return _annotate_ctx(run_ctx, cp)
            except Exception as exc:
                logger.warning(
                    "PostgreSQL checkpointer 初始化失败，回退 SQLite/Memory: %s",
                    exc,
                )

    path = _resolve_sqlite_path(run_ctx)
    if path:
        cp = await setup_sqlite_checkpointer(path)
        return _annotate_ctx(run_ctx, cp)

    return _annotate_ctx(run_ctx, resolve_chat_checkpointer(run_ctx))


def _resolve_sqlite_path(run_ctx: "RunContext") -> Optional[str]:
    extra = run_ctx.extra or {}
    explicit = extra.get("langgraph_checkpoint_path")
    if explicit:
        return str(explicit)
    relational = extra.get("relational")
    if relational is not None and hasattr(relational, "_db_path"):
        archive_path = Path(relational._db_path)
        return str(archive_path.parent / "langgraph_checkpoints.db")
    data_dir = extra.get("data_dir")
    if data_dir:
        return str(Path(data_dir) / "langgraph_checkpoints.db")
    return None


def resolve_chat_checkpointer(run_ctx: Optional["RunContext"] = None) -> Any:
    """
    同步解析：PG 已初始化则返回 _PG_SAVER；否则 SQLite 文件或 MemorySaver。
    """
    if _PG_SAVER is not None:
        return _annotate_ctx(run_ctx, _PG_SAVER)
    if _SQLITE_SAVER is not None:
        return _annotate_ctx(run_ctx, _SQLITE_SAVER)

    if run_ctx is None:
        return _annotate_ctx(run_ctx, get_chat_checkpointer())

    path = _resolve_sqlite_path(run_ctx)
    if path:
        return _annotate_ctx(run_ctx, get_chat_checkpointer(sqlite_path=path))

    return _annotate_ctx(run_ctx, get_chat_checkpointer())
