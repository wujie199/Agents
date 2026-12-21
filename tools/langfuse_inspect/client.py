# -*- coding: utf-8 -*-
"""Langfuse 客户端初始化（复用项目 langfuse.env）。"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

from langfuse import Langfuse

_REPO_ROOT = Path(__file__).resolve().parents[2]


def repo_root() -> Path:
    return _REPO_ROOT


def init_env(repo_root_path: Optional[str | Path] = None) -> None:
    root = Path(repo_root_path) if repo_root_path else _REPO_ROOT
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from infra.infrastructure.observability.langfuse_config import (
        init_langfuse_from_files,
        langfuse_credentials_configured,
        resolve_langfuse_base_url,
    )

    init_langfuse_from_files(str(root))
    if not langfuse_credentials_configured():
        raise RuntimeError(
            "未配置 LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY。"
            "请复制 config/langfuse.env.example → config/langfuse.env 并填入 Key。"
        )
    _ = resolve_langfuse_base_url()


def create_client(repo_root_path: Optional[str | Path] = None) -> Langfuse:
    init_env(repo_root_path)
    return Langfuse()
