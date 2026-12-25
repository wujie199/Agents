"""记忆配置路径解析。"""

from __future__ import annotations

import os
from pathlib import Path

from memory.adapters.config_loader import (
    ensure_memory_config_env,
    resolve_memory_config_path,
)


def test_resolve_production_uses_memory_yml(tmp_path):
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    (cfg_dir / "memory.yml").write_text("l1:\n  store_dir: x\n", encoding="utf-8")
    path = resolve_memory_config_path(str(cfg_dir), profile="production")
    assert path.endswith("memory.yml")


def test_memory_config_env_setdefault(tmp_path, monkeypatch):
    monkeypatch.delenv("MEMORY_CONFIG", raising=False)
    monkeypatch.delenv("MEMORY_PROFILE", raising=False)
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    (cfg_dir / "memory.yml").write_text("l1:\n  store_dir: x\n", encoding="utf-8")
    resolved = ensure_memory_config_env(str(cfg_dir), profile="production")
    assert resolved.endswith("memory.yml")
    assert os.environ.get("MEMORY_PROFILE") == "production"
    assert os.environ.get("MEMORY_CONFIG") in (None, "")
