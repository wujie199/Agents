# -*- coding: utf-8 -*-
"""RAG YAML 加载：统一 config/rag.yml 及内部 profiles。"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

import yaml

logger = logging.getLogger(__name__)

RAG_PROFILES = frozenset({"faq", "contract", "general"})
RAG_OVERLAY_PROFILES = RAG_PROFILES | frozenset({"production"})
# 兼容旧名
RAG_PIPELINE_PROFILES = RAG_PROFILES

_LEGACY_PROFILE_PREFIX = "rag_pipeline."
_NEW_PROFILE_PREFIX = "rag."


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def rag_base_path(config_dir: str | Path = "config") -> Path:
    return Path(config_dir) / "rag.yml"


def load_rag_base_yaml(config_dir: str | Path = "config") -> dict[str, Any]:
    """加载 config/rag.yml（含 metadata.rules、scenarios、eval 等共享段）。"""
    return _read_yaml(rag_base_path(config_dir))


def infer_rag_profile_from_path(config_path: str | Path) -> Optional[str]:
    """从旧文件名 rag.faq.yml / rag_pipeline.faq.yml 推断 profile。"""
    name = Path(config_path).name.lower()
    for prefix in (_NEW_PROFILE_PREFIX, _LEGACY_PROFILE_PREFIX):
        if name.startswith(prefix) and name.endswith(".yml"):
            key = name[len(prefix) : -4]
            if key in RAG_OVERLAY_PROFILES:
                return key
    return None


def _normalize_profile(profile: Optional[str]) -> Optional[str]:
    if not profile:
        return None
    key = profile.lower().strip()
    if key not in RAG_OVERLAY_PROFILES:
        raise ValueError(
            f"未知 profile: {profile!r}，可选: {', '.join(sorted(RAG_OVERLAY_PROFILES))}"
        )
    return key


def resolve_rag_config_path(
    config_dir: str = "config",
    profile: Optional[str] = None,
) -> str:
    """解析 RAG YAML 路径：profile 校验后仍返回 rag.yml；RAG_CONFIG 可覆盖。"""
    base = Path(config_dir)
    if profile:
        _normalize_profile(profile)
        rag_path = base / "rag.yml"
        if rag_path.is_file():
            return str(rag_path)

    for env_key in ("RAG_CONFIG", "RAG_PIPELINE_CONFIG"):
        env_path = os.environ.get(env_key)
        if env_path:
            return env_path

    rag_path = base / "rag.yml"
    if rag_path.is_file():
        return str(rag_path)
    legacy = base / "rag_pipeline.yml"
    if legacy.is_file():
        logger.warning("使用已废弃的 config/rag_pipeline.yml，请迁移至 config/rag.yml")
        return str(legacy)
    return str(rag_path)


def resolve_rag_pipeline_config_path(
    config_dir: str = "config",
    profile: Optional[str] = None,
) -> str:
    """兼容旧 API。"""
    return resolve_rag_config_path(config_dir, profile)


def merge_metadata_from_base(
    metadata_raw: dict[str, Any],
    base_raw: dict[str, Any],
) -> dict[str, Any]:
    """profile 未内嵌 rules 时，从 rag.yml 继承 metadata.rules。"""
    merged = dict(metadata_raw)
    base_meta = dict(base_raw.get("metadata") or {})
    if not merged.get("rules") and base_meta.get("rules"):
        merged["rules"] = base_meta["rules"]
    if not merged.get("extension_tags") and base_meta.get("extension_tags"):
        merged["extension_tags"] = base_meta["extension_tags"]
    return merged


def deep_merge_rag_config(
    base: dict[str, Any],
    overlay: dict[str, Any],
) -> dict[str, Any]:
    """rag.yml 基座 + profile 增量：嵌套 dict 递归合并，标量/列表以 overlay 为准。"""
    result = dict(base)
    for key, overlay_val in overlay.items():
        if key == "profiles":
            continue
        base_val = result.get(key)
        if isinstance(overlay_val, dict) and isinstance(base_val, dict):
            result[key] = deep_merge_rag_config(base_val, overlay_val)
        else:
            result[key] = overlay_val
    return result


def _is_rag_base_document(path: Path) -> bool:
    return path.name in ("rag.yml", "rag_pipeline.yml")


def apply_rag_profile(
    raw: dict[str, Any],
    profile: Optional[str],
    *,
    profiles_source: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    key = _normalize_profile(profile) if profile else None
    if not key:
        merged = dict(raw)
        merged.pop("profiles", None)
        return merged
    source = profiles_source if profiles_source is not None else raw
    profiles = source.get("profiles") or raw.get("profiles") or {}
    overlay = profiles.get(key)
    if not isinstance(overlay, dict):
        raise FileNotFoundError(f"profile 配置不存在: rag.yml profiles.{key}")
    merged = deep_merge_rag_config(raw, overlay)
    merged.pop("profiles", None)
    return merged


def load_rag_yaml_document(
    config_path: str | Path,
    *,
    config_dir: str = "config",
    profile: Optional[str] = None,
) -> dict[str, Any]:
    """加载 RAG 配置：基座 + 内部 profile；兼容旧拆分文件。"""
    path = Path(config_path)
    raw = _read_yaml(path)
    base_raw = load_rag_base_yaml(config_dir)
    legacy_profile = infer_rag_profile_from_path(path)

    if not raw and legacy_profile:
        logger.warning(
            "配置文件 %s 已废弃，改用 config/rag.yml profiles.%s",
            path.name,
            legacy_profile,
        )
        raw = dict(base_raw)

    if _is_rag_base_document(path) or not base_raw:
        merged = dict(raw or base_raw)
    elif raw:
        merged = deep_merge_rag_config(base_raw, raw)
    else:
        merged = dict(base_raw)

    overlay_key = profile or legacy_profile or os.environ.get("RAG_PROFILE")
    return apply_rag_profile(merged, overlay_key, profiles_source=base_raw or merged)


def load_rag_eval_section(config_dir: str | Path = "config") -> dict[str, Any]:
    """从 rag.yml 读取 eval 段；兼容旧 rag_eval.yml。"""
    base = load_rag_base_yaml(config_dir)
    eval_raw = dict(base.get("eval") or {})
    if eval_raw:
        return eval_raw

    legacy_path = Path(config_dir) / "rag_eval.yml"
    if legacy_path.is_file():
        logger.warning("使用已废弃的 config/rag_eval.yml，请迁移至 config/rag.yml 的 eval 段")
        legacy = _read_yaml(legacy_path)
        return {
            "generation": legacy.get("generation") or {},
            "judge": legacy.get("judge") or {},
            "roles": legacy.get("roles") or {},
            "metrics": legacy.get("metrics") or {},
            "output": legacy.get("output") or {},
        }
    return {}


def load_rag_scenarios_section(config_dir: str | Path = "config") -> dict[str, Any]:
    """从 rag.yml 读取 scenarios；兼容旧 scenarios.yml。"""
    base = load_rag_base_yaml(config_dir)
    scenarios_raw = dict(base.get("scenarios") or {})
    if scenarios_raw:
        items = scenarios_raw.get("items") or scenarios_raw.get("scenarios") or {}
        return {
            "default_scenario": scenarios_raw.get("default_scenario"),
            "scenarios": items,
        }

    legacy_path = Path(config_dir) / "scenarios.yml"
    if legacy_path.is_file():
        logger.warning("使用已废弃的 config/scenarios.yml，请迁移至 config/rag.yml 的 scenarios 段")
        legacy = _read_yaml(legacy_path)
        if "scenarios" not in legacy:
            legacy["scenarios"] = {}
        return legacy
    return {"scenarios": {}, "default_scenario": None}


def load_rag_chroma_section(config_dir: str | Path = "config") -> dict[str, Any]:
    """从 rag.yml storage 段读取 Chroma 配置；兼容旧 chroma.yml。"""
    base = load_rag_base_yaml(config_dir)
    storage = dict(base.get("storage") or {})
    chroma = dict(storage.get("chroma") or {})
    legacy_storage = dict(storage.get("legacy") or {})
    merged = {**legacy_storage, **chroma}

    legacy_path = Path(config_dir) / "chroma.yml"
    if legacy_path.is_file() and not merged:
        logger.warning("使用已废弃的 config/chroma.yml，请迁移至 config/rag.yml 的 storage 段")
        merged = _read_yaml(legacy_path)
    return merged
