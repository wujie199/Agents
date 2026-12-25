"""Chat / Memory 配置精简与 deep merge 测试。"""

from pathlib import Path

from orchestration.chat.chat_config import (
    load_chat_config,
    load_chat_yaml_document,
    load_observability_config,
)
from memory.adapters.config_loader import load_memory_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = str(REPO_ROOT / "config")


def test_chat_production_profile_in_single_file():
    cfg = load_chat_config(CONFIG_DIR, profile="production")
    raw = load_chat_yaml_document(
        f"{CONFIG_DIR}/chat.yml",
        config_dir=CONFIG_DIR,
    )
    chat = raw.get("chat") or {}
    production = (chat.get("profiles") or {}).get("production") or {}
    assert production.get("max_history_turns") == 12
    assert production.get("rag_min_score") == 0.35
    assert cfg.max_history_turns == 12
    assert cfg.rag_min_score == 0.35


def test_load_chat_config_dev_profile():
    cfg = load_chat_config(CONFIG_DIR, profile="dev")
    assert cfg.remember_require_hitl is False
    assert cfg.rag_min_score == 0.55
    assert cfg.max_history_turns == 6
    assert cfg.enable_rag is True
    assert cfg.enable_memory_tools is True
    assert cfg.enable_skill_tools is True
    assert cfg.enable_l4_tools is True
    assert cfg.enable_web_search is True
    assert cfg.prefetch_web_search is True
    assert cfg.enable_road_tools is True
    assert cfg.web_search_policy == "on_weak"
    assert cfg.web_search_prefetch_max_results == 5
    assert cfg.rag_strong_min_score == 0.75
    assert cfg.rag_relevance_require_all_terms is True
    assert cfg.retrieval_laya_router is True
    assert cfg.retrieval_llm_router is True


def test_load_chat_config_production_profile():
    cfg = load_chat_config(CONFIG_DIR, profile="production")
    assert cfg.max_history_turns == 12
    assert cfg.rag_min_score == 0.35
    assert cfg.remember_require_hitl is True


def test_observability_qps_from_concurrency():
    obs = load_observability_config(CONFIG_DIR)
    assert obs.max_qps_per_tenant == 100
    assert obs.audit_persist is True


def test_slim_memory_yml_defaults(monkeypatch):
    monkeypatch.delenv("MEMORY_CONFIG", raising=False)
    cfg = load_memory_config(f"{CONFIG_DIR}/memory.yml")
    assert cfg.get("store_dir") == "var/data/memory_dev"
    assert cfg.get("enable_session_vector_index") is True
    assert cfg.get("enable_cold_archive") is True
    assert cfg.get("provider") == "file"
    assert cfg.get("retention_days") == 90
