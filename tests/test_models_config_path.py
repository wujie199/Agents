"""按统一 models.yml 选择模型配置。"""

import sys
from pathlib import Path

import pytest

from infra.model.config_path import coerce_models_config_path, resolve_models_config
from infra.model.registry import ModelRegistry
from knowledge.model_mount import DEFAULT_EMBEDDING_MODEL, DEFAULT_OCR_MODEL_ROOT


def test_resolve_models_config_uses_unified_file(tmp_path, monkeypatch):
    (tmp_path / "models.yml").write_text("instances: {}\n", encoding="utf-8")
    (tmp_path / "models.windows.yml").write_text("instances: {}\n", encoding="utf-8")
    monkeypatch.delenv("MODELS_CONFIG", raising=False)
    path = Path(resolve_models_config(tmp_path))
    assert path.name == "models.yml"


def test_resolve_models_config_env_override(tmp_path, monkeypatch):
    custom = tmp_path / "custom.yml"
    custom.write_text("instances: {}\n", encoding="utf-8")
    monkeypatch.setenv("MODELS_CONFIG", str(custom))
    assert Path(resolve_models_config(tmp_path)) == custom


def test_unified_models_file_keeps_macos_paths_as_source():
    root = Path(__file__).resolve().parents[1]
    mac = root / "config" / "models.yml"
    win = root / "config" / "models.windows.yml"
    assert mac.is_file()
    assert not win.exists()
    text = mac.read_text(encoding="utf-8")
    assert "/Volumes/wj/model" in text
    assert "Asyqozd1q1tf3" in text
    assert "Afpbi0eecgg21" in text
    assert "Atmropfyz6hxe" in text
    assert "rerank-v1" in text
    assert "bge-m3" not in text
    assert "ollama_chat" not in text
    assert "local_hf_chat" not in text


def test_missing_models_config_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("MODELS_CONFIG", raising=False)
    with pytest.raises(FileNotFoundError, match="models.yml"):
        resolve_models_config(tmp_path)


def test_windows_coerces_legacy_windows_file(monkeypatch):
    monkeypatch.delenv("MODELS_CONFIG", raising=False)
    path = Path(coerce_models_config_path("config/models.windows.yml"))
    assert path.name == "models.yml"


def test_keeps_standalone_tmp_models_yml(tmp_path, monkeypatch):
    models = tmp_path / "models.yml"
    models.write_text("instances: {}\n", encoding="utf-8")
    monkeypatch.delenv("MODELS_CONFIG", raising=False)
    assert Path(coerce_models_config_path(models)) == models


def test_windows_remaps_macos_volume_paths(monkeypatch):
    from infra.model.config_path import remap_macos_model_path

    monkeypatch.setattr("infra.model.config_path.sys.platform", "win32")
    monkeypatch.setattr("knowledge.model_mount.sys.platform", "win32")
    emb = remap_macos_model_path(
        "/Volumes/wj/model/embedding/bge-small-zh-v1.5",
        kind="embedding",
    )
    ocr = remap_macos_model_path("/Volumes/wj/model/ocr", kind="ocr")
    rerank = remap_macos_model_path(
        "/Volumes/wj/model/rerank/bge-reranker-base",
        kind="rerank",
    )
    assert emb is not None and "/Volumes/wj" not in emb
    assert ocr is not None and "/Volumes/wj" not in ocr
    assert rerank is not None and "/Volumes/wj" not in rerank
    assert "bge-small-zh-v1.5" in emb
    assert emb.replace("\\", "/").endswith("AI_coding/ocr/bge-small-zh-v1.5")
    assert ocr.replace("\\", "/").endswith("AI_coding/ocr")


def test_mac_registry_keeps_volume_paths():
    if sys.platform.startswith("win"):
        pytest.skip("Windows 运行时会改写 Mac 路径")
    reg = ModelRegistry(config_path="config/models.yml")
    assert (
        reg._profiles["embedding_bge"].model_path
        == "/Volumes/wj/model/embedding/bge-small-zh-v1.5"
    )
    assert reg._roles["main_llm"].profile == "qwen37_plus"


def test_windows_explicit_mac_path_still_uses_local_weights():
    if not sys.platform.startswith("win"):
        pytest.skip("仅 Windows 校验路径改写")
    reg = ModelRegistry(config_path="config/models.yml")
    assert str(reg._config_path).replace("\\", "/").endswith("models.yml")
    emb = reg._profiles["embedding_bge"].model_path or ""
    ocr = reg._profiles["ocr_paddle"].model_root or ""
    rerank = reg._profiles["rerank_bge"].model_path or ""
    assert "/Volumes/wj" not in emb
    assert "/Volumes/wj" not in ocr
    assert "/Volumes/wj" not in rerank
    assert "D:" in emb
    assert "D:" in ocr


def test_default_registry_loads_unified_config():
    reg = ModelRegistry()
    assert str(reg._config_path).replace("\\", "/").endswith("models.yml")
    assert "bge-small-zh-v1.5" in (reg._profiles["embedding_bge"].model_path or "")
    assert reg._roles["main_llm"].profile == "qwen37_plus"
    assert reg._roles["router_llm"].profile == "qwen36_flash"
    assert reg._roles["rerank"].profile == "rerank_glodon"
    assert reg._roles["rerank"].fallback_chain == ["rerank_bge"]
    if sys.platform.startswith("win"):
        assert "D:" in (reg._profiles["embedding_bge"].model_path or "")
    else:
        assert "/Volumes/wj/" in (reg._profiles["embedding_bge"].model_path or "")


def test_model_mount_defaults_match_os():
    if sys.platform.startswith("win"):
        assert "bge-small-zh-v1.5" in str(DEFAULT_EMBEDDING_MODEL)
        assert str(DEFAULT_OCR_MODEL_ROOT).replace("\\", "/").endswith("AI_coding/ocr")
    else:
        assert "/Volumes/wj/model" in str(DEFAULT_EMBEDDING_MODEL)
