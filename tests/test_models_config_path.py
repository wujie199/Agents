"""按操作系统选择 models 配置。"""

import sys
from pathlib import Path

import pytest

from infra.model.config_path import coerce_models_config_path, resolve_models_config
from infra.model.registry import ModelRegistry
from knowledge.model_mount import DEFAULT_EMBEDDING_MODEL, DEFAULT_OCR_MODEL_ROOT


def test_resolve_models_config_windows(tmp_path, monkeypatch):
    (tmp_path / "models.yml").write_text("instances: {}\n", encoding="utf-8")
    (tmp_path / "models.windows.yml").write_text("instances: {}\n", encoding="utf-8")
    monkeypatch.delenv("MODELS_CONFIG", raising=False)
    monkeypatch.setattr("infra.model.config_path.sys.platform", "win32")
    path = Path(resolve_models_config(tmp_path))
    assert path.name == "models.windows.yml"


def test_resolve_models_config_mac(tmp_path, monkeypatch):
    (tmp_path / "models.yml").write_text("instances: {}\n", encoding="utf-8")
    (tmp_path / "models.windows.yml").write_text("instances: {}\n", encoding="utf-8")
    monkeypatch.delenv("MODELS_CONFIG", raising=False)
    monkeypatch.setattr("infra.model.config_path.sys.platform", "darwin")
    path = Path(resolve_models_config(tmp_path))
    assert path.name == "models.yml"


def test_resolve_models_config_env_override(tmp_path, monkeypatch):
    custom = tmp_path / "custom.yml"
    custom.write_text("instances: {}\n", encoding="utf-8")
    monkeypatch.setenv("MODELS_CONFIG", str(custom))
    monkeypatch.setattr("infra.model.config_path.sys.platform", "win32")
    assert Path(resolve_models_config(tmp_path)) == custom


def test_windows_models_file_points_to_local_weights():
    root = Path(__file__).resolve().parents[1]
    win = root / "config" / "models.windows.yml"
    mac = root / "config" / "models.yml"
    assert win.is_file()
    assert mac.is_file()
    win_text = win.read_text(encoding="utf-8")
    mac_text = mac.read_text(encoding="utf-8")
    assert "D:/AI_coding/ocr/bge-small-zh-v1.5" in win_text
    assert "D:/AI_coding/ocr" in win_text
    assert "/Volumes/wj/model" in mac_text
    assert "D:/AI_coding/ocr" not in mac_text


def test_windows_missing_config_does_not_fallback_to_mac(tmp_path, monkeypatch):
    (tmp_path / "models.yml").write_text("instances: {}\n", encoding="utf-8")
    monkeypatch.delenv("MODELS_CONFIG", raising=False)
    monkeypatch.setattr("infra.model.config_path.sys.platform", "win32")
    with pytest.raises(FileNotFoundError, match="models.windows.yml"):
        resolve_models_config(tmp_path)


def test_windows_coerces_mac_models_yml(monkeypatch):
    monkeypatch.delenv("MODELS_CONFIG", raising=False)
    monkeypatch.setattr("infra.model.config_path.sys.platform", "win32")
    path = Path(coerce_models_config_path("config/models.yml"))
    assert path.name == "models.windows.yml"


def test_windows_keeps_standalone_tmp_models_yml(tmp_path, monkeypatch):
    models = tmp_path / "models.yml"
    models.write_text("instances: {}\n", encoding="utf-8")
    monkeypatch.delenv("MODELS_CONFIG", raising=False)
    monkeypatch.setattr("infra.model.config_path.sys.platform", "win32")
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
    assert emb is not None and "/Volumes/wj" not in emb
    assert ocr is not None and "/Volumes/wj" not in ocr
    assert "bge-small-zh-v1.5" in emb
    assert emb.replace("\\", "/").endswith("AI_coding/ocr/bge-small-zh-v1.5")
    assert ocr.replace("\\", "/").endswith("AI_coding/ocr")


def test_mac_registry_keeps_volume_paths():
    if sys.platform.startswith("win"):
        pytest.skip("Windows 运行时不加载 Mac models.yml")
    reg = ModelRegistry(config_path="config/models.yml")
    assert (
        reg._profiles["embedding_bge"].model_path
        == "/Volumes/wj/model/embedding/bge-small-zh-v1.5"
    )
    assert reg._roles["main_llm"].profile == "dashscope_chat"


def test_windows_explicit_mac_path_still_uses_local_config():
    if not sys.platform.startswith("win"):
        pytest.skip("仅 Windows 校验不会强制走 Mac 配置")
    reg = ModelRegistry(config_path="config/models.yml")
    assert "models.windows.yml" in str(reg._config_path).replace("\\", "/")
    emb = reg._profiles["embedding_bge"].model_path or ""
    ocr = reg._profiles["ocr_paddle"].model_root or ""
    assert "/Volumes/wj" not in emb
    assert "/Volumes/wj" not in ocr
    assert "D:" in emb
    assert "D:" in ocr


def test_default_registry_loads_os_config():
    reg = ModelRegistry()
    if sys.platform.startswith("win"):
        assert "models.windows.yml" in str(reg._config_path).replace("\\", "/")
        assert "bge-small-zh-v1.5" in (reg._profiles["embedding_bge"].model_path or "")
        assert "D:" in (reg._profiles["embedding_bge"].model_path or "")
    else:
        assert str(reg._config_path).replace("\\", "/").endswith("models.yml")
        assert "/Volumes/wj/" in (reg._profiles["embedding_bge"].model_path or "")


def test_model_mount_defaults_match_os():
    if sys.platform.startswith("win"):
        assert "bge-small-zh-v1.5" in str(DEFAULT_EMBEDDING_MODEL)
        assert str(DEFAULT_OCR_MODEL_ROOT).replace("\\", "/").endswith("AI_coding/ocr")
    else:
        assert "/Volumes/wj/model" in str(DEFAULT_EMBEDDING_MODEL)
