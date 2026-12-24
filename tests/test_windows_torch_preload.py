"""Windows 下 torch 需先于 pandas 加载；RAG 表格解析不得在导入期拉起 pandas。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from knowledge.torch_preload import preload_torch_for_windows

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_preload_torch_for_windows_is_noop_off_windows(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert preload_torch_for_windows() is False


def test_table_parsing_import_does_not_load_pandas():
    script = (
        "import sys; "
        f"sys.path.insert(0, r'{REPO_ROOT}'); "
        "import knowledge.rag.shared.table_parsing as tp; "
        "print('pandas_loaded', 'pandas' in sys.modules); "
        "print('has_getter', hasattr(tp, '_get_pandas'))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
        cwd=str(REPO_ROOT),
    )
    assert completed.returncode == 0, completed.stderr
    assert "pandas_loaded False" in completed.stdout


@pytest.mark.skipif(sys.platform != "win32", reason="仅 Windows 存在 c10.dll 初始化顺序问题")
def test_rag_package_import_then_torch_succeeds():
    script = (
        "import sys; "
        f"sys.path.insert(0, r'{REPO_ROOT}'); "
        "from knowledge.torch_preload import preload_torch_for_windows; "
        "preload_torch_for_windows(); "
        "import knowledge.rag; "
        "import torch; "
        "print('torch', torch.__version__)"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
        cwd=str(REPO_ROOT),
    )
    if completed.returncode != 0 and "No module named 'torch'" in (completed.stderr or ""):
        pytest.skip("当前解释器未安装 torch")
    assert completed.returncode == 0, completed.stderr
    assert "torch" in completed.stdout
