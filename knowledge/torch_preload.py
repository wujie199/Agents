"""Windows 下先加载 torch，避免 pandas 抢先初始化后 c10.dll 失败。"""

from __future__ import annotations

import sys


def preload_torch_for_windows() -> bool:
    """在导入 pandas / RAG 栈之前加载 torch。非 Windows 或未安装时直接返回。"""
    if sys.platform != "win32":
        return False
    if "torch" in sys.modules:
        return True
    try:
        import torch  # noqa: F401
    except Exception:
        return False
    return True
