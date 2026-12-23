"""仓库与 agent_eval 目录定位。"""

from __future__ import annotations

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_ROOT.parent
DATASETS_DIR = PACKAGE_ROOT / "datasets"
RESULTS_DIR = PACKAGE_ROOT / "results"
