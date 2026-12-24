"""仓库与 agent_eval 目录定位。"""

from __future__ import annotations

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_ROOT.parent
DATASETS_DIR = PACKAGE_ROOT / "datasets"
RESULTS_DIR = PACKAGE_ROOT / "results"
CANDIDATES_DIR = RESULTS_DIR / "candidates"
DEFAULT_AUDIT_DIR = REPO_ROOT / "var" / "data" / "audit"
GOLDEN_DIR = DATASETS_DIR / "golden"
RAG_GOLDEN_PATH = GOLDEN_DIR / "rag" / "test_docs_merged.jsonl"
MEMORY_GOLDEN_DIR = GOLDEN_DIR / "memory"
ROUTING_GOLDEN_PATH = GOLDEN_DIR / "routing" / "routing_golden.yml"
