"""项目 / 工作区摘要工具（自 DSH workspace_info 迁移）。"""

from __future__ import annotations

import os
from pathlib import Path


def _repo_root() -> Path:
    # infra/tools/builtins/workspace_info.py → repo root
    return Path(__file__).resolve().parents[3]


def workspace_info(detail: str = "brief") -> str:
    """返回项目根目录、工作区、skills 列表等摘要。

    当用户问「项目在哪 / 有哪些技能 / 工作区是什么」时，应先调用本工具再回答。
    detail: brief（默认）或 full。
    """
    level = (detail or "brief").strip().lower()
    root = Path(os.environ.get("AGENTS_PROJECT_ROOT") or _repo_root())
    workspace = Path(
        os.environ.get("AGENTS_WORKSPACE") or (root / "var" / "workspace")
    )
    skills_dir = Path(
        os.environ.get("AGENTS_SKILLS_DIR") or (root / "skills" / "published")
    )

    skills: list[str] = []
    try:
        skills = sorted(
            e.name for e in skills_dir.iterdir() if e.is_dir() and not e.name.startswith(".")
        )
    except OSError:
        skills = []

    lines = [
        "# workspace_info",
        f"- project_root: {root}",
        f"- workspace: {workspace}",
        f"- skills_dir: {skills_dir}",
        f"- skills: {', '.join(skills) if skills else '(none)'}",
    ]
    if level == "full":
        lines.extend(
            [
                f"- cwd: {Path.cwd()}",
                f"- python: {os.environ.get('VIRTUAL_ENV') or '(system)'}",
                "",
                "本工具由 infra.tools.builtins.workspace_info 注册。",
            ]
        )
    return "\n".join(lines)
