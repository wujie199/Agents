"""列出可勾选的组件与场景套件，供 CLI 和 Web 评测台使用。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from agent_eval.program.loader import load_gate, load_suite
from agent_eval.program.paths import DATASETS_DIR

COMPONENT_LABELS = {
    "routing": "路由",
    "routing_laya": "Laya 路由",
    "routing_llm": "LLM 路由",
    "rag": "RAG",
    "memory": "记忆",
    "tools": "工具",
    "safety": "安全",
}
SCENARIO_LABELS = {
    "knowledge_qa": "知识问答",
    "recall": "回忆",
    "profile": "画像",
    "skill_draw": "画路",
    "clarify": "澄清",
    "chitchat": "寒暄",
    "isolation": "租户隔离",
    "web_search": "联网搜索",
    "regression": "故障回归",
    "followup": "多轮追问",
}


@dataclass(frozen=True)
class SuiteChoice:
    suite_id: str
    name: str
    kind: str
    component: str
    runner: str
    description: str
    case_count: int
    label: str


def _yaml_ids(folder: Path) -> list[str]:
    if not folder.is_dir():
        return []
    names: list[str] = []
    for path in sorted(folder.glob("*.yaml")) + sorted(folder.glob("*.yml")):
        if path.name.startswith("."):
            continue
        names.append(path.stem)
    # keep first occurrence if both .yaml and .yml exist
    seen: set[str] = set()
    ordered: list[str] = []
    for name in names:
        if name in seen:
            continue
        seen.add(name)
        ordered.append(name)
    return ordered


def _release_order() -> list[str]:
    try:
        gate = load_gate()
    except Exception:
        return []
    return [str(item).replace("\\", "/") for item in gate.suites]


def _sort_ids(kind_prefix: str, names: list[str]) -> list[str]:
    preferred = [
        item.split("/", 1)[1]
        for item in _release_order()
        if item.startswith(f"{kind_prefix}/") and "/" in item
    ]
    rank = {name: index for index, name in enumerate(preferred)}
    return sorted(names, key=lambda name: (rank.get(name, 10_000), name))


def _label_for(kind: str, suite_name: str, component: str) -> str:
    if kind == "component":
        title = COMPONENT_LABELS.get(suite_name) or COMPONENT_LABELS.get(
            component or suite_name, suite_name
        )
    else:
        title = SCENARIO_LABELS.get(suite_name, suite_name)
    folder = "scenarios" if kind == "scenario" else "components"
    return f"{title}（{folder}/{suite_name}）"


def _choice_from_suite(suite_id: str) -> SuiteChoice:
    suite = load_suite(suite_id)
    kind = "component" if suite_id.startswith("components/") else "scenario"
    stem = suite_id.split("/", 1)[-1]
    return SuiteChoice(
        suite_id=suite_id,
        name=suite.name,
        kind=kind,
        component=suite.component,
        runner=suite.runner,
        description=suite.description,
        case_count=len(suite.cases),
        label=_label_for(kind, stem, suite.component),
    )


def list_component_choices() -> list[SuiteChoice]:
    names = _sort_ids("components", _yaml_ids(DATASETS_DIR / "components"))
    return [_choice_from_suite(f"components/{name}") for name in names]


def list_scenario_choices() -> list[SuiteChoice]:
    names = _sort_ids("scenarios", _yaml_ids(DATASETS_DIR / "scenarios"))
    return [_choice_from_suite(f"scenarios/{name}") for name in names]


def list_catalog() -> dict[str, list[SuiteChoice]]:
    return {
        "components": list_component_choices(),
        "scenarios": list_scenario_choices(),
    }


def resolve_suite_ids(
    component_labels: list[str] | None,
    scenario_labels: list[str] | None,
) -> list[str]:
    catalog = list_catalog()
    by_label = {
        item.label: item.suite_id
        for group in catalog.values()
        for item in group
    }
    by_id = {
        item.suite_id: item.suite_id
        for group in catalog.values()
        for item in group
    }
    selected: list[str] = []
    for raw in list(component_labels or []) + list(scenario_labels or []):
        key = str(raw or "").strip()
        suite_id = by_label.get(key) or by_id.get(key)
        if not suite_id:
            raise ValueError(f"未知评测项: {key}")
        if suite_id not in selected:
            selected.append(suite_id)
    order = _release_order()
    rank = {name: index for index, name in enumerate(order)}
    selected.sort(key=lambda item: (rank.get(item, 10_000), item))
    return selected
