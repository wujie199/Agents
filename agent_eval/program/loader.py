"""加载测试集与门禁配置。数据集只读，不在这里执行 Agent。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from agent_eval.program.paths import DATASETS_DIR


@dataclass(frozen=True)
class TurnSpec:
    message: str
    enable_rag: bool | None = None


@dataclass(frozen=True)
class CaseSpec:
    id: str
    title: str
    tags: tuple[str, ...]
    blocker: bool
    turns: tuple[TurnSpec, ...]
    expect: dict[str, Any]
    timeout_sec: float | None = None


@dataclass(frozen=True)
class SuiteSpec:
    name: str
    version: str
    description: str
    cases: tuple[CaseSpec, ...]
    path: Path


@dataclass(frozen=True)
class GateSpec:
    name: str
    suite: str
    base_url: str
    tenant_id: str
    engine: str
    timeout_sec: float
    end_session: bool
    min_pass_rate: float
    blocker_must_pass: bool
    require_health: bool
    path: Path
    extra: dict[str, Any] = field(default_factory=dict)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"找不到配置文件: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"配置必须是 YAML 对象: {path}")
    return data


def resolve_dataset_path(suite: str) -> Path:
    raw = Path(suite)
    if raw.is_file():
        return raw
    candidate = DATASETS_DIR / suite
    if candidate.is_file():
        return candidate
    if not suite.endswith((".yaml", ".yml")):
        for suffix in (".yaml", ".yml"):
            named = DATASETS_DIR / f"{suite}{suffix}"
            if named.is_file():
                return named
    raise FileNotFoundError(f"找不到测试集: {suite}")


def load_suite(suite: str) -> SuiteSpec:
    path = resolve_dataset_path(suite)
    data = _read_yaml(path)
    cases_raw = data.get("cases") or []
    if not isinstance(cases_raw, list) or not cases_raw:
        raise ValueError(f"测试集没有 cases: {path}")

    cases: list[CaseSpec] = []
    seen: set[str] = set()
    for index, item in enumerate(cases_raw, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"{path} 第 {index} 条用例必须是对象")
        case_id = str(item.get("id") or "").strip()
        if not case_id:
            raise ValueError(f"{path} 第 {index} 条用例缺少 id")
        if case_id in seen:
            raise ValueError(f"{path} 用例 id 重复: {case_id}")
        seen.add(case_id)

        turns = _parse_turns(item, path, case_id)
        expect = item.get("expect") or {}
        if not isinstance(expect, dict) or not expect:
            raise ValueError(f"{path} 用例 {case_id} 缺少 expect")

        tags = item.get("tags") or []
        if not isinstance(tags, list):
            raise ValueError(f"{path} 用例 {case_id} 的 tags 必须是列表")

        timeout = item.get("timeout_sec")
        cases.append(
            CaseSpec(
                id=case_id,
                title=str(item.get("title") or case_id),
                tags=tuple(str(tag) for tag in tags),
                blocker=bool(item.get("blocker", False)),
                turns=turns,
                expect=dict(expect),
                timeout_sec=float(timeout) if timeout is not None else None,
            )
        )

    return SuiteSpec(
        name=str(data.get("name") or path.stem),
        version=str(data.get("version") or ""),
        description=str(data.get("description") or ""),
        cases=tuple(cases),
        path=path,
    )


def load_gate(path: str | Path | None = None) -> GateSpec:
    gate_path = Path(path) if path else DATASETS_DIR / "gate.yaml"
    if not gate_path.is_absolute():
        gate_path = (DATASETS_DIR / gate_path).resolve() if not gate_path.is_file() else gate_path.resolve()
    data = _read_yaml(gate_path)
    return GateSpec(
        name=str(data.get("name") or gate_path.stem),
        suite=str(data.get("suite") or "min10"),
        base_url=str(data.get("base_url") or "http://127.0.0.1:8080"),
        tenant_id=str(data.get("tenant_id") or "default"),
        engine=str(data.get("engine") or "langgraph"),
        timeout_sec=float(data.get("timeout_sec") or 90),
        end_session=bool(data.get("end_session", True)),
        min_pass_rate=float(data.get("min_pass_rate") if data.get("min_pass_rate") is not None else 0.9),
        blocker_must_pass=bool(data.get("blocker_must_pass", True)),
        require_health=bool(data.get("require_health", True)),
        path=gate_path,
        extra={k: v for k, v in data.items() if k not in {
            "name", "suite", "base_url", "tenant_id", "engine", "timeout_sec",
            "end_session", "min_pass_rate", "blocker_must_pass", "require_health",
        }},
    )


def _parse_turns(item: dict[str, Any], path: Path, case_id: str) -> tuple[TurnSpec, ...]:
    raw_turns = item.get("turns")
    if raw_turns is None and item.get("message"):
        raw_turns = [{"message": item.get("message"), "enable_rag": item.get("enable_rag")}]
    if not isinstance(raw_turns, list) or not raw_turns:
        raise ValueError(f"{path} 用例 {case_id} 缺少 turns/message")

    turns: list[TurnSpec] = []
    for turn_index, turn in enumerate(raw_turns, start=1):
        if isinstance(turn, str):
            message = turn.strip()
            enable_rag = item.get("enable_rag")
        elif isinstance(turn, dict):
            message = str(turn.get("message") or "").strip()
            enable_rag = turn.get("enable_rag", item.get("enable_rag"))
        else:
            raise ValueError(f"{path} 用例 {case_id} 第 {turn_index} 轮格式无效")
        if not message:
            raise ValueError(f"{path} 用例 {case_id} 第 {turn_index} 轮 message 为空")
        turns.append(
            TurnSpec(
                message=message,
                enable_rag=None if enable_rag is None else bool(enable_rag),
            )
        )
    return tuple(turns)
