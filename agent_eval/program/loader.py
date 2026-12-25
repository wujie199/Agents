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
    tenant_id: str = ""
    user_id: str = ""


@dataclass(frozen=True)
class CaseSpec:
    id: str
    title: str
    tags: tuple[str, ...]
    blocker: bool
    turns: tuple[TurnSpec, ...]
    expect: dict[str, Any]
    timeout_sec: float | None = None
    component: str = ""
    scenario: str = ""
    metrics: tuple[str, ...] = ()
    tenant_id: str = ""
    user_id: str = ""
    repeat: int = 0


@dataclass(frozen=True)
class SuiteSpec:
    name: str
    version: str
    description: str
    cases: tuple[CaseSpec, ...]
    path: Path
    component: str = ""
    kind: str = "scenario"
    runner: str = "chat"
    runner_config: dict[str, Any] = field(default_factory=dict)
    gate: dict[str, Any] = field(default_factory=dict)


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
    suites: tuple[str, ...] = ()
    thresholds: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    repeat: int = 1
    max_steps: int = 0
    concurrency: int = 4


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
    runner = str(data.get("runner") or "chat")
    cases_raw = data.get("cases") or []
    if not isinstance(cases_raw, list):
        raise ValueError(f"测试集 cases 必须是列表: {path}")
    if runner == "chat" and not cases_raw:
        raise ValueError(f"测试集没有 cases: {path}")
    if not cases_raw:
        cases_raw = [
            {
                "id": f"{data.get('name') or path.stem}_job",
                "title": str(data.get("description") or path.stem),
                "component": data.get("component") or "",
                "turns": [{"message": f"{runner} job"}],
                "expect": {"nonempty": False},
            }
        ]

    default_component = str(data.get("component") or "")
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
        metrics_raw = item.get("metrics") or data.get("metrics") or []
        if metrics_raw and not isinstance(metrics_raw, list):
            raise ValueError(f"{path} 用例 {case_id} 的 metrics 必须是列表")
        cases.append(
            CaseSpec(
                id=case_id,
                title=str(item.get("title") or case_id),
                tags=tuple(str(tag) for tag in tags),
                blocker=bool(item.get("blocker", False)),
                turns=turns,
                expect=dict(expect),
                timeout_sec=float(timeout) if timeout is not None else None,
                component=str(item.get("component") or default_component),
                scenario=str(item.get("scenario") or data.get("name") or ""),
                metrics=tuple(str(name) for name in metrics_raw),
                tenant_id=str(item.get("tenant_id") or ""),
                user_id=str(item.get("user_id") or ""),
                repeat=int(item.get("repeat") or 0),
            )
        )

    runner_config = data.get("runner_config") or {}
    if not isinstance(runner_config, dict):
        raise ValueError(f"{path} 的 runner_config 必须是对象")
    suite_gate = data.get("gate") or {}
    if not isinstance(suite_gate, dict):
        raise ValueError(f"{path} 的 gate 必须是对象")

    return SuiteSpec(
        name=str(data.get("name") or path.stem),
        version=str(data.get("version") or ""),
        description=str(data.get("description") or ""),
        cases=tuple(cases),
        path=path,
        component=default_component,
        kind=str(data.get("kind") or "scenario"),
        runner=runner,
        runner_config=dict(runner_config),
        gate=dict(suite_gate),
    )


def default_gate_path() -> Path:
    release = DATASETS_DIR / "gates" / "release.yaml"
    if release.is_file():
        return release
    return DATASETS_DIR / "gate.yaml"


def resolve_gate_path(path: str | Path | None = None) -> Path:
    if not path:
        return default_gate_path()
    raw = Path(path)
    if raw.is_file():
        return raw.resolve()
    candidate = DATASETS_DIR / raw
    if candidate.is_file():
        return candidate.resolve()
    text = str(path)
    if not text.endswith((".yaml", ".yml")):
        for suffix in (".yaml", ".yml"):
            named = DATASETS_DIR / f"{text}{suffix}"
            if named.is_file():
                return named.resolve()
            rooted = Path(f"{text}{suffix}")
            if rooted.is_file():
                return rooted.resolve()
    raise FileNotFoundError(f"找不到门禁文件: {path}")


def is_release_target(name: str | None, gate: GateSpec) -> bool:
    aliases = {"release", "gates/release", "gates/release.yaml", "gates/release.yml"}
    if name and name.replace("\\", "/") in aliases:
        return True
    if name is None and gate.suites:
        return True
    return False


def load_gate(path: str | Path | None = None) -> GateSpec:
    gate_path = resolve_gate_path(path)
    data = _read_yaml(gate_path)
    runtime = {}
    runtime_path = DATASETS_DIR / "runtime.yaml"
    if runtime_path.is_file() and gate_path.resolve() != runtime_path.resolve():
        runtime = _read_yaml(runtime_path)

    def _pick(key: str, default: Any) -> Any:
        if key in data:
            return data[key]
        if key in runtime:
            return runtime[key]
        return default

    suites_raw = data.get("suites") or []
    if suites_raw and not isinstance(suites_raw, list):
        raise ValueError(f"{gate_path} 的 suites 必须是列表")
    thresholds = data.get("thresholds") or {}
    if thresholds and not isinstance(thresholds, dict):
        raise ValueError(f"{gate_path} 的 thresholds 必须是对象")

    known = {
        "name", "suite", "suites", "base_url", "tenant_id", "engine", "timeout_sec",
        "end_session", "min_pass_rate", "blocker_must_pass", "require_health",
        "thresholds", "repeat", "max_steps", "concurrency",
    }
    thresholds = dict(thresholds)
    if not thresholds and isinstance(runtime.get("thresholds"), dict):
        thresholds = dict(runtime.get("thresholds") or {})
    return GateSpec(
        name=str(data.get("name") or gate_path.stem),
        suite=str(data.get("suite") or ""),
        base_url=str(_pick("base_url", "http://127.0.0.1:8080")),
        tenant_id=str(_pick("tenant_id", "default")),
        engine=str(_pick("engine", "langgraph")),
        timeout_sec=float(_pick("timeout_sec", 180)),
        end_session=bool(_pick("end_session", True)),
        min_pass_rate=float(
            data.get("min_pass_rate")
            if data.get("min_pass_rate") is not None
            else 0.9
        ),
        blocker_must_pass=bool(data.get("blocker_must_pass", True)),
        require_health=bool(_pick("require_health", True)),
        path=gate_path,
        suites=tuple(str(item) for item in suites_raw),
        thresholds=dict(thresholds),
        extra={k: v for k, v in data.items() if k not in known},
        repeat=max(1, int(_pick("repeat", 1) or 1)),
        max_steps=int(_pick("max_steps", 0) or 0),
        concurrency=max(1, int(_pick("concurrency", 4) or 4)),
    )


def merge_suite_gate(runtime: GateSpec, suite: SuiteSpec) -> GateSpec:
    suite_gate = suite.gate or {}
    thresholds = dict(suite_gate.get("thresholds") or runtime.thresholds or {})
    runtime_thresholds = runtime.thresholds or {}
    if suite.runner == "chat" and "latency_p95_ms" in runtime_thresholds:
        thresholds.setdefault("latency_p95_ms", runtime_thresholds["latency_p95_ms"])
    return GateSpec(
        name=runtime.name,
        suite=suite.name,
        base_url=runtime.base_url,
        tenant_id=runtime.tenant_id,
        engine=runtime.engine,
        timeout_sec=runtime.timeout_sec,
        end_session=runtime.end_session,
        min_pass_rate=float(
            suite_gate.get("min_pass_rate")
            if suite_gate.get("min_pass_rate") is not None
            else runtime.min_pass_rate
        ),
        blocker_must_pass=bool(
            suite_gate.get("blocker_must_pass", runtime.blocker_must_pass)
        ),
        require_health=runtime.require_health,
        path=runtime.path,
        suites=(),
        thresholds=dict(thresholds),
        extra=dict(runtime.extra),
        repeat=max(1, int(suite_gate.get("repeat") or runtime.repeat or 1)),
        max_steps=int(suite_gate.get("max_steps") or runtime.max_steps or 0),
        concurrency=max(
            1,
            int(suite_gate.get("concurrency") or runtime.concurrency or 4),
        ),
    )


def _parse_turns(item: dict[str, Any], path: Path, case_id: str) -> tuple[TurnSpec, ...]:
    raw_turns = item.get("turns")
    if raw_turns is None and item.get("message"):
        raw_turns = [{"message": item.get("message")}]
    if not isinstance(raw_turns, list) or not raw_turns:
        raise ValueError(f"{path} 用例 {case_id} 缺少 turns/message")

    turns: list[TurnSpec] = []
    for turn_index, turn in enumerate(raw_turns, start=1):
        tenant_id = str(item.get("tenant_id") or "")
        user_id = str(item.get("user_id") or "")
        if isinstance(turn, str):
            message = turn.strip()
        elif isinstance(turn, dict):
            message = str(turn.get("message") or "").strip()
            tenant_id = str(turn.get("tenant_id") or tenant_id)
            user_id = str(turn.get("user_id") or user_id)
        else:
            raise ValueError(f"{path} 用例 {case_id} 第 {turn_index} 轮格式无效")
        if not message:
            raise ValueError(f"{path} 用例 {case_id} 第 {turn_index} 轮 message 为空")
        turns.append(
            TurnSpec(
                message=message,
                tenant_id=tenant_id,
                user_id=user_id,
            )
        )
    return tuple(turns)
