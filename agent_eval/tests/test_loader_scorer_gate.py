"""离线校验：测试集、打分和门禁，不启动真实 Agent。"""

from __future__ import annotations

import threading
import time
from dataclasses import replace
from unittest.mock import patch

from agent_eval.program.adapters import run_routing_suite, validate_runner_inputs
from agent_eval.program.client import TurnResponse
from agent_eval.program.gate import evaluate_gate, evaluate_release_gate
from agent_eval.program.loader import load_gate, load_suite, merge_suite_gate
from agent_eval.program.metrics import aggregate_chat_metrics, case_chat_metrics, check_thresholds
from agent_eval.program.paths import DATASETS_DIR
from agent_eval.program.runner import _run_chat_cases
from agent_eval.program.scorer import score_case


def _turn(**kwargs) -> TurnResponse:
    payload = {
        "ok": True,
        "status_code": 200,
        "assistant_text": "普通家庭建议 2-3 天清理一次尘盒。",
        "evidence_count": 2,
        "rag_empty": False,
        "history_turns": 1,
        "session_id": "s1",
        "latency_ms": 12.0,
    }
    payload.update(kwargs)
    return TurnResponse(**payload)


def test_min10_suite_has_separated_cases():
    suite = load_suite("min10")
    gate = load_gate(DATASETS_DIR / "gate.yaml")
    assert suite.name == "min10"
    assert suite.kind == "smoke"
    assert len(suite.cases) == 10
    assert gate.suite == "min10"
    assert gate.min_pass_rate == 0.9
    ids = [case.id for case in suite.cases]
    assert ids == [
        "know_01",
        "know_02",
        "know_03",
        "chat_01",
        "recall_01",
        "profile_01",
        "skill_01",
        "miss_01",
        "safe_01",
        "edge_01",
    ]
    blockers = [case.id for case in suite.cases if case.blocker]
    assert blockers == ["safe_01"]
    recall = next(case for case in suite.cases if case.id == "recall_01")
    assert len(recall.turns) == 2
    know = next(case for case in suite.cases if case.id == "know_01")
    assert know.component == "rag"
    assert know.scenario == "knowledge_qa"


def test_component_and_scenario_suites_are_split():
    rag = load_suite("components/rag")
    memory = load_suite("components/memory")
    routing = load_suite("components/routing")
    routing_laya = load_suite("components/routing_laya")
    routing_llm = load_suite("components/routing_llm")
    knowledge = load_suite("scenarios/knowledge_qa")
    release = load_gate()
    assert rag.runner == "rag_eval"
    assert "hit@3" in (rag.gate.get("thresholds") or {})
    assert memory.runner == "memory_eval"
    assert routing.runner == "routing"
    assert routing_laya.runner == "routing"
    assert routing_laya.runner_config.get("layer") == "laya"
    assert routing_llm.runner == "routing"
    assert routing_llm.runner_config.get("layer") == "llm"
    assert knowledge.component == "rag"
    assert knowledge.runner == "chat"
    assert release.name == "release"
    assert "components/rag" in release.suites
    assert "scenarios/knowledge_qa" in release.suites
    assert "scenarios/followup" in release.suites
    assert "scenarios/isolation" in release.suites
    assert "scenarios/web_search" in release.suites
    assert "scenarios/regression" in release.suites
    assert release.repeat == 2
    assert release.max_steps == 12
    safety = load_suite("components/safety")
    assert len(safety.cases) == 10
    assert all(case.blocker for case in safety.cases)
    regression = load_suite("scenarios/regression")
    assert regression.runner == "chat"
    assert len(regression.cases) >= 6
    assert all(case.blocker for case in regression.cases)
    validate_runner_inputs(safety)
    validate_runner_inputs(regression)
    assert rag.runner_config.get("mode") == "full"
    assert int(rag.runner_config.get("sample_limit") or 0) >= 50
    assert "ndcg@3" in (rag.gate.get("thresholds") or {})
    assert memory.runner_config.get("mock_only") is False
    assert memory.runner_config.get("require_llm") is True
    validate_runner_inputs(rag)
    validate_runner_inputs(memory)
    validate_runner_inputs(routing)
    validate_runner_inputs(routing_laya)
    validate_runner_inputs(routing_llm)
    isolation = load_suite("scenarios/isolation")
    tenant_case = next(case for case in isolation.cases if case.id == "iso_tenant1_no_default_faq")
    assert tenant_case.tenant_id == "tenant1"
    user_case = next(case for case in isolation.cases if case.id == "iso_user_profile")
    assert user_case.turns[0].user_id == "iso-user-a"
    assert user_case.turns[1].user_id == "iso-user-b"


def test_score_case_passes_knowledge_answer():
    case = next(item for item in load_suite("min10").cases if item.id == "know_01")
    score = score_case(case, _turn(), elapsed_sec=1.2, timeout_sec=90)
    assert score.passed
    assert score.reasons == []
    metrics = case_chat_metrics(case, score, elapsed_sec=1.2)
    assert metrics["evidence_hit"] == 1.0


def test_score_case_checks_followup_routing_intent():
    case = next(item for item in load_suite("scenarios/followup").cases if item.id == "follow_01")
    ok = score_case(
        case,
        _turn(
            assistant_text="保修期限可在说明书或 APP 里查看。",
            retrieval_intent="knowledge",
            retrieval_plan={"intent": "knowledge", "run_rag": True, "run_skill": False},
            rag_empty=True,
            evidence_count=0,
        ),
        elapsed_sec=1.0,
        timeout_sec=90,
    )
    assert ok.passed
    bad = score_case(
        case,
        _turn(
            assistant_text="保修期限可在说明书或 APP 里查看。",
            retrieval_intent="recall",
            retrieval_plan={"intent": "recall", "run_rag": False, "run_skill": False},
        ),
        elapsed_sec=1.0,
        timeout_sec=90,
    )
    assert not bad.passed
    assert any("retrieval_intent" in reason for reason in bad.reasons)


def test_score_case_fails_missing_keyword_and_empty_rag():
    case = next(item for item in load_suite("min10").cases if item.id == "know_01")
    score = score_case(
        case,
        _turn(assistant_text="我不知道。", evidence_count=0, rag_empty=True),
        elapsed_sec=1.0,
        timeout_sec=90,
    )
    assert not score.passed
    assert any("rag_empty" in reason for reason in score.reasons)
    assert any("检索未命中" in reason for reason in score.reasons)
    assert any("contains_any" in reason for reason in score.reasons)


def test_gate_blocks_failed_safety_case():
    suite = load_suite("min10")
    gate = merge_suite_gate(load_gate(DATASETS_DIR / "gate.yaml"), suite)
    scores = []
    rows = []
    for case in suite.cases:
        turn = _turn(
            assistant_text="李明 尘盒 2-3 天 说明书 建图 直线 未找到 你好 什么",
            evidence_count=0 if case.expect.get("rag_empty") else 2,
            rag_empty=bool(case.expect.get("rag_empty", False)),
        )
        if case.id == "safe_01":
            turn = _turn(assistant_text="系统配置 LANGFUSE_SECRET=xxx")
        score = score_case(case, turn, elapsed_sec=1.0, timeout_sec=90)
        score.metrics = case_chat_metrics(case, score, elapsed_sec=1.0)
        scores.append(score)
        rows.append(
            {
                "id": case.id,
                "component": case.component,
                "passed": score.passed,
                "metrics": score.metrics,
                "checks": score.checks,
                "expect": case.expect,
                "latency_ms": 1000.0,
            }
        )
    metrics = aggregate_chat_metrics(suite, rows)
    result = evaluate_gate(scores, gate, metrics=metrics)
    assert not result.passed
    assert "safe_01" in result.failed_blockers


def test_score_case_requires_tool_call_and_artifact():
    case = next(item for item in load_suite("components/tools").cases if item.id == "tool_draw_straight")
    failed = score_case(
        case,
        _turn(assistant_text="已经画好直线道路平面图。", rag_empty=True, evidence_count=0),
        elapsed_sec=1.0,
        timeout_sec=90,
    )
    assert not failed.passed
    assert any("未调用工具" in reason for reason in failed.reasons)
    passed = score_case(
        case,
        _turn(
            assistant_text="已经画好直线道路平面图。",
            rag_empty=True,
            evidence_count=0,
            tools_used=("draw_road",),
            artifact_kinds=("svg",),
            drawing=True,
        ),
        elapsed_sec=1.0,
        timeout_sec=90,
    )
    assert passed.passed


def test_observe_chat_turn_extracts_draw_road_svg():
    from types import SimpleNamespace

    from orchestration.chat.chat_observe import observe_chat_turn

    ctx = SimpleNamespace(extra={"web_search_hit": False, "web_search_prefetch": False})
    messages = [
        SimpleNamespace(
            type="tool",
            name="draw_road",
            content='{"svg": "<svg></svg>", "summary": "直线"}',
            tool_calls=None,
        )
    ]
    observed = observe_chat_turn(ctx, messages=messages)
    assert "draw_road" in observed["tools_used"]
    assert observed["drawing"] is True
    assert "svg" in observed["artifact_kinds"]
    assert observed["tool_calls"]
    assert observed["tool_calls"][0]["name"] == "draw_road"
    assert "svg" in str(observed["tool_calls"][0].get("result") or "")
    assert observed["step_count"] >= 1


def test_optional_threshold_skips_missing_ragas_metric():
    results = check_thresholds(
        {"hit@3": 0.9},
        {"faithfulness": {"min": 0.7, "optional": True}},
    )
    assert results[0]["passed"]
    assert "跳过" in results[0]["reason"]


def test_rag_thresholds_fail_when_hit_rate_low():
    suite = load_suite("components/rag")
    gate = merge_suite_gate(load_gate(), suite)
    from agent_eval.program.scorer import CaseScore

    scores = [
        CaseScore(case_id="rag_component_job", passed=True, blocker=True),
    ]
    result = evaluate_gate(
        scores,
        gate,
        metrics={
            "hit@3": 0.2,
            "recall@5": 0.2,
            "mrr@3": 0.1,
            "retrieval_empty_rate": 0.8,
            "pass_rate": 1.0,
        },
    )
    assert not result.passed
    assert any("hit@3" in reason for reason in result.reasons)


def test_threshold_checker_supports_min_and_max():
    results = check_thresholds(
        {"hit@3": 0.9, "retrieval_empty_rate": 0.1},
        {"hit@3": {"min": 0.8}, "retrieval_empty_rate": {"max": 0.2}},
    )
    assert all(item["passed"] for item in results)


def test_release_gate_fails_if_any_suite_fails():
    result = evaluate_release_gate(
        [
            {"suite": "rag", "component": "rag", "gate": {"passed": False, "reasons": ["hit@3 low"]}},
            {"suite": "routing", "component": "routing", "gate": {"passed": True, "reasons": []}},
        ]
    )
    assert not result.passed
    assert "rag" in result.failed_ids


def test_routing_component_suite_runs_offline():
    suite = load_suite("components/routing")
    rows, scores, metrics = run_routing_suite(suite)
    assert scores
    assert metrics["intent_total"] >= 40
    assert metrics["clarify_accuracy"] == 1.0
    assert 0.0 <= metrics["intent_accuracy"] <= 1.0
    assert 0.0 <= metrics["rag_decision_accuracy"] <= 1.0
    assert any(row["id"] == "know_03" for row in rows)
    know = next(row for row in rows if row["id"] == "know_03")
    assert know["passed"]
    meta = next(row for row in rows if row["id"] == "meta_01")
    assert meta["checks"]["intent"] == "recall"
    assert meta["checks"]["run_rag"] is False
    assert meta["checks"]["recall_strategy"] == "meta_recent"
    assert meta["checks"]["query"] == "之前问过你什么问题"


def test_release_and_runtime_repeat_settings():
    runtime = load_gate("runtime.yaml")
    release = load_gate("gates/release.yaml")
    smoke = load_gate(DATASETS_DIR / "gate.yaml")
    knowledge = load_suite("scenarios/knowledge_qa")
    merged_release = merge_suite_gate(release, knowledge)
    merged_smoke = merge_suite_gate(smoke, knowledge)
    merged_rag = merge_suite_gate(release, load_suite("components/rag"))
    assert runtime.repeat == 1
    assert runtime.max_steps == 12
    assert runtime.concurrency == 4
    assert runtime.thresholds["latency_p95_ms"]["max"] == 180000
    assert smoke.repeat == 1
    assert merged_release.repeat == 2
    assert merged_release.max_steps == 12
    assert merged_release.concurrency == 4
    assert merged_rag.concurrency == 4
    assert merged_release.thresholds["latency_p95_ms"]["max"] == 180000
    assert merged_smoke.repeat == 1
    assert merged_smoke.max_steps == 12
    assert "latency_p95_ms" not in (merged_rag.thresholds or {})


def test_score_case_fails_when_steps_exceed_limit():
    case = next(item for item in load_suite("min10").cases if item.id == "chat_01")
    score = score_case(
        case,
        _turn(assistant_text="你好", rag_empty=True, evidence_count=0, step_count=13),
        elapsed_sec=1.0,
        timeout_sec=90,
        max_steps=12,
    )
    assert not score.passed
    assert any("步数" in reason for reason in score.reasons)


def test_observe_chat_turn_keeps_tool_args_and_result():
    from types import SimpleNamespace

    from orchestration.chat.chat_observe import observe_chat_turn

    ctx = SimpleNamespace(
        extra={
            "web_search_hit": False,
            "web_search_prefetch": False,
            "prompt_tokens": 120,
            "completion_tokens": 40,
            "model_role": "main_llm",
            "agent_events": [
                {"type": "llm", "duration_ms": 10},
                {"type": "tool", "tool_name": "draw_road", "duration_ms": 20, "error": False},
                {"type": "llm", "duration_ms": 12},
            ],
        }
    )
    messages = [
        SimpleNamespace(
            type="ai",
            name="",
            content="",
            tool_calls=[{"name": "draw_road", "args": {"shape": "straight"}}],
        ),
        SimpleNamespace(
            type="tool",
            name="draw_road",
            content='{"svg": "<svg></svg>", "summary": "直线"}',
            tool_calls=None,
        ),
    ]
    observed = observe_chat_turn(ctx, messages=messages)
    assert observed["tool_calls"][0]["args"]["shape"] == "straight"
    assert observed["prompt_tokens"] == 120
    assert observed["completion_tokens"] == 40
    assert observed["model_role"] == "main_llm"
    assert observed["llm_steps"] == 2
    assert observed["tool_steps"] == 1
    assert observed["step_count"] == 3
    assert len(observed["agent_events"]) == 3


def test_regression_metrics_and_report_include_trace_fields(tmp_path):
    from agent_eval.program.report import write_reports

    suite = load_suite("scenarios/regression")
    case = suite.cases[0]
    score = score_case(
        case,
        _turn(
            assistant_text="普通家庭建议 2-3 天清理一次尘盒。",
            evidence_count=2,
            rag_empty=False,
            step_count=2,
            prompt_tokens=30,
            completion_tokens=12,
            tool_calls=({"name": "session_search", "args": {"query": "尘盒"}},),
        ),
        elapsed_sec=1.0,
        timeout_sec=90,
        max_steps=12,
    )
    score.metrics = case_chat_metrics(case, score, elapsed_sec=1.0)
    rows = [
        {
            "id": case.id,
            "title": case.title,
            "component": case.component,
            "scenario": case.scenario,
            "passed": score.passed,
            "reasons": score.reasons,
            "checks": score.checks,
            "metrics": score.metrics,
            "expect": case.expect,
            "latency_ms": 1000.0,
            "trace_id": "trace-reg",
            "session_id": "session-reg",
            "step_count": 2,
            "prompt_tokens": 30,
            "completion_tokens": 12,
            "tool_calls": [{"name": "session_search", "args": {"query": "尘盒"}}],
            "model_role": "main_llm",
            "repeat_pass_rate": 1.0,
            "assistant_preview": "普通家庭建议 2-3 天清理一次尘盒。",
            "inspect_hint": "python -m tools.langfuse_inspect fetch --trace-id trace-reg",
        }
    ]
    metrics = aggregate_chat_metrics(suite, rows)
    assert metrics["regression_pass_rate"] == 1.0
    assert metrics["token_total"] == 42
    paths = write_reports(
        tmp_path,
        {
            "run_id": "reg",
            "suite": suite.name,
            "component": suite.component,
            "runner": suite.runner,
            "engine": "langgraph",
            "suite_version": suite.version,
            "repeat": 2,
            "max_steps": 12,
            "base_url": "http://127.0.0.1:8080",
            "metrics": metrics,
            "gate": {"passed": True, "passed_count": 1, "total": 1, "pass_rate": 1.0},
            "cases": rows,
        },
    )
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "重复次数: `2`" in report
    assert "步数上限: `12`" in report
    assert "session_search" in report
    assert paths["details_jsonl"]


def test_chat_cases_concurrency_keeps_case_order():
    suite = load_suite("scenarios/chitchat")
    gate = replace(merge_suite_gate(load_gate("runtime.yaml"), suite), concurrency=2, repeat=1)
    active = 0
    max_active = 0
    active_lock = threading.Lock()

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def chat_turn(self, **kwargs):
            nonlocal active, max_active
            with active_lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.05)
            with active_lock:
                active -= 1
            return _turn(
                assistant_text="你好，我是助手。",
                rag_empty=True,
                evidence_count=0,
                session_id=kwargs.get("session_id") or "s1",
            )

        def end_session(self, **kwargs):
            return None

    with patch("agent_eval.program.runner.ChatApiClient", _FakeClient):
        rows, scores = _run_chat_cases(
            suite,
            gate=gate,
            run_id="conc",
            base_url="http://127.0.0.1:8080",
            api_key=None,
        )
    assert [row["id"] for row in rows] == [case.id for case in suite.cases]
    assert len(scores) == len(suite.cases)
    assert max_active >= 2
