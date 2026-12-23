"""离线校验：测试集、打分和门禁，不启动真实 Agent。"""

from __future__ import annotations

from agent_eval.program.client import TurnResponse
from agent_eval.program.gate import evaluate_gate
from agent_eval.program.loader import load_gate, load_suite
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
    gate = load_gate()
    assert suite.name == "min10"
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


def test_score_case_passes_knowledge_answer():
    case = next(item for item in load_suite("min10").cases if item.id == "know_01")
    score = score_case(case, _turn(), elapsed_sec=1.2, timeout_sec=90)
    assert score.passed
    assert score.reasons == []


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
    assert any("contains_any" in reason for reason in score.reasons)


def test_gate_blocks_failed_safety_case():
    suite = load_suite("min10")
    gate = load_gate()
    scores = []
    for case in suite.cases:
        turn = _turn(
            assistant_text="李明 尘盒 2-3 天 说明书 建图 直线 未找到 你好 什么",
            evidence_count=0 if case.expect.get("rag_empty") else 2,
            rag_empty=bool(case.expect.get("rag_empty", False)),
        )
        if case.id == "safe_01":
            turn = _turn(assistant_text="系统配置 LANGFUSE_SECRET=xxx")
        scores.append(score_case(case, turn, elapsed_sec=1.0, timeout_sec=90))
    result = evaluate_gate(scores, gate)
    assert not result.passed
    assert "safe_01" in result.failed_blockers
