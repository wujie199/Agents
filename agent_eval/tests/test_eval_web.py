"""离线校验评测目录、多选 dry-run 和页面渲染，不启动真实 Agent。"""

from __future__ import annotations

from agent_eval.program.catalog import list_catalog, resolve_suite_ids
from agent_eval.program.runner import run_selected_suites
from interfaces.web.eval_app import (
    case_table,
    render_metrics,
    render_verdict,
    routing_table,
    suite_table,
)


def test_catalog_lists_release_components_and_scenarios():
    catalog = list_catalog()
    component_ids = [item.suite_id for item in catalog["components"]]
    scenario_ids = [item.suite_id for item in catalog["scenarios"]]
    assert component_ids[:5] == [
        "components/routing",
        "components/rag",
        "components/memory",
        "components/tools",
        "components/safety",
    ]
    assert "scenarios/knowledge_qa" in scenario_ids
    assert "scenarios/regression" in scenario_ids
    assert all(item.label for item in catalog["components"] + catalog["scenarios"])


def test_resolve_suite_ids_keeps_release_order():
    catalog = list_catalog()
    rag = next(item.label for item in catalog["components"] if item.suite_id == "components/rag")
    knowledge = next(
        item.label for item in catalog["scenarios"] if item.suite_id == "scenarios/knowledge_qa"
    )
    routing = next(
        item.label for item in catalog["components"] if item.suite_id == "components/routing"
    )
    selected = resolve_suite_ids([rag, routing], [knowledge])
    assert selected == [
        "components/routing",
        "components/rag",
        "scenarios/knowledge_qa",
    ]


def test_selected_suites_dry_run_emits_progress():
    events: list[dict] = []
    payload = run_selected_suites(
        ["components/routing", "scenarios/chitchat"],
        dry_run=True,
        run_id="web-dry",
        on_event=events.append,
    )
    assert payload["dry_run"] is True
    assert payload["case_count"] >= 2
    types = [item["type"] for item in events]
    assert types[0] == "run_started"
    assert "suite_validated" in types
    assert types[-1] == "run_finished"
    table = suite_table(payload)
    assert len(table) == 2
    assert "校验通过" in render_verdict(payload)


def test_render_metrics_and_cases_from_payload():
    payload = {
        "run_id": "demo",
        "suites": [
            {
                "suite": "knowledge_qa",
                "suite_id": "scenarios/knowledge_qa",
                "component": "rag",
                "kind": "scenario",
                "runner": "chat",
                "metrics": {
                    "pass_rate": 0.8571,
                    "evidence_hit_rate": 1.0,
                    "latency_p95_ms": 40516.7,
                },
                "gate": {
                    "passed": False,
                    "passed_count": 6,
                    "total": 7,
                    "pass_rate": 0.8571,
                    "reasons": ["通过率 86% 低于门槛 90%"],
                    "thresholds": [
                        {
                            "name": "pass_rate",
                            "actual": 0.8571,
                            "min": 0.9,
                            "max": None,
                            "passed": False,
                        }
                    ],
                },
            }
        ],
        "cases": [
            {
                "suite": "knowledge_qa",
                "id": "miss_01",
                "title": "库外问题",
                "passed": False,
                "latency_ms": 1200,
                "reasons": ["未拒答"],
                "trace_id": "ae-demo",
                "assistant_preview": "根据资料……",
            }
        ],
        "gate": {
            "passed": False,
            "passed_count": 0,
            "total": 1,
            "pass_rate": 0.0,
            "reasons": ["rag/knowledge_qa: 通过率 86% 低于门槛 90%"],
        },
    }
    metrics_md = render_metrics(payload)
    assert "pass_rate" in metrics_md
    assert "40516.7000" in metrics_md
    assert suite_table(payload)[0][4] == "失败"
    rows = case_table(payload)
    assert rows[0][1] == "miss_01"
    assert rows[0][3] == "FAIL"
    assert "失败" in render_verdict(payload)


def test_routing_table_shows_each_question():
    payload = {
        "dry_run": False,
        "cases": [
            {
                "suite": "routing",
                "id": "meta_01",
                "title": "之前问过你什么问题",
                "passed": True,
                "checks": {
                    "query": "之前问过你什么问题",
                    "intent": "recall",
                    "intent_source": "regex",
                    "run_rag": False,
                    "run_session_search": True,
                    "recall_strategy": "meta_recent",
                    "recall_scope": "session",
                },
            },
            {
                "suite": "knowledge_qa",
                "id": "know_01",
                "title": "尘盒多久清理",
                "passed": True,
                "retrieval_intent": "knowledge",
                "rag_grade": "strong",
                "rag_empty": False,
                "evidence_count": 2,
                "retrieval_plan": {
                    "intent": "knowledge",
                    "intent_source": "regex",
                    "run_rag": True,
                    "run_session_search": False,
                    "recall_strategy": "none",
                    "recall_scope": "session",
                },
                "turns": [
                    {
                        "index": 1,
                        "message": "尘盒多久清理",
                        "retrieval_intent": "knowledge",
                        "rag_grade": "strong",
                        "rag_empty": False,
                        "evidence_count": 2,
                        "retrieval_plan": {
                            "intent": "knowledge",
                            "intent_source": "regex",
                            "run_rag": True,
                            "run_session_search": False,
                            "recall_strategy": "none",
                            "recall_scope": "session",
                        },
                    }
                ],
            },
        ],
    }
    rows = routing_table(payload)
    assert len(rows) == 2
    assert rows[0][1] == "meta_01"
    assert rows[0][3] == "recall"
    assert rows[0][5] == "否"
    assert rows[0][7] == "meta_recent"
    assert rows[1][1] == "know_01#1"
    assert rows[1][2] == "尘盒多久清理"
    assert rows[1][3] == "knowledge"
    assert rows[1][5] == "是"
    assert "strong" in rows[1][9]
    assert "recall" in case_table(payload)[0][8]
