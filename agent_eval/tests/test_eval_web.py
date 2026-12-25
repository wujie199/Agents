"""离线校验评测目录、多选 dry-run 和页面渲染，不启动真实 Agent。"""

from __future__ import annotations

from agent_eval.program.catalog import list_catalog, resolve_suite_ids
from agent_eval.program.runner import run_selected_suites
from interfaces.web.eval_app import (
    case_table,
    full_case_table,
    list_selected_points,
    merge_points_with_results,
    render_case_details,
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
    assert "components/routing_laya" in component_ids
    assert "components/routing_llm" in component_ids
    assert "scenarios/knowledge_qa" in scenario_ids
    assert "scenarios/followup" in scenario_ids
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
    assert rows[0][11] == "—"
    assert "recall" in case_table(payload)[0][8]


def test_list_selected_points_expands_routing_and_chat_cases():
    routing_points = list_selected_points(["components/routing"])
    routing_ids = [item["id"] for item in routing_points]
    assert "meta_01" in routing_ids
    assert "clarify_extra_01" in routing_ids
    assert "routing_component_job" not in routing_ids
    meta = next(item for item in routing_points if item["id"] == "meta_01")
    assert meta["query"] == "之前问过你什么问题"

    chat_points = list_selected_points(["scenarios/chitchat"])
    assert [item["id"] for item in chat_points] == ["chat_01", "chat_02", "chat_03"]
    assert chat_points[0]["query"] == "你好"
    assert "tool_01" in routing_ids
    assert "oral_know_01" in routing_ids
    assert "follow_warranty" in routing_ids
    follow_points = list_selected_points(["scenarios/followup"])
    assert [item["id"] for item in follow_points] == ["follow_01", "follow_02", "follow_03", "follow_04"]
    laya_points = list_selected_points(["components/routing_laya"])
    llm_points = list_selected_points(["components/routing_llm"])
    assert "laya_confirm_01" in [item["id"] for item in laya_points]
    assert "llm_ambig_01" in [item["id"] for item in llm_points]
    assert "clarify_extra_01" not in [item["id"] for item in laya_points]
    assert "clarify_extra_01" not in [item["id"] for item in llm_points]


def test_merge_points_tracks_pending_and_finished_status():
    points = list_selected_points(["scenarios/chitchat"])
    pending = merge_points_with_results(points, [], None, running=True, current_case_id="chat_01")
    assert pending[0]["status"] == "进行中"
    assert pending[1]["status"] == "待跑"
    assert pending[2]["status"] == "待跑"

    finished = merge_points_with_results(
        points,
        [
            {"id": "chat_01", "passed": True, "suite": "chitchat"},
            {"id": "chat_02", "passed": False, "suite": "chitchat", "reasons": ["走了知识库"]},
        ],
        {"dry_run": False, "cases": []},
        finished=True,
    )
    assert [item["status"] for item in finished] == ["通过", "失败", "未执行"]


def test_full_results_keep_all_points_and_full_answer():
    points = [
        {
            "suite": "chitchat",
            "id": "chat_01",
            "title": "寒暄不走知识库作答",
            "query": "你好",
            "expect": {"rag_empty": True},
        },
        {
            "suite": "chitchat",
            "id": "chat_02",
            "title": "感谢不应检索知识库",
            "query": "谢谢你",
            "expect": {"rag_empty": True},
        },
    ]
    long_answer = "你好！" + ("完整回答内容" * 20)
    payload = {
        "dry_run": False,
        "cases": [
            {
                "suite": "chitchat",
                "id": "chat_01",
                "title": "寒暄不走知识库作答",
                "passed": True,
                "latency_ms": 1200,
                "assistant_text": long_answer,
                "assistant_preview": long_answer[:80],
                "expect": {"rag_empty": True},
                "checks": {"rag_empty": True},
                "retrieval_intent": "chitchat",
                "retrieval_plan": {"intent": "chitchat", "run_rag": False},
            }
        ],
    }
    rows = full_case_table(payload, points=points)
    assert len(rows) == 2
    assert rows[0][4] == "通过"
    assert rows[1][4] == "未执行"
    assert rows[0][13] == long_answer
    details = render_case_details(payload, points=points)
    assert "chat_01" in details
    assert "chat_02" in details
    assert long_answer in details
    assert "未执行" in details
