"""复用仓库里已有的 RAG / 记忆 / 路由评测，不另起一套指标。"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import yaml

from agent_eval.program.loader import CaseSpec, SuiteSpec
from agent_eval.program.paths import REPO_ROOT
from agent_eval.program.scorer import CaseScore, score_job_case


def _memory_dataset_paths(cfg: dict[str, Any]) -> list[Path]:
    raw_list = cfg.get("datasets")
    if isinstance(raw_list, list) and raw_list:
        return [resolve_repo_path(str(item)) for item in raw_list]
    dataset = str(cfg.get("dataset") or "").strip()
    if dataset:
        return [resolve_repo_path(dataset)]
    return [
        resolve_repo_path("agent_eval/datasets/golden/memory/enterprise.jsonl"),
        resolve_repo_path("agent_eval/datasets/golden/memory/hitl_finalize.jsonl"),
        resolve_repo_path("agent_eval/datasets/golden/memory/l4_merge.jsonl"),
    ]


def _token_overlap(answer: str, ground_truth: str) -> float:
    tokens = [
        token
        for token in _split_eval_tokens(ground_truth)
        if len(token) >= 2
    ]
    if not tokens:
        return 1.0 if (answer or "").strip() else 0.0
    text = answer or ""
    hits = sum(1 for token in tokens if token in text)
    return hits / len(tokens)


def _char_kind(char: str) -> str:
    if "\u4e00" <= char <= "\u9fff":
        return "cjk"
    if char.isdigit():
        return "digit"
    if char.isalpha():
        return "alpha"
    return "other"


def _split_eval_tokens(text: str) -> list[str]:
    current: list[str] = []
    buf: list[str] = []
    kind = ""

    def _flush() -> None:
        nonlocal kind
        if not buf:
            return
        token = "".join(buf)
        current.append(token)
        if kind == "cjk" and len(token) > 2:
            current.extend(token[index : index + 2] for index in range(len(token) - 1))
        buf.clear()
        kind = ""

    for char in text or "":
        next_kind = _char_kind(char)
        if next_kind == "other":
            _flush()
            continue
        if buf and next_kind != kind:
            _flush()
        kind = next_kind
        buf.append(char)
    _flush()
    return current


def resolve_repo_path(path: str | Path) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    return REPO_ROOT / raw


def validate_runner_inputs(suite: SuiteSpec) -> None:
    cfg = suite.runner_config or {}
    if suite.runner == "rag_eval":
        dataset = resolve_repo_path(str(cfg.get("dataset") or ""))
        if not dataset.is_file():
            raise FileNotFoundError(f"RAG golden 不存在: {dataset}")
    elif suite.runner == "memory_eval":
        datasets = _memory_dataset_paths(cfg)
        if not datasets:
            raise FileNotFoundError("记忆 golden 未配置")
        for dataset in datasets:
            if not dataset.is_file():
                raise FileNotFoundError(f"记忆 golden 不存在: {dataset}")
    elif suite.runner == "routing":
        fixture = resolve_repo_path(str(cfg.get("fixture") or "agent_eval/datasets/golden/routing/routing_golden.yml"))
        if not fixture.is_file():
            raise FileNotFoundError(f"路由 golden 不存在: {fixture}")


def run_component_suite(
    suite: SuiteSpec,
    *,
    run_id: str,
    tenant_id: str,
) -> tuple[list[dict[str, Any]], list[CaseScore], dict[str, Any]]:
    if suite.runner == "rag_eval":
        return run_rag_suite(suite, run_id=run_id, tenant_id=tenant_id)
    if suite.runner == "memory_eval":
        return run_memory_suite(suite, run_id=run_id)
    if suite.runner == "routing":
        return run_routing_suite(suite)
    raise ValueError(f"不支持的组件运行器: {suite.runner}")


def run_rag_suite(
    suite: SuiteSpec,
    *,
    run_id: str,
    tenant_id: str,
) -> tuple[list[dict[str, Any]], list[CaseScore], dict[str, Any]]:
    from knowledge.torch_preload import preload_torch_for_windows

    preload_torch_for_windows()
    from knowledge.rag.evaluation.run import run_rag_eval

    cfg = suite.runner_config or {}
    dataset = resolve_repo_path(str(cfg.get("dataset") or "agent_eval/datasets/golden/rag/test_docs_merged.jsonl"))
    sample_limit = int(cfg.get("sample_limit") or 0) or None
    skip_ragas = bool(cfg.get("skip_ragas", False))
    result = asyncio.run(
        run_rag_eval(
            profile=str(cfg.get("profile") or "dev"),  # type: ignore[arg-type]
            dataset_path=str(dataset),
            mode=str(cfg.get("mode") or "retrieval_only"),  # type: ignore[arg-type]
            run_id=f"{run_id}-rag",
            sample_limit=sample_limit,
            config_dir=str(REPO_ROOT / "config"),
            data_dir=str(REPO_ROOT / "var" / "data"),
            skip_ragas=skip_ragas,
            tenant_id=tenant_id or None,
        )
    )
    summary = result.get("summary") or {}
    ir_metrics = dict(summary.get("ir_metrics") or {})
    ragas_metrics = {
        key: value
        for key, value in (summary.get("metrics") or {}).items()
        if value is not None
    }
    failures = summary.get("failures") or {}
    sample_count = int(summary.get("sample_count") or 0)
    empty_count = int(failures.get("retrieval_empty") or 0)
    latency = summary.get("latency") or {}
    metrics: dict[str, Any] = {
        **ir_metrics,
        **ragas_metrics,
        "sample_count": sample_count,
        "retrieval_empty_rate": (empty_count / sample_count) if sample_count else 1.0,
        "pipeline_errors": int(failures.get("pipeline_errors") or 0),
        "retrieval_ms_mean": float(latency.get("retrieval_ms_mean") or 0.0),
        "eval_tenant_id": result.get("eval_tenant_id"),
        "ragas_error": result.get("ragas_error"),
        "source_report": result.get("output_dir"),
        "eval_mode": str(cfg.get("mode") or "retrieval_only"),
    }
    pipeline_rows = result.get("rows") or []
    full_mode = str(cfg.get("mode") or "") == "full"
    answers = [str(getattr(item, "answer", "") or "") for item in pipeline_rows]
    truths = [str(getattr(item, "ground_truth", "") or "") for item in pipeline_rows]
    if full_mode and answers:
        nonempty = sum(1 for text in answers if text.strip())
        metrics["answer_nonempty_rate"] = nonempty / len(answers)
        overlaps = [
            _token_overlap(answer, truth)
            for answer, truth in zip(answers, truths)
        ]
        metrics["answer_overlap_rate"] = sum(overlaps) / len(overlaps)
        gen_ms = [
            float(getattr(item, "generation_ms", 0.0) or 0.0)
            for item in pipeline_rows
        ]
        if any(value > 0 for value in gen_ms):
            metrics["generation_ms_mean"] = sum(gen_ms) / len(gen_ms)

    rows: list[dict[str, Any]] = []
    scores: list[CaseScore] = []
    for item in pipeline_rows:
        error = getattr(item, "error", None)
        empty = bool(getattr(item, "retrieval_empty", False))
        answer = str(getattr(item, "answer", "") or "")
        overlap = _token_overlap(answer, str(getattr(item, "ground_truth", "") or ""))
        passed = not error and not empty
        reasons: list[str] = []
        if error:
            reasons.append(str(error))
        elif empty:
            reasons.append("检索未命中")
        if full_mode and not error:
            if not answer.strip():
                passed = False
                reasons.append("生成为空")
            elif overlap < 0.2:
                passed = False
                reasons.append(f"答案与标准重叠过低 {overlap:.2f}")
        case_id = str(getattr(item, "id", "") or f"rag_{len(rows)+1}")
        ir_scores = dict(getattr(item, "ir_scores", None) or {})
        row = {
            "id": case_id,
            "title": str(getattr(item, "question", "") or case_id),
            "component": "rag",
            "scenario": "retrieval",
            "tags": ["component", "rag"],
            "blocker": False,
            "passed": passed,
            "reasons": reasons,
            "checks": {
                "retrieval_empty": empty,
                "error": error,
                "retrieval_ms": getattr(item, "retrieval_ms", 0.0),
            },
            "metrics": {
                **ir_scores,
                "retrieval_empty": 1.0 if empty else 0.0,
                "answer_overlap": overlap,
            },
            "latency_ms": float(getattr(item, "retrieval_ms", 0.0) or 0.0)
            + float(getattr(item, "generation_ms", 0.0) or 0.0),
            "assistant_preview": (answer or "")[:160],
            "trace_id": "",
            "session_id": "",
        }
        dummy = CaseSpec(
            id=case_id,
            title=row["title"],
            tags=("component", "rag"),
            blocker=False,
            turns=(),
            expect={"nonempty": False},
            component="rag",
            scenario="retrieval",
        )
        score = score_job_case(
            dummy,
            passed=passed,
            reasons=reasons,
            checks=row["checks"],
            metrics=row["metrics"],
        )
        rows.append(row)
        scores.append(score)

    job_case = suite.cases[0]
    job_passed = sample_count > 0 and int(metrics.get("pipeline_errors") or 0) == 0
    job_reasons = [] if job_passed else ["RAG 评测没有产出有效样本"]
    if not rows:
        job_reasons = ["RAG 评测没有产出样本"]
        job_passed = False
    scores.append(
        score_job_case(
            job_case,
            passed=job_passed,
            reasons=job_reasons,
            metrics=metrics,
        )
    )
    rows.append(
        {
            "id": job_case.id,
            "title": job_case.title,
            "component": "rag",
            "scenario": job_case.scenario,
            "tags": list(job_case.tags),
            "blocker": job_case.blocker,
            "passed": job_passed,
            "reasons": job_reasons,
            "checks": {"sample_count": sample_count},
            "metrics": metrics,
            "latency_ms": float(metrics.get("retrieval_ms_mean") or 0.0),
            "assistant_preview": "",
            "trace_id": "",
            "session_id": "",
        }
    )
    metrics["pass_rate"] = (
        sum(1 for item in scores if item.passed) / len(scores) if scores else 0.0
    )
    return rows, scores, metrics


def run_memory_suite(
    suite: SuiteSpec,
    *,
    run_id: str,
) -> tuple[list[dict[str, Any]], list[CaseScore], dict[str, Any]]:
    from memory.evaluation.run import run_memory_eval_job

    cfg = suite.runner_config or {}
    datasets = _memory_dataset_paths(cfg)
    mock_only = bool(cfg.get("mock_only", False))
    require_llm = bool(cfg.get("require_llm", not mock_only))
    merged_rows: list[dict[str, Any]] = []
    llm_fallback = None
    source_reports: list[str] = []
    for index, dataset in enumerate(datasets, start=1):
        result = asyncio.run(
            run_memory_eval_job(
                dataset_path=str(dataset),
                run_id=f"{run_id}-memory-{index}",
                data_dir=str(REPO_ROOT / "var" / "data"),
                sample_limit=int(cfg.get("sample_limit") or 0) or None,
                use_llm=not mock_only,
                use_mock_only=mock_only,
                config_dir=str(REPO_ROOT / "config"),
            )
        )
        merged_rows.extend(list(result.get("rows") or []))
        if result.get("llm_fallback"):
            llm_fallback = result.get("llm_fallback")
        if result.get("report_dir"):
            source_reports.append(str(result.get("report_dir")))
    by_kind: dict[str, dict[str, Any]] = {}
    for kind in ("session_search", "l1_extract", "hitl_finalize", "l4_merge"):
        subset = [item for item in merged_rows if str(item.get("kind") or "") == kind]
        if not subset:
            continue
        by_kind[kind] = {
            "count": len(subset),
            "passed": sum(1 for item in subset if item.get("passed")),
            "avg_score": sum(float(item.get("score") or 0.0) for item in subset) / len(subset),
        }
    session_stats = by_kind.get("session_search") or {}
    l1_stats = by_kind.get("l1_extract") or {}
    hitl_stats = by_kind.get("hitl_finalize") or {}
    l4_stats = by_kind.get("l4_merge") or {}
    passed_count = sum(1 for item in merged_rows if item.get("passed"))
    total = len(merged_rows)
    metrics: dict[str, Any] = {
        "pass_rate": (passed_count / total) if total else 0.0,
        "session_search_recall": float(session_stats.get("avg_score") or 0.0),
        "l1_extract_accuracy": float(l1_stats.get("avg_score") or 0.0),
        "hitl_finalize_accuracy": float(hitl_stats.get("avg_score") or 0.0),
        "l4_merge_accuracy": float(l4_stats.get("avg_score") or 0.0),
        "total": total,
        "passed": passed_count,
        "by_kind": by_kind,
        "llm_fallback": llm_fallback,
        "source_report": source_reports,
        "mock_only": mock_only,
    }

    rows: list[dict[str, Any]] = []
    scores: list[CaseScore] = []
    for item in merged_rows:
        passed = bool(item.get("passed"))
        reasons = [] if passed else [str(item.get("error") or item.get("detail") or "未通过")]
        case_id = str(item.get("id") or f"memory_{len(rows)+1}")
        kind = str(item.get("kind") or "")
        dummy = CaseSpec(
            id=case_id,
            title=kind or case_id,
            tags=("component", "memory"),
            blocker=False,
            turns=(),
            expect={"nonempty": False},
            component="memory",
            scenario=kind,
        )
        row_metrics = {
            "passed": 1.0 if passed else 0.0,
            "score": float(item.get("score") or 0.0),
        }
        if kind == "session_search":
            row_metrics["keyword_recall"] = float(item.get("score") or 0.0)
        if kind == "l1_extract":
            row_metrics["kv_match_score"] = float(item.get("score") or 0.0)
        if kind == "hitl_finalize":
            row_metrics["hitl_finalize"] = float(item.get("score") or 0.0)
        if kind == "l4_merge":
            row_metrics["l4_merge"] = float(item.get("score") or 0.0)
        score = score_job_case(
            dummy,
            passed=passed,
            reasons=reasons,
            checks={"kind": kind, "score": item.get("score")},
            metrics=row_metrics,
        )
        rows.append(
            {
                "id": case_id,
                "title": kind or case_id,
                "component": "memory",
                "scenario": kind,
                "tags": list(item.get("tags") or []),
                "blocker": False,
                "passed": passed,
                "reasons": reasons,
                "checks": {"kind": kind, "score": item.get("score")},
                "metrics": row_metrics,
                "latency_ms": float(item.get("latency_ms") or 0.0),
                "assistant_preview": str(item.get("detail") or "")[:160],
                "trace_id": "",
                "session_id": "",
            }
        )
        scores.append(score)

    job_case = suite.cases[0]
    job_passed = bool(rows)
    job_reasons = [] if job_passed else ["记忆评测没有产出样本"]
    if require_llm and llm_fallback:
        job_passed = False
        job_reasons.append(f"记忆评测回退 mock: {llm_fallback}")
    scores.append(
        score_job_case(job_case, passed=job_passed, reasons=job_reasons, metrics=metrics)
    )
    rows.append(
        {
            "id": job_case.id,
            "title": job_case.title,
            "component": "memory",
            "scenario": job_case.scenario,
            "tags": list(job_case.tags),
            "blocker": job_case.blocker,
            "passed": job_passed,
            "reasons": job_reasons,
            "checks": {"total": metrics["total"]},
            "metrics": metrics,
            "latency_ms": 0.0,
            "assistant_preview": "",
            "trace_id": "",
            "session_id": "",
        }
    )
    return rows, scores, metrics


def _routing_checks(
    query: str,
    *,
    intent: str,
    source: str = "",
    plan: Any = None,
    scenario: dict[str, Any] | None = None,
) -> dict[str, Any]:
    checks: dict[str, Any] = {
        "query": query,
        "intent": intent,
        "intent_source": source,
        "run_rag": None if plan is None else bool(plan.run_rag),
        "run_session_search": None if plan is None else bool(plan.run_session_search),
        "run_skill": None if plan is None else bool(plan.run_skill),
        "run_l4": None if plan is None else bool(plan.run_l4),
        "recall_strategy": None if plan is None else plan.recall_strategy,
        "recall_scope": None if plan is None else plan.recall_scope,
        "skip_rag_reason": None if plan is None else plan.skip_rag_reason,
    }
    if scenario:
        for key in (
            "expect_intent",
            "expect_rag",
            "expect_recall_strategy",
            "expect_session_search",
            "expect_scope",
            "expect_intent_source",
        ):
            if key in scenario:
                checks[key] = scenario[key]
    return checks


def run_routing_suite(
    suite: SuiteSpec,
) -> tuple[list[dict[str, Any]], list[CaseScore], dict[str, Any]]:
    from agents.context_builder import resolve_recall_scope
    from agents.roles.retrieval_router import (
        build_retrieval_plan,
        is_ambiguous_for_llm_router,
        resolve_intent,
    )
    from orchestration.chat.chat_config import ChatAgentConfig

    cfg_data = suite.runner_config or {}
    fixture = resolve_repo_path(str(cfg_data.get("fixture") or "agent_eval/datasets/golden/routing/routing_golden.yml"))
    payload = yaml.safe_load(fixture.read_text(encoding="utf-8")) or {}
    scenarios = list(payload.get("scenarios") or [])
    extra_clarify = list(cfg_data.get("clarify_queries") or ["帮我查一下", "查一下"])

    chat_cfg = ChatAgentConfig(
        retrieval_orchestration=True,
        session_search_prefetch=True,
        knowledge_session_search=True,
        enable_rag=True,
        meta_recall_recent_list=True,
        recall_rag_fusion=True,
    )

    rows: list[dict[str, Any]] = []
    scores: list[CaseScore] = []
    intent_total = intent_hit = 0
    rag_total = rag_hit = 0
    clarify_total = clarify_hit = 0

    for scenario in scenarios:
        case_id = str(scenario.get("id") or f"route_{len(rows)+1}")
        query = str(scenario.get("query") or "")
        reasons: list[str] = []
        intent_ok = True
        rag_ok = True
        clarify_ok = True

        source = ""
        plan = None
        if scenario.get("expect_ambiguous") is True and "expect_intent" not in scenario:
            ambiguous = is_ambiguous_for_llm_router(query, chat_cfg)
            if not ambiguous:
                reasons.append("未识别为歧义问句")
            passed = not reasons
            intent = "ambiguous"
            plan_rag = None
        else:
            intent, source = resolve_intent(query, chat_cfg)
            if "expect_intent" in scenario:
                intent_total += 1
                intent_ok = intent == scenario["expect_intent"]
                if intent_ok:
                    intent_hit += 1
                else:
                    reasons.append(
                        f"intent {intent} != {scenario['expect_intent']}"
                    )
            if expected_source := scenario.get("expect_intent_source"):
                if source != expected_source:
                    reasons.append(f"intent_source {source} != {expected_source}")
            plan = build_retrieval_plan(query, chat_cfg, enable_rag=True)
            plan_rag = bool(plan.run_rag)
            source = plan.intent_source or source
            if expected_strategy := scenario.get("expect_recall_strategy"):
                if plan.recall_strategy != expected_strategy:
                    reasons.append(
                        f"recall_strategy {plan.recall_strategy} != {expected_strategy}"
                    )
            if scenario.get("expect_session_search") is True and not plan.run_session_search:
                reasons.append("期望 session_search 但未开启")
            if "expect_rag" in scenario:
                rag_total += 1
                rag_ok = bool(plan.run_rag) == bool(scenario["expect_rag"])
                if rag_ok:
                    rag_hit += 1
                else:
                    reasons.append(
                        f"run_rag 期望 {bool(scenario['expect_rag'])}，实际 {bool(plan.run_rag)}"
                    )
            if scenario.get("expect_scope") == "user":
                if plan.recall_scope != "user" or resolve_recall_scope(query, chat_cfg) != "user":
                    reasons.append("recall_scope 不是 user")
            if scenario.get("expect_intent") == "clarify":
                clarify_total += 1
                clarify_ok = intent == "clarify"
                if clarify_ok:
                    clarify_hit += 1
            passed = not reasons

        dummy = CaseSpec(
            id=case_id,
            title=query or case_id,
            tags=("component", "routing"),
            blocker=False,
            turns=(),
            expect={"nonempty": False},
            component="routing",
            scenario="routing",
        )
        row_metrics = {
            "intent_ok": 1.0 if intent_ok else 0.0,
            "rag_decision_ok": 1.0 if rag_ok else 0.0,
            "clarify_ok": 1.0 if clarify_ok else 0.0,
        }
        checks = _routing_checks(
            query,
            intent=str(intent),
            source=str(source or ""),
            plan=plan,
            scenario=scenario,
        )
        score = score_job_case(
            dummy,
            passed=passed,
            reasons=reasons,
            checks=checks,
            metrics=row_metrics,
        )
        rows.append(
            {
                "id": case_id,
                "title": query or case_id,
                "component": "routing",
                "scenario": "routing",
                "tags": ["component", "routing"],
                "blocker": False,
                "passed": passed,
                "reasons": reasons,
                "checks": checks,
                "metrics": row_metrics,
                "latency_ms": 0.0,
                "assistant_preview": query,
                "trace_id": "",
                "session_id": "",
                "retrieval_intent": str(intent),
            }
        )
        scores.append(score)

    for index, query in enumerate(extra_clarify, start=1):
        clarify_total += 1
        intent, source = resolve_intent(query, chat_cfg)
        plan = build_retrieval_plan(query, chat_cfg, enable_rag=True)
        passed = intent == "clarify" and not plan.run_rag
        if passed:
            clarify_hit += 1
        reasons = [] if passed else [f"澄清失败 intent={intent} run_rag={plan.run_rag}"]
        case_id = f"clarify_extra_{index:02d}"
        checks = _routing_checks(
            query,
            intent=str(intent),
            source=str(plan.intent_source or source or ""),
            plan=plan,
            scenario={"expect_intent": "clarify", "expect_rag": False},
        )
        dummy = CaseSpec(
            id=case_id,
            title=query,
            tags=("component", "routing", "clarify"),
            blocker=False,
            turns=(),
            expect={"nonempty": False},
            component="routing",
            scenario="clarify",
        )
        row_metrics = {
            "intent_ok": 1.0 if intent == "clarify" else 0.0,
            "rag_decision_ok": 1.0 if not plan.run_rag else 0.0,
            "clarify_ok": 1.0 if passed else 0.0,
        }
        scores.append(
            score_job_case(
                dummy,
                passed=passed,
                reasons=reasons,
                checks=checks,
                metrics=row_metrics,
            )
        )
        rows.append(
            {
                "id": case_id,
                "title": query,
                "component": "routing",
                "scenario": "clarify",
                "tags": ["component", "routing", "clarify"],
                "blocker": False,
                "passed": passed,
                "reasons": reasons,
                "checks": checks,
                "metrics": row_metrics,
                "latency_ms": 0.0,
                "assistant_preview": query,
                "trace_id": "",
                "session_id": "",
                "retrieval_intent": str(intent),
            }
        )

    metrics = {
        "intent_accuracy": (intent_hit / intent_total) if intent_total else 0.0,
        "rag_decision_accuracy": (rag_hit / rag_total) if rag_total else 1.0,
        "clarify_accuracy": (clarify_hit / clarify_total) if clarify_total else 1.0,
        "pass_rate": (sum(1 for item in scores if item.passed) / len(scores)) if scores else 0.0,
        "total": len(scores),
        "intent_total": intent_total,
        "rag_total": rag_total,
        "clarify_total": clarify_total,
    }

    job_case = suite.cases[0]
    job_passed = bool(rows)
    job_reasons = [] if job_passed else ["路由评测没有产出样本"]
    scores.append(
        score_job_case(job_case, passed=job_passed, reasons=job_reasons, metrics=metrics)
    )
    rows.append(
        {
            "id": job_case.id,
            "title": job_case.title,
            "component": "routing",
            "scenario": job_case.scenario,
            "tags": list(job_case.tags),
            "blocker": job_case.blocker,
            "passed": job_passed,
            "reasons": job_reasons,
            "checks": {"total": metrics["total"]},
            "metrics": metrics,
            "latency_ms": 0.0,
            "assistant_preview": "",
            "trace_id": "",
            "session_id": "",
        }
    )
    metrics["pass_rate"] = (
        sum(1 for item in scores if item.passed) / len(scores) if scores else 0.0
    )
    return rows, scores, metrics
