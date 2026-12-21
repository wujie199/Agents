# -*- coding: utf-8 -*-
"""Tests for eval tenant remap and RAGAS thread isolation."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from knowledge.rag.application.indexing.index_manifest import IndexManifest
from knowledge.rag.evaluation.stack_factory import resolve_eval_tenant_id


def _write_manifest(rag_dir: Path, tenants: dict) -> None:
    rag_dir.mkdir(parents=True, exist_ok=True)
    (rag_dir / "indexed_by_md5.json").write_text(
        json.dumps({"version": 1, "tenants": tenants}, ensure_ascii=False),
        encoding="utf-8",
    )


def test_resolve_eval_tenant_override(tmp_path: Path):
    data = tmp_path / "data"
    offline = data / "rag_offline"
    _write_manifest(
        offline,
        {"tenant1": {"a::1": {"doc_id": "d1", "owner_user_id": "u"}}},
    )
    assert (
        resolve_eval_tenant_id(
            "default",
            data_dir=str(data),
            override="tenant9",
        )
        == "tenant9"
    )


def test_resolve_eval_tenant_keeps_indexed_preferred(tmp_path: Path):
    data = tmp_path / "data"
    offline = data / "rag_offline"
    offline.mkdir(parents=True)
    (offline / "chroma_dev").mkdir()
    (offline / "chroma_dev" / ".keep").write_text("x")
    _write_manifest(
        offline,
        {
            "default": {"a::1": {"doc_id": "d1"}},
            "tenant1": {"b::2": {"doc_id": "d2"}},
        },
    )
    assert resolve_eval_tenant_id("default", data_dir=str(data)) == "default"


def test_resolve_eval_tenant_remaps_when_preferred_missing(tmp_path: Path):
    data = tmp_path / "data"
    offline = data / "rag_offline"
    offline.mkdir(parents=True)
    (offline / "chroma_dev").mkdir()
    (offline / "chroma_dev" / ".keep").write_text("x")
    _write_manifest(
        offline,
        {"tenant1": {"a::1": {"doc_id": "d1", "owner_user_id": "user12"}}},
    )
    assert resolve_eval_tenant_id("default", data_dir=str(data)) == "tenant1"


def test_resolve_eval_tenant_picks_richest_when_multiple(tmp_path: Path):
    data = tmp_path / "data"
    offline = data / "rag_offline"
    offline.mkdir(parents=True)
    (offline / "chroma_dev").mkdir()
    (offline / "chroma_dev" / ".keep").write_text("x")
    _write_manifest(
        offline,
        {
            "alpha": {"a::1": {"doc_id": "d1"}},
            "tenant1": {
                "a::1": {"doc_id": "d1"},
                "b::2": {"doc_id": "d2"},
            },
        },
    )
    assert resolve_eval_tenant_id("default", data_dir=str(data)) == "tenant1"


def test_index_manifest_list_tenants(tmp_path: Path):
    _write_manifest(
        tmp_path,
        {
            "t2": {"x": {"doc_id": "1"}},
            "t1": {},
            "t0": {"y": {"doc_id": "2"}},
        },
    )
    man = IndexManifest.for_data_dir(tmp_path)
    assert man.list_tenants() == ["t0", "t2"]
    assert man.tenant_doc_count("t0") == 1


def test_run_ragas_evaluate_uses_thread_when_loop_running():
    import asyncio

    from knowledge.rag.evaluation.metrics import run_ragas_evaluate

    calls: list[str] = []

    def fake_evaluate(dataset, metrics):  # noqa: ARG001
        calls.append("evaluate")
        return MagicMock(scores={"faithfulness": 1.0})

    async def _inner():
        with patch("datasets.Dataset") as ds_cls, patch(
            "ragas.evaluate", side_effect=fake_evaluate
        ):
            ds_cls.from_list.return_value = MagicMock()
            return run_ragas_evaluate(
                [
                    {
                        "question": "q",
                        "answer": "a",
                        "contexts": ["c"],
                        "ground_truth": "g",
                    }
                ],
                [MagicMock()],
            )

    asyncio.run(_inner())
    assert calls == ["evaluate"]
