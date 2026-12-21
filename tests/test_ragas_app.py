# -*- coding: utf-8 -*-
"""Smoke tests for standalone RAGAS Gradio helpers."""

from __future__ import annotations

from knowledge.run_ragas_web import (
    _fmt_score,
    _list_datasets,
    summary_to_markdown,
)


def test_fmt_score():
    assert _fmt_score(0.12345) == "0.1235"
    assert _fmt_score(None) == "—"


def test_list_datasets_nonempty():
    ds = _list_datasets()
    assert isinstance(ds, list)
    assert ds


def test_summary_to_markdown_contains_metrics():
    md = summary_to_markdown(
        {
            "run_id": "eval-test",
            "mode": "full",
            "profile": "dev",
            "dataset": "x.jsonl",
            "sample_count": 3,
            "metrics": {"faithfulness": 0.8},
            "failures": {"pipeline_error": 0},
        }
    )
    assert "eval-test" in md
    assert "faithfulness" in md
    assert "0.8000" in md
