# -*- coding: utf-8 -*-
"""索引清单按租户+用户隔离。"""

from __future__ import annotations

from pathlib import Path

from knowledge.rag.application.indexing.index_manifest import (
    IndexManifest,
    doc_id_from_file_md5,
    manifest_entry_key,
)


def test_doc_id_includes_owner():
    assert doc_id_from_file_md5("abcd" * 8) == "doc_abcdabcdabcdabcd"
    assert doc_id_from_file_md5("abcd" * 8, "user1").endswith("_user1")
    assert manifest_entry_key("md5hash", "alice") == "alice::md5hash"
    assert manifest_entry_key("md5hash") == "md5hash"


def test_manifest_owner_isolation(tmp_path: Path):
    m = IndexManifest(tmp_path / "indexed_by_md5.json")
    m.register(
        "t1",
        "md5a",
        doc_id="doc_a_u1",
        source_path="/tmp/a.txt",
        model_version="v1",
        config_hash="h1",
        owner_user_id="u1",
    )
    m.register(
        "t1",
        "md5b",
        doc_id="doc_b_u2",
        source_path="/tmp/b.txt",
        model_version="v1",
        config_hash="h1",
        owner_user_id="u2",
    )
    m.register(
        "t1",
        "md5c",
        doc_id="doc_c_shared",
        source_path="/tmp/c.txt",
        model_version="v1",
        config_hash="h1",
    )

    u1 = m.list_entries("t1", owner_user_id="u1", include_shared=True)
    ids = {e["doc_id"] for _, e in u1}
    assert ids == {"doc_a_u1", "doc_c_shared"}

    u1_only = m.list_entries("t1", owner_user_id="u1", include_shared=False)
    assert {e["doc_id"] for _, e in u1_only} == {"doc_a_u1"}

    all_docs = m.list_entries("t1", cross_user=True)
    assert len(all_docs) == 3

    assert m.get_entry("t1", "md5a", owner_user_id="u1")["doc_id"] == "doc_a_u1"
    assert m.get_entry("t1", "md5a", owner_user_id="u2") is None

    unowned = m.iter_unowned_entries()
    assert len(unowned) == 1
    assert m.purge_unowned_from_manifest() == 1
    assert m.iter_unowned_entries() == []
    assert m.get_entry("t1", "md5c") is None
