"""RAG 文档 ACL fail-closed。"""

from __future__ import annotations

from pathlib import Path

from contracts.domain.context import ACL, acl_allow_all_docs
from knowledge.rag.application.retrieval.helpers import check_acl, filter_evidences_by_acl
from contracts.domain.evidence import Evidence, SourceType
from infra.infrastructure.identity.adapter import IdentityPortAdapter
from agents.acl_resolve import resolve_request_acl


def test_acl_can_access_doc_fail_closed():
    assert ACL().can_access_doc("doc1") is False
    assert ACL(doc_ids=frozenset({"doc1"})).can_access_doc("doc1") is True
    assert ACL(doc_ids=frozenset({"doc1"})).can_access_doc("doc2") is False
    assert ACL(allow_all_docs=True).can_access_doc("anything") is True
    assert ACL().can_access_doc("") is False
    assert ACL(allow_missing_doc_id=True).can_access_doc("") is True


def test_check_acl_none_denies():
    assert check_acl({"doc_id": "x"}, None) is False


def test_identity_unconfigured_allow_all(tmp_path: Path):
    adapter = IdentityPortAdapter(
        config_path=str(tmp_path / "missing.yml"),
        unconfigured_allow_all_docs=True,
    )
    acl = adapter.resolve_acl("t", "u", "web")
    assert acl.allow_all_docs is True


def test_identity_unconfigured_deny(tmp_path: Path):
    adapter = IdentityPortAdapter(
        config_path=str(tmp_path / "missing.yml"),
        unconfigured_allow_all_docs=False,
    )
    acl = adapter.resolve_acl("t", "u", "web")
    assert acl.allow_all_docs is False
    assert acl.can_access_doc("doc") is False


def test_identity_yaml_allow_all_and_whitelist(tmp_path: Path):
    cfg = tmp_path / "identity.yml"
    cfg.write_text(
        """
users:
  tenant1:
    alice:
      allow_all_docs: true
    bob:
      doc_ids: [doc_a, doc_b]
    carol:
      doc_ids: ["*"]
    dave: {}
""",
        encoding="utf-8",
    )
    adapter = IdentityPortAdapter(
        config_path=str(cfg),
        unconfigured_allow_all_docs=False,
        unregistered_own_docs=True,
    )
    assert adapter.resolve_acl("tenant1", "alice", "web").allow_all_docs is True
    bob = adapter.resolve_acl("tenant1", "bob", "web")
    assert bob.allow_all_docs is False
    assert bob.can_access_doc("doc_a") is True
    assert bob.can_access_doc("doc_z") is False
    assert adapter.resolve_acl("tenant1", "carol", "web").allow_all_docs is True
    # 登记项为空 {} → 默认可读本人文档（allow_all + 不跨用户）
    dave = adapter.resolve_acl("tenant1", "dave", "web")
    assert dave.allow_all_docs is True
    assert dave.cross_user_docs is False


def test_identity_unregistered_own_docs(tmp_path: Path):
    """未在表中登记的用户：可读本人 owner 文档，不可读他人。"""
    cfg = tmp_path / "identity.yml"
    cfg.write_text(
        """
acl:
  unregistered_own_docs: true
users:
  tenant1:
    alice:
      allow_all_docs: true
""",
        encoding="utf-8",
    )
    adapter = IdentityPortAdapter(config_path=str(cfg))
    u12 = adapter.resolve_acl("tenant1", "user12", "web")
    assert u12.allow_all_docs is True
    assert u12.cross_user_docs is False

    evs = [
        Evidence(
            id="a",
            content="mine",
            source_type=SourceType.VECTOR,
            score=1.0,
            metadata={"doc_id": "d1", "owner_user_id": "user12"},
        ),
        Evidence(
            id="b",
            content="other",
            source_type=SourceType.VECTOR,
            score=1.0,
            metadata={"doc_id": "d2", "owner_user_id": "alice"},
        ),
    ]
    out = filter_evidences_by_acl(evs, u12, user_id="user12")
    assert [e.id for e in out] == ["a"]


def test_identity_unregistered_own_docs_can_disable(tmp_path: Path):
    cfg = tmp_path / "identity.yml"
    cfg.write_text(
        """
acl:
  unregistered_own_docs: false
users:
  tenant1:
    alice:
      allow_all_docs: true
""",
        encoding="utf-8",
    )
    adapter = IdentityPortAdapter(config_path=str(cfg))
    u12 = adapter.resolve_acl("tenant1", "user12", "web")
    assert u12.allow_all_docs is False
    assert u12.can_access_doc("doc_x") is False


def test_resolve_request_acl_loads_repo_identity():
    acl = resolve_request_acl("tenant1", "user1", "web", config_dir="config")
    assert acl.allow_all_docs is True
    assert acl.cross_user_docs is False
    admin = resolve_request_acl("tenant1", "admin", "web", config_dir="config")
    assert admin.cross_user_docs is True
    # 未登记用户：默认可读本人文档
    u12 = resolve_request_acl("tenant1", "user12", "web", config_dir="config")
    assert u12.allow_all_docs is True
    assert u12.cross_user_docs is False


def test_acl_allow_all_docs_helper():
    acl = acl_allow_all_docs()
    ev = Evidence(
        id="1",
        content="x",
        source_type=SourceType.VECTOR,
        score=1.0,
        metadata={},
    )
    assert filter_evidences_by_acl([ev], acl) == [ev]


def test_owner_isolation_filter():
    from knowledge.rag.application.retrieval.helpers import check_owner

    own = ACL(allow_all_docs=True, cross_user_docs=False)
    admin = ACL(allow_all_docs=True, cross_user_docs=True)
    assert check_owner({"owner_user_id": "u1"}, own, "u1") is True
    assert check_owner({"owner_user_id": "u2"}, own, "u1") is False
    assert check_owner({}, own, "u1") is True  # 无归属为本租户共享
    assert check_owner({}, admin, "u1") is True
    assert check_owner({"owner_user_id": "u2"}, admin, "u1") is True

    evs = [
        Evidence(
            id="a",
            content="a",
            source_type=SourceType.VECTOR,
            score=1.0,
            metadata={"doc_id": "d1", "owner_user_id": "u1"},
        ),
        Evidence(
            id="b",
            content="b",
            source_type=SourceType.VECTOR,
            score=1.0,
            metadata={"doc_id": "d2", "owner_user_id": "u2"},
        ),
        Evidence(
            id="c",
            content="c",
            source_type=SourceType.VECTOR,
            score=1.0,
            metadata={"doc_id": "d3"},
        ),
    ]
    out = filter_evidences_by_acl(evs, own, user_id="u1")
    assert [e.id for e in out] == ["a", "c"]
