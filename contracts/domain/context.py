from dataclasses import dataclass, field
from typing import Optional, Set, List, Any
from urllib.parse import quote


def scoped_thread_prefix(tenant_id: str, user_id: str) -> str:
    """租户/用户作用域前缀（与 ``scoped_thread_id`` 一致）。"""
    return ":".join(
        quote(str(part or ""), safe="") for part in (tenant_id, user_id)
    ) + ":"


def scoped_thread_id(tenant_id: str, user_id: str, session_id: str) -> str:
    """构造含租户/用户维度的会话线程键。

    Checkpointer 为进程级单例且仅按 thread_id 分桶；若只用 session_id，
    不同租户/用户复用相同 session_id 会共享检查点。各段百分号转义，避免
    分隔符歧义导致拼接碰撞。
    """
    return scoped_thread_prefix(tenant_id, user_id) + quote(
        str(session_id or ""), safe=""
    )


@dataclass(frozen=True)
class ACL:
    """访问控制。

    文档权限：
    - ``allow_all_docs=True``：通过 doc_id 白名单检查（租户内）
    - 否则仅 ``doc_ids`` 白名单可读；空白名单 = 不可读任何文档
    - ``cross_user_docs=False``（默认）：仅可读本人上传（``owner_user_id``）；
      无归属文档默认拒绝（需 ``cross_user_docs=True``）
    - 未登记用户可由 Identity 解析为 allow_all + cross_user=false（仅本人文档）
    """

    doc_ids: frozenset[str] = field(default_factory=frozenset)
    tool_names: frozenset[str] = field(default_factory=frozenset)
    mcp_servers: frozenset[str] = field(default_factory=frozenset)
    allow_all_docs: bool = False
    # 无 doc_id 的旧 chunk：默认拒绝；兼容期可对 allow_all 以外单独放开
    allow_missing_doc_id: bool = False
    # 是否可读他人 owner_user_id 的文档（租户内）
    cross_user_docs: bool = False

    def can_access_doc(self, doc_id: str) -> bool:
        if self.allow_all_docs:
            return True
        if not (doc_id or "").strip():
            return bool(self.allow_missing_doc_id)
        return doc_id in self.doc_ids

    def can_access_owner(self, owner_user_id: str, viewer_user_id: str) -> bool:
        """按文档归属过滤；无 owner 不在此方法放行（由调用方按 cross_user 决定）。"""
        if self.cross_user_docs:
            return True
        owner = (owner_user_id or "").strip()
        if not owner:
            return False
        return owner == (viewer_user_id or "").strip()

    def can_use_tool(self, tool_name: str) -> bool:
        return tool_name in self.tool_names

    def can_use_mcp(self, server_id: str) -> bool:
        return server_id in self.mcp_servers


def acl_allow_all_docs(
    *,
    allow_missing_doc_id: bool = True,
    cross_user_docs: bool = True,
) -> ACL:
    """运维/评测/未配置身份时的显式「全文档可读」。"""
    return ACL(
        allow_all_docs=True,
        allow_missing_doc_id=allow_missing_doc_id,
        cross_user_docs=cross_user_docs,
    )


@dataclass(frozen=True)
class RequestContext:
    tenant_id: str
    user_id: str
    session_id: str
    trace_id: str
    channel: str
    acl: ACL = field(default_factory=ACL)

    def __post_init__(self):
        if not self.tenant_id:
            raise ValueError("tenant_id is required")
        if not self.user_id:
            raise ValueError("user_id is required")
        if not self.session_id:
            raise ValueError("session_id is required")
        if not self.trace_id:
            raise ValueError("trace_id is required")

    @property
    def checkpoint_thread_id(self) -> str:
        """LangGraph checkpoint 线程键（含 tenant/user 维度）。"""
        return scoped_thread_id(self.tenant_id, self.user_id, self.session_id)
