from typing import Protocol, Optional, List, Any


class CheckpointerPort(Protocol):
    """图状态快照（短生命周期），与 L2 Session Archive 职责分离。"""

    async def save(
        self,
        thread_id: str,
        tenant_id: str,
        state: dict,
        *,
        session_id: Optional[str] = None,
        parent_id: Optional[str] = None,
        checkpoint_ns: str = "",
        metadata: Optional[dict] = None,
    ) -> str:
        ...

    async def load(
        self,
        thread_id: str,
        tenant_id: str,
        *,
        checkpoint_ns: str = "",
    ) -> Optional[dict]:
        ...

    async def list_threads(
        self, tenant_id: str, *, limit: int = 20
    ) -> List[dict]:
        ...

    async def purge_user(
        self, tenant_id: str, user_id: str, *, checkpoint_ns: str = ""
    ) -> int:
        """删除指定租户/用户的全部 checkpoint 线程。"""
        ...
