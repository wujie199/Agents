"""IdentityPort：租户/用户校验与文档 ACL 解析（默认 fail-closed）。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import FrozenSet, Optional

import yaml

from contracts.domain.context import ACL


def _env_flag(name: str, default: bool) -> bool:
    raw = (os.environ.get(name) or "").strip().lower()
    if not raw:
        return default
    return raw not in ("0", "false", "no", "off")


class IdentityPortAdapter:
    def __init__(
        self,
        config_path: Optional[str] = None,
        *,
        unconfigured_allow_all_docs: Optional[bool] = None,
        unregistered_own_docs: Optional[bool] = None,
    ):
        self._config_path = config_path
        self._tenants: dict = {}
        self._users: dict = {}
        self._acl_cache: dict = {}
        # 无 identity 用户表时：开发默认放开，生产可用环境变量关掉
        if unconfigured_allow_all_docs is None:
            unconfigured_allow_all_docs = _env_flag(
                "RAG_ACL_UNCONFIGURED_ALLOW_ALL", True
            )
        self._unconfigured_allow_all_docs = bool(unconfigured_allow_all_docs)
        # 用户表存在但当前用户未登记（或登记项为空）：默认可读本人 owner 文档
        if unregistered_own_docs is None:
            unregistered_own_docs = _env_flag(
                "RAG_ACL_UNREGISTERED_OWN_DOCS", True
            )
        self._unregistered_own_docs = bool(unregistered_own_docs)

        if config_path:
            self._load_config(config_path)

    def _load_config(self, config_path: str) -> None:
        path = Path(config_path)
        if not path.exists():
            return

        with path.open("r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}

        self._tenants = config.get("tenants", {}) or {}
        self._users = config.get("users", {}) or {}
        acl_cfg = config.get("acl") or {}
        if "unconfigured_allow_all_docs" in acl_cfg:
            self._unconfigured_allow_all_docs = bool(
                acl_cfg.get("unconfigured_allow_all_docs")
            )
        if "unregistered_own_docs" in acl_cfg:
            self._unregistered_own_docs = bool(
                acl_cfg.get("unregistered_own_docs")
            )

    def validate_tenant(self, tenant_id: str) -> bool:
        if not tenant_id:
            return False
        if not self._tenants:
            return True
        return tenant_id in self._tenants

    def validate_user(self, tenant_id: str, user_id: str) -> bool:
        if not tenant_id or not user_id:
            return False
        if not self._users:
            return True

        tenant_users = self._users.get(tenant_id, {})
        return user_id in tenant_users

    def resolve_acl(
        self,
        tenant_id: str,
        user_id: str,
        channel: str,
    ) -> ACL:
        cache_key = f"{tenant_id}:{user_id}:{channel}"
        if cache_key in self._acl_cache:
            return self._acl_cache[cache_key]

        tool_names: FrozenSet[str] = frozenset(
            [
                "read_json_all_title",
                "read_json_context_by_title",
                "save_result_2_json",
            ]
        )
        mcp_servers: FrozenSet[str] = frozenset()
        doc_ids: FrozenSet[str] = frozenset()
        allow_all_docs = False
        allow_missing_doc_id = False
        cross_user_docs = False

        user_config: dict = {}
        user_registered = False
        if self._users and tenant_id in self._users:
            tenant_users = self._users[tenant_id] or {}
            if user_id in tenant_users:
                user_registered = True
                user_config = dict(tenant_users.get(user_id) or {})

        if user_registered and user_config:
            if "tools" in user_config:
                tool_names = frozenset(user_config["tools"])
            if "mcp_servers" in user_config:
                mcp_servers = frozenset(user_config["mcp_servers"])
            raw_docs = user_config.get("doc_ids")
            if user_config.get("allow_all_docs") is True:
                allow_all_docs = True
            elif isinstance(raw_docs, (list, tuple, set)) and any(
                str(x).strip() == "*" for x in raw_docs
            ):
                allow_all_docs = True
            elif isinstance(raw_docs, (list, tuple, set)):
                doc_ids = frozenset(str(x) for x in raw_docs if str(x).strip())
            if "allow_missing_doc_id" in user_config:
                allow_missing_doc_id = bool(user_config.get("allow_missing_doc_id"))
            elif allow_all_docs:
                allow_missing_doc_id = True
            if "cross_user_docs" in user_config:
                cross_user_docs = bool(user_config.get("cross_user_docs"))
            # 已登记但未配 doc_ids/allow_all → 仅本人文档
            if (
                not allow_all_docs
                and not doc_ids
                and self._unregistered_own_docs
            ):
                allow_all_docs = True
                cross_user_docs = bool(user_config.get("cross_user_docs", False))
                allow_missing_doc_id = False
        elif user_registered and not user_config:
            # 登记项为空 {}：默认可读本人文档
            if self._unregistered_own_docs:
                allow_all_docs = True
                cross_user_docs = False
                allow_missing_doc_id = False
        elif not self._users:
            # 未配置任何用户表：按 unconfigured 策略（dev 默认放开）
            allow_all_docs = self._unconfigured_allow_all_docs
            allow_missing_doc_id = allow_all_docs
            cross_user_docs = False
        elif self._unregistered_own_docs:
            # 有用户表但当前用户未登记：doc 门放开，靠 owner 隔离本人上传
            allow_all_docs = True
            cross_user_docs = False
            allow_missing_doc_id = False
        # else: unregistered_own_docs=false → fail-closed 空白名单

        acl = ACL(
            doc_ids=doc_ids,
            tool_names=tool_names,
            mcp_servers=mcp_servers,
            allow_all_docs=allow_all_docs,
            allow_missing_doc_id=allow_missing_doc_id,
            cross_user_docs=cross_user_docs,
        )

        self._acl_cache[cache_key] = acl
        return acl

    def get_tenant_config(self, tenant_id: str) -> dict:
        if not self._tenants:
            return {}
        return self._tenants.get(tenant_id, {})

    def get_user_config(self, tenant_id: str, user_id: str) -> dict:
        if not self._users:
            return {}
        tenant_users = self._users.get(tenant_id, {})
        return tenant_users.get(user_id, {})

    def clear_cache(self) -> None:
        self._acl_cache.clear()
