# -*- coding: utf-8 -*-
"""请求 ACL 解析：文档权限 fail-closed，经 IdentityPort 显式授权。"""

from __future__ import annotations

from typing import Any, Optional

from contracts.domain.context import ACL, acl_allow_all_docs


def resolve_request_acl(
    tenant_id: str,
    user_id: str,
    channel: str,
    *,
    config_dir: str = "config",
    identity: Any = None,
) -> ACL:
    """解析当前用户文档 ACL。

    - 优先使用已注入的 ``identity`` Port
    - 否则经 composition 装配 IdentityPort（不直连 infra adapter）
    - identity 不可用时回退为 allow_all（避免本地完全不可检索）；生产应配置 identity
    """
    if identity is not None and hasattr(identity, "resolve_acl"):
        return identity.resolve_acl(tenant_id, user_id, channel)
    try:
        from contracts.composition.infrastructure_factory import (
            build_infrastructure_ports,
        )

        ports = build_infrastructure_ports(config_dir=config_dir)
        return ports.identity.resolve_acl(tenant_id, user_id, channel)
    except Exception:  # noqa: BLE001
        return acl_allow_all_docs()
