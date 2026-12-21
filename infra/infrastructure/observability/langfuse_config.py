# -*- coding: utf-8 -*-
"""Langfuse → OpenTelemetry 环境变量解析（fail-open）。"""

from __future__ import annotations

import base64
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional


@dataclass(frozen=True)
class LangfuseOtelConfig:
    endpoint: str
    headers: Dict[str, str]


def langfuse_credentials_configured() -> bool:
    public = (os.environ.get("LANGFUSE_PUBLIC_KEY") or "").strip()
    secret = (os.environ.get("LANGFUSE_SECRET_KEY") or "").strip()
    return bool(public and secret)


def resolve_langfuse_base_url() -> str:
    raw = (
        os.environ.get("LANGFUSE_BASE_URL")
        or os.environ.get("LANGFUSE_HOST")
        or "https://cloud.langfuse.com"
    )
    return raw.rstrip("/")


def build_langfuse_auth_header() -> str:
    public = os.environ["LANGFUSE_PUBLIC_KEY"].strip()
    secret = os.environ["LANGFUSE_SECRET_KEY"].strip()
    token = base64.b64encode(f"{public}:{secret}".encode("utf-8")).decode("ascii")
    return f"Basic {token}"


def parse_otlp_headers(raw: str) -> Dict[str, str]:
    """解析 ``OTEL_EXPORTER_OTLP_HEADERS``（逗号分隔 key=value）。"""
    headers: Dict[str, str] = {}
    for part in (raw or "").split(","):
        piece = part.strip()
        if not piece or "=" not in piece:
            continue
        key, value = piece.split("=", 1)
        headers[key.strip()] = value.strip()
    return headers


def format_otlp_headers(headers: Dict[str, str]) -> str:
    return ",".join(f"{k}={v}" for k, v in headers.items())


def resolve_langfuse_otel_config() -> Optional[LangfuseOtelConfig]:
    """从 LANGFUSE_* 推导 OTLP endpoint 与鉴权头。"""
    if not langfuse_credentials_configured():
        return None

    base = resolve_langfuse_base_url()
    endpoint = (os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or "").strip()
    if not endpoint:
        endpoint = f"{base}/api/public/otel/v1/traces"

    headers_raw = (os.environ.get("OTEL_EXPORTER_OTLP_HEADERS") or "").strip()
    if headers_raw:
        headers = parse_otlp_headers(headers_raw)
    else:
        headers = {
            "Authorization": build_langfuse_auth_header(),
            "x-langfuse-ingestion-version": "4",
        }
    return LangfuseOtelConfig(endpoint=endpoint, headers=headers)


def bootstrap_langfuse_env() -> None:
    """将 LANGFUSE_* 同步到 Langfuse SDK 与 OTEL 常用环境变量（不覆盖已有显式配置）。"""
    if not langfuse_credentials_configured():
        return

    base = resolve_langfuse_base_url()
    if not (os.environ.get("LANGFUSE_HOST") or "").strip():
        os.environ["LANGFUSE_HOST"] = base
    if not (os.environ.get("LANGFUSE_BASE_URL") or "").strip():
        os.environ["LANGFUSE_BASE_URL"] = base

    otel_cfg = resolve_langfuse_otel_config()
    if otel_cfg is None:
        return
    if not (os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or "").strip():
        os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] = otel_cfg.endpoint
    if not (os.environ.get("OTEL_EXPORTER_OTLP_HEADERS") or "").strip():
        os.environ["OTEL_EXPORTER_OTLP_HEADERS"] = format_otlp_headers(otel_cfg.headers)


def load_local_env_files(*paths: str) -> None:
    """从 KEY=VALUE 文件加载环境变量（不覆盖已存在的变量）。"""
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            piece = line.strip()
            if not piece or piece.startswith("#") or "=" not in piece:
                continue
            key, value = piece.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def init_langfuse_from_files(repo_root: Optional[str] = None) -> None:
    """启动时加载本地 env 文件并 bootstrap Langfuse/OTEL。"""
    root = Path(repo_root or os.getcwd())
    load_local_env_files(
        str(root / ".env"),
        str(root / "config" / "langfuse.env"),
    )
    bootstrap_langfuse_env()


def resolve_otlp_export_config() -> tuple[Optional[str], Optional[Dict[str, str]]]:
    """返回 (endpoint, headers)；优先 LANGFUSE_*，其次纯 OTEL 环境变量。"""
    bootstrap_langfuse_env()

    endpoint = (os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or "").strip()
    if not endpoint:
        return None, None

    headers_raw = (os.environ.get("OTEL_EXPORTER_OTLP_HEADERS") or "").strip()
    headers = parse_otlp_headers(headers_raw) if headers_raw else None
    if headers is None and langfuse_credentials_configured():
        lf_cfg = resolve_langfuse_otel_config()
        headers = lf_cfg.headers if lf_cfg else None
    return endpoint, headers
