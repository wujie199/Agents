# -*- coding: utf-8 -*-
"""Langfuse 配置解析单元测试。"""

from __future__ import annotations

import base64
import os
from unittest.mock import patch

from infra.infrastructure.observability.langfuse_config import (
    bootstrap_langfuse_env,
    build_langfuse_auth_header,
    langfuse_credentials_configured,
    parse_otlp_headers,
    resolve_langfuse_otel_config,
    resolve_otlp_export_config,
)
from infra.infrastructure.observability.otel_adapter import build_observability_port


def test_langfuse_credentials_configured():
    with patch.dict(os.environ, {"LANGFUSE_PUBLIC_KEY": "pk", "LANGFUSE_SECRET_KEY": "sk"}, clear=True):
        assert langfuse_credentials_configured() is True
    with patch.dict(os.environ, {}, clear=True):
        assert langfuse_credentials_configured() is False


def test_build_langfuse_auth_header():
    env = {
        "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
        "LANGFUSE_SECRET_KEY": "sk-lf-test",
    }
    with patch.dict(os.environ, env, clear=True):
        header = build_langfuse_auth_header()
        raw = base64.b64decode(header.removeprefix("Basic ")).decode()
        assert raw == "pk-lf-test:sk-lf-test"


def test_resolve_langfuse_otel_config_jp_region():
    env = {
        "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
        "LANGFUSE_SECRET_KEY": "sk-lf-test",
        "LANGFUSE_BASE_URL": "https://jp.cloud.langfuse.com",
    }
    with patch.dict(os.environ, env, clear=True):
        cfg = resolve_langfuse_otel_config()
    assert cfg is not None
    assert cfg.endpoint == "https://jp.cloud.langfuse.com/api/public/otel/v1/traces"
    assert cfg.headers["x-langfuse-ingestion-version"] == "4"
    assert cfg.headers["Authorization"].startswith("Basic ")


def test_bootstrap_langfuse_env_sets_otel_vars():
    env = {
        "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
        "LANGFUSE_SECRET_KEY": "sk-lf-test",
        "LANGFUSE_BASE_URL": "https://jp.cloud.langfuse.com",
    }
    with patch.dict(os.environ, env, clear=True):
        bootstrap_langfuse_env()
        assert os.environ["LANGFUSE_HOST"] == "https://jp.cloud.langfuse.com"
        assert "jp.cloud.langfuse.com/api/public/otel" in os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"]
        assert "Authorization=Basic" in os.environ["OTEL_EXPORTER_OTLP_HEADERS"]
        assert "x-langfuse-ingestion-version=4" in os.environ["OTEL_EXPORTER_OTLP_HEADERS"]


def test_parse_otlp_headers():
    parsed = parse_otlp_headers("Authorization=Basic abc,x-langfuse-ingestion-version=4")
    assert parsed["Authorization"] == "Basic abc"
    assert parsed["x-langfuse-ingestion-version"] == "4"


def test_resolve_otlp_export_config_without_langfuse():
    with patch.dict(
        os.environ,
        {"OTEL_EXPORTER_OTLP_ENDPOINT": "http://collector:4318/v1/traces"},
        clear=True,
    ):
        endpoint, headers = resolve_otlp_export_config()
    assert endpoint == "http://collector:4318/v1/traces"
    assert headers is None


def test_build_observability_port_bootstraps_from_langfuse():
    env = {
        "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
        "LANGFUSE_SECRET_KEY": "sk-lf-test",
        "LANGFUSE_BASE_URL": "https://jp.cloud.langfuse.com",
    }
    with patch.dict(os.environ, env, clear=True):
        obs = build_observability_port(service_name="agents-web")
    assert obs._service_name == "agents-web"
