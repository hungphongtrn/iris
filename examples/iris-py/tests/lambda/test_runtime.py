"""Tests for runtime composition helpers (no network, no real DB connection)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from psycopg.conninfo import conninfo_to_dict

from iris.adapters.artifacts import LocalDiskArtifactStore
from iris.adapters.lambda_ import runtime as runtime_module
from iris.adapters.lambda_.runtime import (
    DEFAULT_AGENT_PACKAGE,
    DEFAULT_ARTIFACT_DIR,
    DEFAULT_MODEL_ID,
    Runtime,
    build_runtime,
    dsn_from_secret,
    resolve_dsn,
)
from iris.adapters.lambda_.scheduler import EventBridgeScheduler, RecordingScheduler
from iris.adapters.lambda_.summarizer import DeterministicSummarizer
from iris.adapters.monty import MontySandbox
from iris.adapters.postgres.journal import PgJournal
from iris.adapters.postgres.stream import PgStreamSink
from iris.core.loop import TokenThresholdPolicy

if TYPE_CHECKING:
    from pathlib import Path

    import httpx


def test_dsn_from_secret_builds_encoded_dsn() -> None:
    secret = json.dumps(
        {
            "username": "us er",
            "password": "p@ss:w/rd?",
            "host": "db.example.internal",
            "port": 5432,
            "dbname": "irisdb",
        }
    )
    dsn = dsn_from_secret(secret, {})
    parsed = conninfo_to_dict(dsn)
    assert parsed["user"] == "us er"
    assert parsed["password"] == "p@ss:w/rd?"  # noqa: S105  # test-only dummy credential
    assert parsed["host"] == "db.example.internal"
    assert str(parsed["port"]) == "5432"
    assert parsed["dbname"] == "irisdb"
    assert "us%20er" in dsn
    assert "p%40ss" in dsn


def test_dsn_from_secret_uses_env_fallbacks() -> None:
    secret = json.dumps({"username": "iris", "password": "pw"})
    dsn = dsn_from_secret(
        secret,
        {
            "IRIS_PG_HOST": "proxy.example",
            "IRIS_PG_PORT": "6432",
            "IRIS_PG_DATABASE": "orders",
        },
    )
    parsed = conninfo_to_dict(dsn)
    assert parsed["host"] == "proxy.example"
    assert str(parsed["port"]) == "6432"
    assert parsed["dbname"] == "orders"


def test_dsn_from_secret_rejects_bad_secrets() -> None:
    with pytest.raises(ValueError, match="not valid JSON"):
        dsn_from_secret("not-json", {})
    with pytest.raises(TypeError, match="must be an object"):
        dsn_from_secret("[]", {})
    with pytest.raises(TypeError, match="username and password"):
        dsn_from_secret(json.dumps({"username": "iris"}), {})


def test_resolve_dsn_prefers_direct_dsn_and_uses_secret_loader() -> None:
    assert resolve_dsn({"IRIS_PG_DSN": "postgresql://u:p@h/db"}) == "postgresql://u:p@h/db"
    secret = json.dumps({"username": "iris", "password": "pw", "host": "rds.internal"})
    seen: list[str] = []

    def loader(arn: str) -> str:
        seen.append(arn)
        return secret

    dsn = resolve_dsn(
        {
            "IRIS_RDS_SECRET_ARN": "arn:aws:secretsmanager:us-east-1:1:secret:db",
            "IRIS_PG_DATABASE": "iris",
        },
        load_secret=loader,
    )
    assert seen == ["arn:aws:secretsmanager:us-east-1:1:secret:db"]
    assert "rds.internal" in dsn
    assert "/iris" in dsn
    with pytest.raises(ValueError, match="IRIS_PG_DSN or IRIS_RDS_SECRET_ARN"):
        resolve_dsn({})


def test_build_runtime_composes_deps_from_env_without_connecting(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    env = {
        "IRIS_PG_DSN": "postgresql://iris:iris@127.0.0.1:1/iris",
        "IRIS_MODEL_MODE": "mock",
        "IRIS_AGENT": DEFAULT_AGENT_PACKAGE,
        "IRIS_ARTIFACT_DIR": str(artifacts_dir),
        "IRIS_SCHEDULER_MODE": "recording",
    }
    runtime = build_runtime(env)
    assert isinstance(runtime, Runtime)
    assert isinstance(runtime.journal, PgJournal)
    assert isinstance(runtime.stream, PgStreamSink)
    assert isinstance(runtime.sandbox, MontySandbox)
    assert isinstance(runtime.artifacts, LocalDiskArtifactStore)
    assert isinstance(runtime.scheduler, RecordingScheduler)
    assert runtime.agent_id == "sap-order-agent"
    assert "SAP" in runtime.system_prompt
    assert runtime.model_config.model == DEFAULT_MODEL_ID
    manifest = runtime.registry.manifest()
    assert [tool.name for tool in manifest.tools] == [
        "sap.change_order",
        "sap.get_order",
        "sap.list_orders",
        "sap.order_status",
    ]
    assert [skill.name for skill in manifest.skills] == ["sap_order_change"]
    deps = runtime.drive_deps()
    assert deps.registry is runtime.registry
    assert deps.model is runtime.model
    assert deps.agent_id == "sap-order-agent"
    assert not deps.audit_requests
    assert build_runtime({**env, "IRIS_AUDIT_LLM_REQUESTS": "true"}).drive_deps().audit_requests
    assert DEFAULT_ARTIFACT_DIR.endswith("iris-artifacts")


def test_build_runtime_eventbridge_scheduler_and_errors(tmp_path: Path) -> None:
    base = {
        "IRIS_PG_DSN": "postgresql://iris:iris@127.0.0.1:1/iris",
        "IRIS_MODEL_MODE": "mock",
        "IRIS_ARTIFACT_DIR": str(tmp_path / "artifacts"),
    }
    scheduler_runtime = build_runtime(
        {
            **base,
            "IRIS_SCHEDULER_MODE": "eventbridge",
            "IRIS_EB_TARGET_ARN": "arn:aws:lambda:us-east-1:1:function:iris",
            "IRIS_EB_ROLE_ARN": "arn:aws:iam::1:role/iris-scheduler",
            "IRIS_EB_SCHEDULE_GROUP": "iris-wakes",
        }
    )
    assert isinstance(scheduler_runtime.scheduler, EventBridgeScheduler)
    with pytest.raises(ValueError, match="IRIS_EB_TARGET_ARN"):
        build_runtime({**base, "IRIS_SCHEDULER_MODE": "eventbridge"})
    with pytest.raises(ValueError, match="unsupported IRIS_SCHEDULER_MODE"):
        build_runtime({**base, "IRIS_SCHEDULER_MODE": "bogus"})
    with pytest.raises(ValueError, match="unsupported IRIS_MODEL_MODE"):
        build_runtime({**base, "IRIS_MODEL_MODE": "bogus"})
    with pytest.raises(ValueError, match="IRIS_OPENROUTER_API_KEY"):
        build_runtime({**base, "IRIS_MODEL_MODE": "openrouter"})
    with pytest.raises(ValueError, match="IRIS_APPROVAL_TTL_S"):
        build_runtime({**base, "IRIS_APPROVAL_TTL_S": "nope"})


def test_build_runtime_wires_compaction_and_identity_defaults(tmp_path: Path) -> None:
    env = {
        "IRIS_PG_DSN": "postgresql://iris:iris@127.0.0.1:1/iris",
        "IRIS_MODEL_MODE": "mock",
        "IRIS_ARTIFACT_DIR": str(tmp_path / "artifacts"),
        "IRIS_SCHEDULER_MODE": "recording",
        "IRIS_COMPACT_TOKEN_THRESHOLD": "1234",
        "IRIS_PRINCIPAL_MAP": json.dumps(
            {"arn:aws:iam::1:role/caller": {"tenant_id": "acme", "scopes": ["sap:request"]}}
        ),
        "IRIS_TRUST_BODY_PRINCIPAL": "1",
        "IRIS_RETRY_AFTER_MS": "250",
    }
    runtime = build_runtime(env)
    try:
        assert isinstance(runtime.compaction_policy, TokenThresholdPolicy)
        assert runtime.compaction_policy.threshold == 1234
        assert isinstance(runtime.summarizer, DeterministicSummarizer)
        assert runtime.principal_resolver is not None
        assert runtime.trust_body_principal is True
        assert runtime.retry_after_ms == 250
        deps = runtime.drive_deps()
        assert deps.compaction_policy is runtime.compaction_policy
        assert deps.summarizer is runtime.summarizer
    finally:
        runtime.close()


def test_build_runtime_can_disable_compaction(tmp_path: Path) -> None:
    runtime = build_runtime(
        {
            "IRIS_PG_DSN": "postgresql://iris:iris@127.0.0.1:1/iris",
            "IRIS_MODEL_MODE": "mock",
            "IRIS_ARTIFACT_DIR": str(tmp_path / "artifacts"),
            "IRIS_COMPACT_ENABLED": "0",
        }
    )
    try:
        assert runtime.compaction_policy is None
        assert runtime.summarizer is None
    finally:
        runtime.close()


def test_build_runtime_rejects_bad_edge_config(tmp_path: Path) -> None:
    base = {
        "IRIS_PG_DSN": "postgresql://iris:iris@127.0.0.1:1/iris",
        "IRIS_MODEL_MODE": "mock",
        "IRIS_ARTIFACT_DIR": str(tmp_path / "artifacts"),
    }
    with pytest.raises(ValueError, match="IRIS_PRINCIPAL_MAP"):
        build_runtime({**base, "IRIS_PRINCIPAL_MAP": "not-json"})
    with pytest.raises(ValueError, match="IRIS_COMPACT_TOKEN_THRESHOLD"):
        build_runtime({**base, "IRIS_COMPACT_TOKEN_THRESHOLD": "0"})
    with pytest.raises(ValueError, match="IRIS_TRUST_BODY_PRINCIPAL"):
        build_runtime({**base, "IRIS_TRUST_BODY_PRINCIPAL": "maybe"})


def test_get_runtime_singleton_and_reset(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("IRIS_PG_DSN", "postgresql://iris:iris@127.0.0.1:1/iris")
    monkeypatch.setenv("IRIS_MODEL_MODE", "mock")
    monkeypatch.setenv("IRIS_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("IRIS_SCHEDULER_MODE", "recording")
    runtime_module.reset_runtime()
    try:
        first = runtime_module.get_runtime()
        second = runtime_module.get_runtime()
        assert first is second
        runtime_module.reset_runtime()
        third = runtime_module.get_runtime()
        assert third is not first
    finally:
        runtime_module.reset_runtime()


def test_the_live_model_client_gives_a_model_time_to_think(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    built: list[httpx.Client] = []

    def client(http: httpx.Client, **_: object) -> object:
        built.append(http)
        return object()

    monkeypatch.setattr(runtime_module, "OpenRouterClient", client)
    build_runtime(
        {
            "IRIS_PG_DSN": "postgresql://iris:iris@127.0.0.1:1/iris",
            "IRIS_MODEL_MODE": "openrouter",
            "IRIS_OPENROUTER_API_KEY": "sk-test",
            "IRIS_ARTIFACT_DIR": str(tmp_path / "artifacts"),
            "IRIS_COMPACT_ENABLED": "0",
        }
    )

    assert (built[0].timeout.connect, built[0].timeout.read) == (10.0, 300.0)


def test_build_runtime_reads_the_frozen_system_prompt_setting(tmp_path: Path) -> None:
    env = {
        "IRIS_PG_DSN": "postgresql://iris:iris@127.0.0.1:1/iris",
        "IRIS_MODEL_MODE": "mock",
        "IRIS_ARTIFACT_DIR": str(tmp_path / "artifacts"),
        "IRIS_SCHEDULER_MODE": "recording",
    }
    assert not build_runtime(env).drive_deps().frozen_system_prompt
    frozen = build_runtime({**env, "IRIS_FROZEN_SYSTEM_PROMPT": "true"})
    assert frozen.drive_deps().frozen_system_prompt
    with pytest.raises(ValueError, match="IRIS_FROZEN_SYSTEM_PROMPT"):
        build_runtime({**env, "IRIS_FROZEN_SYSTEM_PROMPT": "maybe"})
