"""Postgres-backed handler tests (marked pg; skipped when Postgres is unreachable)."""

from __future__ import annotations

import os
import uuid
from typing import TYPE_CHECKING
from urllib.parse import quote

import psycopg
import pytest
from lambda_helpers import (
    FakeContext,
    approve_input,
    as_dict,
    as_list,
    as_str,
    stream_events,
    stream_next_offset,
    user_input,
)
from psycopg import sql

from examples.sap_agent.scenario import APPROVAL_FINAL_TEXT, APPROVAL_USER_TEXT
from iris.adapters.lambda_.handler import handler
from iris.adapters.lambda_.runtime import Runtime, WarmConnection, build_runtime
from iris.adapters.postgres.schema import migrate

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

pytestmark = pytest.mark.pg

PG_DSN = os.environ.get("IRIS_PG_DSN", "postgresql://iris:iris@localhost:55432/iris")


def _postgres_reachable() -> bool:
    try:
        with psycopg.connect(PG_DSN, connect_timeout=2):
            return True
    except psycopg.OperationalError:
        return False


POSTGRES_AVAILABLE = _postgres_reachable()


@pytest.fixture
def scoped_dsn() -> Iterator[str]:
    if not POSTGRES_AVAILABLE:
        pytest.skip(f"Postgres unreachable at {PG_DSN}")
    schema = f"iris_lambda_{uuid.uuid4().hex[:12]}"
    admin = psycopg.connect(PG_DSN, autocommit=True)
    admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    try:
        yield f"{PG_DSN}?options={quote(f'-c search_path={schema}')}"
    finally:
        admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
        admin.close()


def _event_types(response: dict[str, object]) -> list[str]:
    return [as_str(event["type"]) for event in stream_events(response)]


@pytest.fixture
def pg_runtime(scoped_dsn: str, tmp_path: Path) -> Iterator[Runtime]:
    runtime = build_runtime(
        {
            "IRIS_PG_DSN": scoped_dsn,
            "IRIS_MODEL_MODE": "mock",
            "IRIS_AGENT": "examples.sap_agent",
            "IRIS_ARTIFACT_DIR": str(tmp_path / "artifacts"),
            "IRIS_SCHEDULER_MODE": "recording",
        }
    )
    try:
        yield runtime
    finally:
        runtime.close()


def test_handler_with_pg_deps_runs_full_sap_story(pg_runtime: Runtime, scoped_dsn: str) -> None:
    runtime = pg_runtime
    session_id = "pg-sap-story"
    first = handler(
        {
            "op": "drive",
            "session_id": session_id,
            "input": user_input(APPROVAL_USER_TEXT),
        },
        FakeContext(),
        runtime=runtime,
    )
    assert first["ok"] is True
    outcome1 = as_dict(first["outcome"])
    assert outcome1["type"] == "turn.parked"
    assert outcome1["reason"] == "approval"
    call_id = as_str(outcome1["call_id"])
    assert _event_types(first) == [
        "turn.started",
        "tool.started",
        "tool.completed",
        "tool.parked",
        "approval.requested",
        "turn.parked",
    ]

    second = handler(
        {
            "op": "drive",
            "session_id": session_id,
            "stream_offset": stream_next_offset(first),
            "input": approve_input(call_id),
        },
        FakeContext(),
        runtime=runtime,
    )
    assert second["ok"] is True
    outcome2 = as_dict(second["outcome"])
    assert outcome2["type"] == "turn.done"
    assert outcome2["stop_reason"] == "assistant"
    assert _event_types(second) == [
        "tool.started",
        "tool.completed",
        "tool.started",
        "tool.completed",
        "text.delta",
        "text.delta",
        "turn.done",
    ]
    completed = [event for event in stream_events(second) if event["type"] == "tool.completed"]
    assert completed[0]["status"] == "unconfirmed"
    assert completed[1]["status"] == "ok"
    deltas = [
        as_str(event["delta"]) for event in stream_events(second) if event["type"] == "text.delta"
    ]
    assert APPROVAL_FINAL_TEXT in "".join(deltas)

    read = handler(
        {"op": "read_stream", "session_id": session_id, "offset": 0},
        FakeContext(),
        runtime=runtime,
    )
    assert read["ok"] is True
    event_types = _event_types(read)
    assert event_types.count("approval.requested") == 1
    assert event_types.count("turn.parked") == 1
    assert event_types.count("turn.done") == 1
    assert len(as_list(as_dict(read["stream"])["events"])) == 13

    with psycopg.connect(scoped_dsn, autocommit=True) as conn:
        order_row = conn.execute(
            "SELECT quantity, status, revision, change_attempts, last_correlation_id"
            " FROM sap_orders WHERE order_id = '4711'"
        ).fetchone()
        assert order_row is not None
        assert order_row[0] == 20
        assert order_row[1] == "changed"
        assert order_row[2] == 1
        assert order_row[3] == 1
        assert order_row[4] is not None
        started = conn.execute(
            "SELECT count(*) FROM journal_records"
            " WHERE session_id = %s AND type = 'step.started'"
            " AND payload->>'tool' = 'sap.change_order'",
            (session_id,),
        ).fetchone()
        assert started is not None
        assert started[0] == 1
        unconfirmed = conn.execute(
            "SELECT count(*) FROM journal_records"
            " WHERE session_id = %s AND type = 'step.unconfirmed'",
            (session_id,),
        ).fetchone()
        assert unconfirmed is not None
        assert unconfirmed[0] == 1
        completed_change = conn.execute(
            "SELECT count(*) FROM journal_records"
            " WHERE session_id = %s AND type = 'step.completed'"
            " AND payload->>'step_key' ="
            " (SELECT payload->>'step_key' FROM journal_records"
            "  WHERE session_id = %s AND type = 'step.started'"
            "  AND payload->>'tool' = 'sap.change_order' LIMIT 1)",
            (session_id, session_id),
        ).fetchone()
        assert completed_change is not None
        assert completed_change[0] == 0


def test_warm_connection_reuses_and_reconnects(scoped_dsn: str) -> None:
    provider = WarmConnection(scoped_dsn, on_connect=migrate, idle_ping_s=0.0)
    try:
        first = provider()
        first.execute("SELECT 1")
        second = provider()
        assert second is first
        first.close()
        reconnected = provider()
        assert reconnected is not first
        reconnected.execute("SELECT 1")
    finally:
        provider.close()
    assert reconnected.closed
