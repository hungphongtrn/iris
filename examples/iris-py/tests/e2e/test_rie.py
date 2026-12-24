"""End-to-end test of the full SAP story through the Lambda RIE container.

Requires docker (docker compose). Starts Postgres + the Lambda image via
`docker compose up -d --build lambda`, invokes the Runtime Interface Emulator
endpoint over HTTP, and asserts outcomes, client stream events, journal records
and the final sap_orders state. Skipped cleanly when docker is unavailable.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import httpx
import psycopg
import pytest

from examples.sap_agent.backend import ensure_schema, seed_demo_orders
from examples.sap_agent.scenario import (
    APPROVAL_FINAL_TEXT,
    APPROVAL_USER_TEXT,
    DELAY_FINAL_TEXT,
    DELAY_USER_TEXT,
)

pytestmark = [pytest.mark.pg, pytest.mark.e2e]

ROOT = Path(__file__).resolve().parents[2]
INVOKE_URL = "http://localhost:9000/2015-03-31/functions/function/invocations"
COMPOSE_UP_TIMEOUT_S = 600
READY_TIMEOUT_S = 120
HTTP_TIMEOUT_S = 120.0
E2E_PG_DSN = os.environ.get("IRIS_E2E_PG_DSN", "postgresql://iris:iris@localhost:55432/iris")


def _as_dict(value: object) -> dict[str, object]:
    assert isinstance(value, dict)
    return cast("dict[str, object]", value)


def _as_list(value: object) -> list[object]:
    assert isinstance(value, list)
    return cast("list[object]", value)


def _as_str(value: object) -> str:
    assert isinstance(value, str)
    return value


def _events(body: dict[str, object]) -> list[dict[str, object]]:
    stream = _as_dict(body["stream"])
    return [_as_dict(event) for event in _as_list(stream["events"])]


def _next_offset(body: dict[str, object]) -> int:
    stream = _as_dict(body["stream"])
    offset = stream["next_offset"]
    assert isinstance(offset, int)
    return offset


def _docker_binary() -> str | None:
    docker = shutil.which("docker")
    if docker is None:
        return None
    try:
        probe = subprocess.run(  # noqa: S603  # fixed docker probe in test
            [docker, "info"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return docker if probe.returncode == 0 else None


DOCKER = _docker_binary()


def _start_stack(docker: str) -> None:
    result = subprocess.run(  # noqa: S603  # fixed docker compose command in test
        [docker, "compose", "up", "-d", "--build", "lambda"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=COMPOSE_UP_TIMEOUT_S,
        check=False,
    )
    assert result.returncode == 0, (
        f"docker compose up failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


def _wait_ready(client: httpx.Client) -> None:
    deadline = time.monotonic() + READY_TIMEOUT_S
    last_error = ""
    while time.monotonic() < deadline:
        try:
            response = client.post(INVOKE_URL, json={"op": "bogus"})
            if response.status_code == 200:
                body = response.json()
                if isinstance(body, dict) and body.get("status") == 400:
                    return
                last_error = f"unexpected readiness body: {response.text[:200]}"
            else:
                last_error = f"HTTP {response.status_code}: {response.text[:200]}"
        except httpx.HTTPError as exc:
            last_error = str(exc)
        time.sleep(1.0)
    msg = f"Lambda RIE did not become ready at {INVOKE_URL}: {last_error}"
    raise AssertionError(msg)


def _reset_orders() -> None:
    with psycopg.connect(E2E_PG_DSN, autocommit=True) as conn:
        ensure_schema(conn)
        with conn.transaction():
            conn.execute("DELETE FROM sap_orders WHERE order_id IN ('4711', '4712')")
        seed_demo_orders(conn)
        with conn.transaction():
            conn.execute(
                "UPDATE sap_orders SET quantity = 5, status = 'open', revision = 0,"
                " change_attempts = 0, last_correlation_id = NULL WHERE order_id = '4711'"
            )
            conn.execute(
                "UPDATE sap_orders SET quantity = 3, status = 'open', revision = 0,"
                " change_attempts = 0, last_correlation_id = NULL WHERE order_id = '4712'"
            )


def _order_row(order_id: str) -> tuple[object, ...]:
    with psycopg.connect(E2E_PG_DSN, autocommit=True) as conn:
        row = conn.execute(
            "SELECT quantity, status, revision, change_attempts, last_correlation_id"
            " FROM sap_orders WHERE order_id = %s",
            (order_id,),
        ).fetchone()
    assert row is not None
    return row


def _journal_count(session_id: str, record_type: str, tool: str | None = None) -> int:
    with psycopg.connect(E2E_PG_DSN, autocommit=True) as conn:
        if tool is None:
            row = conn.execute(
                "SELECT count(*) FROM journal_records WHERE session_id = %s AND type = %s",
                (session_id, record_type),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT count(*) FROM journal_records"
                " WHERE session_id = %s AND type = %s AND payload->>'tool' = %s",
                (session_id, record_type, tool),
            ).fetchone()
    assert row is not None
    return int(row[0])


def _completed_change_count(session_id: str) -> int:
    with psycopg.connect(E2E_PG_DSN, autocommit=True) as conn:
        row = conn.execute(
            "SELECT count(*) FROM journal_records"
            " WHERE session_id = %s AND type = 'step.completed'"
            " AND payload->>'step_key' = ("
            "   SELECT payload->>'step_key' FROM journal_records"
            "   WHERE session_id = %s AND type = 'step.started'"
            "   AND payload->>'tool' = 'sap.change_order' LIMIT 1)",
            (session_id, session_id),
        ).fetchone()
    assert row is not None
    return int(row[0])


def _user_principal(actor: str = "alice") -> dict[str, object]:
    return {"tenant_id": "acme", "actor_id": actor, "scopes": ["sap:request"]}


def _approver() -> dict[str, object]:
    return {"tenant_id": "acme", "actor_id": "manager", "scopes": ["sap:approve"]}


def _user_message(text: str) -> dict[str, object]:
    return {"type": "user.message", "principal": _user_principal(), "text": text}


class _Recorder:
    """Invoke the RIE endpoint, timing each call and recording labels."""

    def __init__(self, client: httpx.Client) -> None:
        self._client = client
        self.timings_ms: list[tuple[str, float]] = []

    def invoke(self, label: str, payload: dict[str, object]) -> dict[str, object]:
        started = time.perf_counter()
        response = self._client.post(INVOKE_URL, json=payload)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.timings_ms.append((label, elapsed_ms))
        assert response.status_code == 200, response.text[:500]
        parsed = response.json()
        assert isinstance(parsed, dict), response.text[:500]
        return cast("dict[str, object]", parsed)


def test_full_sap_story_through_rie() -> None:  # noqa: PLR0915  # full e2e story assertions
    if DOCKER is None:
        pytest.skip("docker is not available")
    _start_stack(DOCKER)
    _reset_orders()

    session_approval = f"e2e-approval-{uuid.uuid4().hex[:8]}"
    session_delay = f"e2e-delay-{uuid.uuid4().hex[:8]}"

    with httpx.Client(timeout=HTTP_TIMEOUT_S) as client:
        _wait_ready(client)
        recorder = _Recorder(client)

        # --- Story 1: approval -> timeout/unconfirmed -> verify -> report ---
        first = recorder.invoke(
            "approval.user_message",
            {
                "op": "drive",
                "session_id": session_approval,
                "input": _user_message(APPROVAL_USER_TEXT),
            },
        )
        assert first["ok"] is True
        outcome1 = _as_dict(first["outcome"])
        assert outcome1["type"] == "turn.parked"
        assert outcome1["reason"] == "approval"
        call_id = _as_str(outcome1["call_id"])
        assert [event["type"] for event in _events(first)] == [
            "turn.started",
            "tool.started",
            "tool.completed",
            "tool.parked",
            "approval.requested",
            "turn.parked",
        ]
        approval_event = next(
            event for event in _events(first) if event["type"] == "approval.requested"
        )
        assert approval_event["required_scope"] == "sap:approve"
        assert approval_event["args"] == {"order_id": "4711", "quantity": 20}

        second = recorder.invoke(
            "approval.approve",
            {
                "op": "drive",
                "session_id": session_approval,
                "stream_offset": _next_offset(first),
                "input": {
                    "type": "approval.decision",
                    "call_id": call_id,
                    "approved": True,
                    "approver": _approver(),
                },
            },
        )
        assert second["ok"] is True
        outcome2 = _as_dict(second["outcome"])
        assert outcome2["type"] == "turn.done"
        assert outcome2["stop_reason"] == "assistant"
        assert [event["type"] for event in _events(second)] == [
            "tool.started",
            "tool.completed",
            "tool.started",
            "tool.completed",
            "text.delta",
            "text.delta",
            "turn.done",
        ]
        completed = [event for event in _events(second) if event["type"] == "tool.completed"]
        assert completed[0]["tool"] == "sap.change_order"
        assert completed[0]["status"] == "unconfirmed"
        assert completed[1]["tool"] == "sap.order_status"
        assert completed[1]["status"] == "ok"
        deltas = [
            _as_str(event["delta"]) for event in _events(second) if event["type"] == "text.delta"
        ]
        assert APPROVAL_FINAL_TEXT in "".join(deltas)

        read_stream = recorder.invoke(
            "approval.read_stream",
            {
                "op": "read_stream",
                "session_id": session_approval,
                "offset": 0,
            },
        )
        assert read_stream["ok"] is True
        stream_events = _events(read_stream)
        stream_types = [_as_str(event["type"]) for event in stream_events]
        assert len(stream_events) == 13
        assert stream_types.count("tool.parked") == 1
        assert stream_types.count("approval.requested") == 1
        assert stream_types.count("turn.parked") == 1
        assert stream_types.count("turn.done") == 1
        assert stream_types.count("text.delta") == 2

        order_4711 = _order_row("4711")
        assert order_4711[0] == 20
        assert order_4711[1] == "changed"
        assert order_4711[2] == 1
        assert order_4711[3] == 1
        assert order_4711[4] is not None
        assert _journal_count(session_approval, "step.started", "sap.change_order") == 1
        assert _journal_count(session_approval, "step.unconfirmed") == 1
        assert _completed_change_count(session_approval) == 0
        assert _journal_count(session_approval, "step.started", "sap.order_status") == 1

        # --- Story 2: approval -> busy Pending -> delay park -> wake -> retry ---
        delay_first = recorder.invoke(
            "delay.user_message",
            {
                "op": "drive",
                "session_id": session_delay,
                "input": _user_message(DELAY_USER_TEXT),
            },
        )
        delay_outcome1 = _as_dict(delay_first["outcome"])
        assert delay_outcome1["type"] == "turn.parked"
        assert delay_outcome1["reason"] == "approval"
        delay_call_id = _as_str(delay_outcome1["call_id"])

        delay_second = recorder.invoke(
            "delay.approve",
            {
                "op": "drive",
                "session_id": session_delay,
                "stream_offset": _next_offset(delay_first),
                "input": {
                    "type": "approval.decision",
                    "call_id": delay_call_id,
                    "approved": True,
                    "approver": _approver(),
                },
            },
        )
        delay_outcome2 = _as_dict(delay_second["outcome"])
        assert delay_outcome2["type"] == "turn.parked"
        assert delay_outcome2["reason"] == "delay"
        assert delay_second["wake_scheduled"] is True
        wake_id = _as_str(delay_outcome2["wake_id"])
        wake_at = _as_str(delay_outcome2["wake_at"])
        parsed_wake = datetime.fromisoformat(wake_at)
        assert parsed_wake.tzinfo is not None
        wait_s = (parsed_wake - datetime.now(UTC)).total_seconds() + 0.1
        if wait_s > 0:
            time.sleep(min(wait_s, 5.0))
        parked_events = [event for event in _events(delay_second) if event["type"] == "turn.parked"]
        assert parked_events
        assert parked_events[-1]["reason"] == "delay"
        pending_row = _order_row("4712")
        assert pending_row[0] == 3
        assert pending_row[2] == 0
        assert pending_row[3] == 1

        delay_third = recorder.invoke(
            "delay.wake",
            {
                "op": "wake",
                "session_id": session_delay,
                "wake_id": wake_id,
                "stream_offset": _next_offset(delay_second),
            },
        )
        delay_outcome3 = _as_dict(delay_third["outcome"])
        assert delay_outcome3["type"] == "turn.done"
        assert delay_outcome3["stop_reason"] == "assistant"
        completed3 = [event for event in _events(delay_third) if event["type"] == "tool.completed"]
        assert [event["tool"] for event in completed3] == [
            "sap.change_order",
            "sap.order_status",
        ]
        assert all(event["status"] == "ok" for event in completed3)
        deltas3 = [
            _as_str(event["delta"])
            for event in _events(delay_third)
            if event["type"] == "text.delta"
        ]
        assert DELAY_FINAL_TEXT in "".join(deltas3)
        order_4712 = _order_row("4712")
        assert order_4712[0] == 9
        assert order_4712[1] == "changed"
        assert order_4712[2] == 1
        assert order_4712[3] == 2
        assert _journal_count(session_delay, "step.pending") == 1
        assert _journal_count(session_delay, "step.unconfirmed") == 0
        assert _journal_count(session_delay, "step.started", "sap.change_order") == 2
        assert _completed_change_count(session_delay) == 1
        assert _journal_count(session_delay, "step.started", "sap.order_status") == 1

        # --- Proxy event mapping through the same RIE endpoint ---
        proxy_payload: dict[str, object] = {
            "version": "2.0",
            "requestContext": {"http": {"method": "POST", "path": "/"}},
            "body": json.dumps({"op": "create_session", "session_id": "e2e-proxy"}),
            "isBase64Encoded": False,
        }
        proxy_result = recorder.invoke("proxy.create_session", proxy_payload)
        assert proxy_result["statusCode"] == 200
        proxy_body = _as_dict(json.loads(_as_str(proxy_result["body"])))
        assert proxy_body["ok"] is True
        assert proxy_body["session_id"] == "e2e-proxy"

        summary = {
            "invocations": len(recorder.timings_ms),
            "timings_ms": [
                {"label": label, "ms": round(ms, 1)} for label, ms in recorder.timings_ms
            ],
            "order_4711": list(_order_row("4711")),
            "order_4712": list(_order_row("4712")),
            "sessions": [session_approval, session_delay],
        }
        sys.stdout.write("E2E_SUMMARY " + json.dumps(summary) + "\n")
        assert len(recorder.timings_ms) == 7
