"""Edge-hardening tests: identifier validation, retryable overload and reconnect."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, override

import psycopg
from lambda_helpers import FakeContext, as_dict, drive, invoke, make_memory_runtime, user_input

from iris.adapters.lambda_.events import parse_envelope
from iris.adapters.lambda_.handler import handler
from iris.adapters.lambda_.runtime import build_runtime
from iris.adapters.memory import InMemoryJournal

if TYPE_CHECKING:
    from datetime import datetime
    from pathlib import Path

    from iris.core.types import LeaseToken

BAD_IDENTIFIERS = [
    "s\u0000x",
    "s" * 201,
    "",
    "has space",
    "has/slash",
    "\nnewline",
]


def test_malformed_session_ids_are_rejected_as_400() -> None:
    """NUL, control characters, overlong and empty ids never reach storage."""
    runtime = make_memory_runtime()
    for session_id in BAD_IDENTIFIERS:
        response = drive(runtime, session_id, user_input("hi"))
        assert response["ok"] is False, session_id
        assert response["status"] == 400, session_id
        error = as_dict(response["error"])
        assert error["code"] == "invalid_request"


def test_identifier_validation_covers_wake_fork_and_input_ids() -> None:
    """Every envelope identifier (wake, fork, call, principal) is validated."""
    runtime = make_memory_runtime()
    events = [
        {"op": "wake", "session_id": "s", "wake_id": "w\u0000ake"},
        {"op": "read_stream", "session_id": "s", "request_id": "r\u0000edelivery"},
        {"op": "fork", "source_session_id": "s", "at_offset": 0, "new_session_id": "n\u0000ew"},
        {
            "op": "drive",
            "session_id": "s",
            "input": {
                "type": "approval.decision",
                "call_id": "c\u0000all",
                "approved": True,
                "approver": {"tenant_id": "t", "actor_id": "a", "scopes": []},
            },
        },
        {
            "op": "drive",
            "session_id": "s",
            "input": {
                "type": "user.message",
                "principal": {"tenant_id": "t\u0000enant", "actor_id": "a", "scopes": []},
                "text": "hi",
            },
        },
    ]
    for event in events:
        response = invoke(runtime, event)
        assert response["ok"] is False, event
        assert response["status"] == 400, event


def test_request_id_is_accepted_for_redelivery_dedupe() -> None:
    """The optional request id survives envelope parsing unchanged."""
    envelope = parse_envelope({"op": "read_stream", "session_id": "s", "request_id": "req-1"})
    assert envelope.request_id == "req-1"


def test_valid_identifier_charset_is_accepted() -> None:
    """Generated ids (kind-uuid) and dotted/colon ids stay valid."""
    runtime = make_memory_runtime()
    response = drive(runtime, "tenant:session-1.abc_DEF", user_input("hi"))
    assert response["ok"] is True


class _BrokenJournal(InMemoryJournal):
    """Journal whose lease acquisition simulates a lost DB connection."""

    @override
    def acquire_lease(self, session_id: str, ttl_s: float, now: datetime) -> LeaseToken:
        """Raise the psycopg error a dead connection produces."""
        msg = f"connection refused for {session_id} (ttl={ttl_s}, now={now})"
        raise psycopg.OperationalError(msg)


def test_store_connection_error_maps_to_retryable_503_and_reconnects() -> None:
    """A broken connection is a retryable 503, and the warm connection is discarded."""
    runtime = make_memory_runtime()
    reconnects: list[bool] = []
    runtime = replace(
        runtime,
        journal=_BrokenJournal(clock=runtime.clock.now),
        reconnect=lambda: reconnects.append(True),
    )
    response = drive(runtime, "sess-broken", user_input("hi"))
    assert response["ok"] is False
    assert response["status"] == 503
    assert response["retryable"] is True
    assert isinstance(response["retry_after_ms"], int)
    assert reconnects == [True]


def test_session_busy_maps_to_retryable_409() -> None:
    """A held lease returns 409 with a retry hint instead of a bare outcome."""
    runtime = make_memory_runtime()
    token = runtime.journal.acquire_lease("sess-busy", 60.0, runtime.clock.now())
    try:
        response = drive(runtime, "sess-busy", user_input("hi"))
    finally:
        runtime.journal.release_lease("sess-busy", token)
    assert response["ok"] is False
    assert response["status"] == 409
    assert response["retryable"] is True
    assert isinstance(response["retry_after_ms"], int)


def test_unreachable_database_is_retryable_not_500(tmp_path: Path) -> None:
    """An unreachable Postgres DSN maps to 503 (the scale-attack assertion)."""
    runtime = build_runtime(
        {
            "IRIS_PG_DSN": "postgresql://iris:iris@127.0.0.1:1/iris",
            "IRIS_MODEL_MODE": "mock",
            "IRIS_AGENT": "examples.sap_agent",
            "IRIS_ARTIFACT_DIR": f"{tmp_path!s}/artifacts",
            "IRIS_SCHEDULER_MODE": "recording",
        }
    )
    try:
        response = handler(
            {
                "op": "drive",
                "session_id": "sess-unreachable",
                "input": user_input("hi"),
            },
            FakeContext(),
            runtime=runtime,
        )
    finally:
        runtime.close()
    assert response["ok"] is False
    assert response["status"] == 503
    assert response["retryable"] is True
