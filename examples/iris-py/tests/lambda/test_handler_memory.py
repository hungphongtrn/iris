"""Unit tests for the Lambda handler envelope with in-memory dependencies."""

from __future__ import annotations

import base64
import json
from typing import TYPE_CHECKING

from iris.adapters.lambda_ import runtime as runtime_module
from iris.adapters.lambda_.handler import handler
from iris.adapters.lambda_.principal import IamPrincipalRule, RequestContextPrincipalResolver
from iris.adapters.memory import InMemoryJournal, chat_response
from iris.core.types import TextDelta

if TYPE_CHECKING:
    import pytest

    from iris.adapters.lambda_.runtime import Runtime

from lambda_helpers import (
    BareContext,
    FakeContext,
    as_dict,
    as_list,
    drive,
    invoke,
    make_memory_runtime,
    make_scripted_model,
    stream_events,
    stream_next_offset,
    user_input,
)


def test_invalid_envelopes_return_400_style_errors() -> None:
    runtime = make_memory_runtime()
    for event in (
        {"op": "bogus"},
        {"op": "drive"},
        {"op": "drive", "session_id": "s", "input": {"type": "nope"}},
        {"op": "read_stream", "session_id": "s", "offset": -1},
        {"op": "fork", "source_session_id": "a", "at_offset": -1, "new_session_id": "b"},
        ["not", "an", "object"],
        None,
    ):
        response = invoke(runtime, event)
        assert response["ok"] is False
        assert response["status"] == 400
        error = as_dict(response["error"])
        assert error["code"] in {"invalid_request", "invalid_body"}


def test_drive_happy_path_returns_outcome_and_stream_page() -> None:
    model = make_scripted_model(chat_response(content="Hello from iris"))
    runtime = make_memory_runtime(model=model)
    response = drive(runtime, "sess-1", user_input("hi"))
    assert response["ok"] is True
    assert response["op"] == "drive"
    assert response["session_id"] == "sess-1"
    outcome = as_dict(response["outcome"])
    assert outcome["type"] == "turn.done"
    assert outcome["stop_reason"] == "assistant"
    events = stream_events(response)
    assert [event["type"] for event in events] == ["turn.started", "text.delta", "turn.done"]
    assert stream_next_offset(response) == 3
    stream = as_dict(response["stream"])
    assert stream["up_to_date"] is True

    read = invoke(runtime, {"op": "read_stream", "session_id": "sess-1", "offset": 0})
    assert read["ok"] is True
    assert stream_next_offset(read) == 3
    after = invoke(runtime, {"op": "read_stream", "session_id": "sess-1", "offset": 3})
    assert stream_events(after) == []
    after_stream = as_dict(after["stream"])
    assert after_stream["up_to_date"] is True


def _prune(runtime: Runtime, session_id: str, before_offset: int) -> None:
    journal = runtime.journal
    assert isinstance(journal, InMemoryJournal)
    journal.delete_stream_events(session_id, before_offset)


def _write_events(runtime: Runtime, session_id: str, count: int) -> None:
    """Commit stream events only: a session with no message and no owner."""
    token = runtime.journal.acquire_lease(session_id, 60, runtime.clock.now())
    events = [TextDelta(generation_id="g", delta=str(i)) for i in range(count)]
    runtime.journal.append(session_id, 0, token, "events", [], list(events))
    runtime.journal.release_lease(session_id, token)


def test_read_stream_of_a_deleted_position_is_410() -> None:
    runtime = make_memory_runtime()
    _write_events(runtime, "s", 3)
    _prune(runtime, "s", 2)
    envelope = {"op": "read_stream", "session_id": "s", "offset": 0}

    plain = invoke(runtime, envelope)
    proxied = invoke(runtime, {"requestContext": {}, "httpMethod": "POST", "body": envelope})

    assert proxied["statusCode"] == 410
    body = proxied["body"]
    assert isinstance(body, str)
    assert as_dict(json.loads(body))["error"] == plain["error"]
    assert (plain["ok"], plain["status"]) == (False, 410)
    assert "retryable" not in plain
    error = as_dict(plain["error"])
    assert (error["code"], error["earliest_offset"]) == ("stream_position_gone", 2)


def test_committed_operations_on_a_pruned_stream_keep_their_outcome() -> None:
    model = make_scripted_model(chat_response(content="one"), chat_response(content="two"))
    runtime = make_memory_runtime(model=model)
    drive(runtime, "s", user_input("first"))
    _prune(runtime, "s", 1)
    _write_events(runtime, "no-message", 1)
    _prune(runtime, "no-message", 1)

    responses = [
        drive(runtime, "s", user_input("second")),
        invoke(runtime, {"op": "recover", "session_id": "s"}),
        invoke(runtime, {"op": "recover", "session_id": "no-message"}),
        invoke(runtime, {"op": "wake", "session_id": "s", "wake_id": "stale"}),
        invoke(runtime, {"op": "cancel", "session_id": "s", "run_id": "over"}),
        invoke(runtime, {"op": "create_session", "session_id": "s"}),
    ]

    for response in responses:
        assert response["ok"] is True
        assert response["stream"] is None
        error = as_dict(response["stream_error"])
        assert (error["code"], error["earliest_offset"]) == ("stream_position_gone", 1)
    assert as_dict(responses[0]["outcome"])["type"] == "turn.done"
    assert [as_dict(r["outcome"])["type"] for r in responses[1:5]] == ["noop"] * 4


def test_drive_rejects_invalid_input_and_never_crashes() -> None:
    runtime = make_memory_runtime(model=make_scripted_model(chat_response(content="unused")))
    response = drive(runtime, "sess-bad", {"type": "user.message"})
    assert response["ok"] is False
    assert response["status"] == 400
    error = as_dict(response["error"])
    assert error["code"] == "invalid_request"
    assert as_list(error["details"])


def test_proxy_v2_event_wraps_success_and_base64_body() -> None:
    model = make_scripted_model(
        chat_response(content="Via Function URL"),
        chat_response(content="Decoded base64"),
    )
    caller_arn = "arn:aws:iam::111111111111:role/test-caller"
    runtime = make_memory_runtime(
        model=model,
        principal_resolver=RequestContextPrincipalResolver(
            iam_rules={caller_arn: IamPrincipalRule(tenant_id="acme", scopes=("sap:request",))}
        ),
    )
    proxy_base = {
        "version": "2.0",
        "requestContext": {
            "http": {"method": "POST", "path": "/"},
            "authorizer": {"iam": {"callerArn": caller_arn, "userArn": caller_arn}},
        },
    }
    plain_body = json.dumps(
        {
            "op": "drive",
            "session_id": "sess-http",
            "input": user_input("hello over http"),
        }
    )
    response = invoke(runtime, {**proxy_base, "body": plain_body, "isBase64Encoded": False})
    assert response["statusCode"] == 200
    headers = as_dict(response["headers"])
    assert headers["content-type"] == "application/json"
    raw_body = response["body"]
    assert isinstance(raw_body, str)
    payload = as_dict(json.loads(raw_body))
    assert payload["ok"] is True
    assert as_dict(payload["outcome"])["type"] == "turn.done"
    assert stream_events(payload)[0]["type"] == "turn.started"

    b64_body = json.dumps(
        {
            "op": "drive",
            "session_id": "sess-b64",
            "input": user_input("hello base64"),
        }
    )
    encoded = {
        **proxy_base,
        "body": base64.b64encode(b64_body.encode()).decode(),
        "isBase64Encoded": True,
    }
    decoded_response = invoke(runtime, encoded)
    assert decoded_response["statusCode"] == 200
    decoded_raw = decoded_response["body"]
    assert isinstance(decoded_raw, str)
    decoded_payload = as_dict(json.loads(decoded_raw))
    assert decoded_payload["ok"] is True
    assert as_dict(decoded_payload["outcome"])["type"] == "turn.done"
    text_events = [
        event for event in stream_events(decoded_payload) if event["type"] == "text.delta"
    ]
    assert text_events
    assert text_events[0]["delta"] == "Decoded base64"


def test_proxy_v2_event_validates_body_and_envelope() -> None:
    runtime = make_memory_runtime()
    base = {
        "version": "2.0",
        "requestContext": {"http": {"method": "POST", "path": "/"}},
    }
    for body in (None, "", "not-json", json.dumps({"op": "bogus"}), json.dumps([])):
        response = invoke(runtime, {**base, "body": body})
        assert response["statusCode"] == 400
        raw_body = response["body"]
        assert isinstance(raw_body, str)
        payload = as_dict(json.loads(raw_body))
        assert payload["ok"] is False
        error = as_dict(payload["error"])
        assert error["code"] in {"invalid_body", "invalid_json", "invalid_request"}
    bad_b64 = invoke(runtime, {**base, "body": "!!not-base64!!", "isBase64Encoded": True})
    assert bad_b64["statusCode"] == 400
    bad_body = bad_b64["body"]
    assert isinstance(bad_body, str)
    bad_payload = as_dict(json.loads(bad_body))
    assert as_dict(bad_payload["error"])["code"] == "invalid_body"

    ok_b64 = invoke(
        runtime,
        {
            **base,
            "body": base64.b64encode(
                json.dumps({"op": "read_stream", "session_id": "empty", "offset": 0}).encode()
            ).decode(),
            "isBase64Encoded": True,
        },
    )
    assert ok_b64["statusCode"] == 200
    ok_body = ok_b64["body"]
    assert isinstance(ok_body, str)
    payload = as_dict(json.loads(ok_body))
    assert payload["ok"] is True
    assert stream_events(payload) == []


def test_create_session_read_stream_and_fork() -> None:
    model = make_scripted_model(chat_response(content="created"))
    runtime = make_memory_runtime(model=model)
    created = invoke(runtime, {"op": "create_session"})
    assert created["ok"] is True
    session_id = created["session_id"]
    assert isinstance(session_id, str)
    assert session_id

    explicit = invoke(runtime, {"op": "create_session", "session_id": "explicit"})
    assert explicit["ok"] is True
    assert explicit["session_id"] == "explicit"
    again = invoke(runtime, {"op": "create_session", "session_id": "explicit"})
    assert again["ok"] is True

    with_input = invoke(
        runtime,
        {"op": "create_session", "session_id": "with-input", "input": user_input("hello")},
    )
    assert with_input["op"] == "create_session"
    assert as_dict(with_input["outcome"])["type"] == "turn.done"
    assert stream_next_offset(with_input) == 3

    records = runtime.journal.read("with-input").records
    assert len(records) >= 4
    fork_at = runtime.journal.read("with-input").tail_offset
    forked = invoke(
        runtime,
        {
            "op": "fork",
            "source_session_id": "with-input",
            "at_offset": fork_at,
            "new_session_id": "forked",
        },
    )
    assert forked["ok"] is True
    assert forked["op"] == "fork"
    assert len(runtime.journal.read("forked").records) == len(records)
    conflict = invoke(
        runtime,
        {
            "op": "fork",
            "source_session_id": "with-input",
            "at_offset": 0,
            "new_session_id": "forked",
        },
    )
    assert conflict["ok"] is False
    assert conflict["status"] == 409
    conflict_error = as_dict(conflict["error"])
    assert conflict_error["code"] == "conflict"


def test_wake_op_maps_resume_delay_and_stale_wake_is_noop() -> None:
    model = make_scripted_model(chat_response(content="done"))
    runtime = make_memory_runtime(model=model)
    first = drive(runtime, "sess-wake", user_input("hello"))
    assert as_dict(first["outcome"])["type"] == "turn.done"
    wake = invoke(
        runtime,
        {"op": "wake", "session_id": "sess-wake", "wake_id": "wake-stale"},
    )
    assert wake["ok"] is True
    assert wake["op"] == "wake"
    outcome = as_dict(wake["outcome"])
    assert outcome["type"] == "noop"
    assert outcome["reason"] == "stale_wake"


def test_deadline_derived_from_remaining_time_pauses_before_llm() -> None:
    model = make_scripted_model(chat_response(content="never called"))
    runtime = make_memory_runtime(model=model)
    response = drive(runtime, "sess-deadline", user_input("hello"), remaining_ms=1_000)
    outcome = as_dict(response["outcome"])
    assert outcome["type"] == "turn.parked"
    assert outcome["reason"] == "deadline"
    assert outcome["wake_at"] is None
    assert model.requests == []
    events = stream_events(response)
    assert [event["type"] for event in events] == ["turn.started", "turn.parked"]
    assert events[1]["reason"] == "deadline"


def test_context_without_remaining_time_still_drives() -> None:
    model = make_scripted_model(chat_response(content="no deadline"))
    runtime = make_memory_runtime(model=model)
    response = handler(
        {
            "op": "drive",
            "session_id": "sess-bare",
            "input": user_input("hello"),
        },
        BareContext(),
        runtime=runtime,
    )
    assert response["ok"] is True
    assert as_dict(response["outcome"])["type"] == "turn.done"


def test_configuration_error_returns_500_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("IRIS_PG_DSN", raising=False)
    monkeypatch.delenv("IRIS_RDS_SECRET_ARN", raising=False)
    runtime_module.reset_runtime()
    try:
        result = handler(
            {"op": "read_stream", "session_id": "s", "offset": 0},
            FakeContext(),
        )
    finally:
        runtime_module.reset_runtime()
    assert result["ok"] is False
    assert result["status"] == 500
    error = as_dict(result["error"])
    assert error["code"] == "configuration_error"
