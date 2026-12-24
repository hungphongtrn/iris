"""R1-LEAD-02: session operations must enforce the session owner's tenant.

A session's tenant is fixed by the Principal on its first user.message
(session.created). drive/read_stream/fork/wake must reject a caller from another
tenant, and an approval needs both the required scope and the same tenant.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from iris.adapters.memory import chat_response, execute_call
from tests.attack.round1.lead.helpers import (
    PRINCIPAL_A,
    PRINCIPAL_B,
    SESSION_ID,
    TENANT_A_ARN,
    TENANT_B_ARN,
    approval_input,
    invoke,
    make_runtime,
    proxy_event,
    response_payload,
    response_status,
    tenant_resolver,
    user_input,
)

if TYPE_CHECKING:
    from iris.adapters.lambda_.runtime import Runtime


def _owned_session(runtime: Runtime) -> None:
    """Create SESSION_ID owned by tenant-a through a trusted direct invoke."""
    response = invoke(
        runtime,
        {
            "op": "drive",
            "session_id": SESSION_ID,
            "input": user_input("hello", principal=PRINCIPAL_A),
        },
    )
    assert response["ok"] is True


def test_cross_tenant_drive_is_denied() -> None:
    """A tenant-b caller cannot drive tenant-a's session."""
    runtime = make_runtime(resolver=tenant_resolver())
    _owned_session(runtime)
    event = proxy_event(
        {
            "op": "drive",
            "session_id": SESSION_ID,
            "input": user_input("steal", principal=PRINCIPAL_A),
        },
        caller_arn=TENANT_B_ARN,
    )
    response = invoke(runtime, event)
    assert response_status(response) in {403, 404}


def test_cross_tenant_read_stream_is_denied() -> None:
    """A tenant-b caller cannot read tenant-a's client stream."""
    runtime = make_runtime(resolver=tenant_resolver())
    _owned_session(runtime)
    event = proxy_event(
        {"op": "read_stream", "session_id": SESSION_ID, "offset": 0},
        caller_arn=TENANT_B_ARN,
    )
    response = invoke(runtime, event)
    assert response_status(response) in {403, 404}


def test_cross_tenant_wake_is_denied() -> None:
    """A tenant-b caller cannot wake tenant-a's session."""
    runtime = make_runtime(resolver=tenant_resolver())
    _owned_session(runtime)
    event = proxy_event(
        {"op": "wake", "session_id": SESSION_ID, "wake_id": "wake-stale"},
        caller_arn=TENANT_B_ARN,
    )
    response = invoke(runtime, event)
    assert response_status(response) in {403, 404}


def test_cross_tenant_fork_is_denied() -> None:
    """A tenant-b caller cannot fork tenant-a's session."""
    runtime = make_runtime(resolver=tenant_resolver())
    _owned_session(runtime)
    event = proxy_event(
        {
            "op": "fork",
            "source_session_id": SESSION_ID,
            "at_offset": 0,
            "new_session_id": "lead-forked",
        },
        caller_arn=TENANT_B_ARN,
    )
    response = invoke(runtime, event)
    assert response_status(response) in {403, 404}


def test_cross_tenant_approval_is_denied_even_with_scope() -> None:
    """A tenant-b approver with the right scope is rejected; tenant-a succeeds."""
    runtime = make_runtime(
        steps=[
            chat_response(content="ok"),
            chat_response(
                tool_calls=[execute_call("c1", 'tools.call {"name": "danger", "args": {}}')]
            ),
            chat_response(content="done"),
        ],
        resolver=tenant_resolver(),
        approval_tool=True,
    )
    _owned_session(runtime)
    first = invoke(
        runtime,
        {
            "op": "drive",
            "session_id": SESSION_ID,
            "input": user_input("please change", principal=PRINCIPAL_A),
        },
    )
    outcome = response_payload(first)["outcome"]
    assert isinstance(outcome, dict)
    assert outcome["type"] == "turn.parked"
    call_id = outcome["call_id"]
    assert isinstance(call_id, str)

    cross = invoke(
        runtime,
        proxy_event(
            {
                "op": "drive",
                "session_id": SESSION_ID,
                "input": approval_input(call_id, approver=PRINCIPAL_A),
            },
            caller_arn=TENANT_B_ARN,
        ),
    )
    assert response_status(cross) in {403, 404}

    own = invoke(
        runtime,
        proxy_event(
            {
                "op": "drive",
                "session_id": SESSION_ID,
                "input": approval_input(call_id, approver=PRINCIPAL_B),
            },
            caller_arn=TENANT_A_ARN,
        ),
    )
    assert response_status(own) == 200
    own_payload = response_payload(own)
    assert own_payload["ok"] is True
    own_outcome = own_payload["outcome"]
    assert isinstance(own_outcome, dict)
    assert own_outcome["type"] == "turn.done"


def test_same_tenant_read_stream_is_allowed() -> None:
    """The owner tenant can read its own stream."""
    runtime = make_runtime(resolver=tenant_resolver())
    _owned_session(runtime)
    event = proxy_event(
        {"op": "read_stream", "session_id": SESSION_ID, "offset": 0},
        caller_arn=TENANT_A_ARN,
    )
    response = invoke(runtime, event)
    assert response_status(response) == 200
    assert response_payload(response)["ok"] is True
