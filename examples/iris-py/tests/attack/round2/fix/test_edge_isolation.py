"""R2-FIX: tenant isolation and conflict mapping at the Lambda edge.

Round 1 added the tenant check for drive/read_stream/fork/wake. These extend it to
the two remaining envelope shapes: create_session against a session owned by
another tenant (with and without an initial input) and fork into an id that
already exists (must be 409, never an overwrite).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from tests.attack.round1.lead.helpers import (
    TENANT_A_ARN,
    TENANT_B_ARN,
    invoke,
    make_runtime,
    proxy_event,
    response_status,
    tenant_resolver,
    user_input,
)

if TYPE_CHECKING:
    from iris.adapters.lambda_.runtime import Runtime


def _create_owned_session(session_id: str) -> Runtime:
    """Create a session owned by tenant-a through the proxy path."""
    runtime = make_runtime(resolver=tenant_resolver())
    response = invoke(
        runtime,
        proxy_event(
            {
                "op": "create_session",
                "session_id": session_id,
                "input": user_input("owner message"),
            },
            caller_arn=TENANT_A_ARN,
        ),
    )
    assert response_status(response) == 200
    return runtime


def test_cross_tenant_create_session_without_input_is_denied() -> None:
    """Leasing (or probing) another tenant's session via create_session is forbidden."""
    runtime = _create_owned_session("owned")
    response = invoke(
        runtime,
        proxy_event(
            {"op": "create_session", "session_id": "owned"},
            caller_arn=TENANT_B_ARN,
        ),
    )
    assert response_status(response) == 403


def test_cross_tenant_create_session_with_input_is_denied() -> None:
    """create_session with an input still enforces the session owner tenant."""
    runtime = _create_owned_session("owned-2")
    response = invoke(
        runtime,
        proxy_event(
            {
                "op": "create_session",
                "session_id": "owned-2",
                "input": user_input("intruder message"),
            },
            caller_arn=TENANT_B_ARN,
        ),
    )
    assert response_status(response) == 403


def test_fork_into_existing_session_is_a_conflict() -> None:
    """Forking onto an existing target maps to 409 and leaves the target intact."""
    runtime = _create_owned_session("fork-source")
    invoke(
        runtime,
        proxy_event(
            {
                "op": "create_session",
                "session_id": "fork-target",
                "input": user_input("target message"),
            },
            caller_arn=TENANT_A_ARN,
        ),
    )
    before = runtime.journal.read("fork-target").tail_offset
    response = invoke(
        runtime,
        proxy_event(
            {
                "op": "fork",
                "source_session_id": "fork-source",
                "at_offset": 1,
                "new_session_id": "fork-target",
            },
            caller_arn=TENANT_A_ARN,
        ),
    )
    assert response_status(response) == 409
    assert runtime.journal.read("fork-target").tail_offset == before
