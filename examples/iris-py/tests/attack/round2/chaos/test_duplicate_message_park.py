"""R2-CHAOS-01: a redelivered user message abandons an approval park.

Found by the chaos soak (duplicate at-least-once deliveries racing an approval
park). SPEC 2.3 makes message_id a dedupe key for at-least-once delivery, so a
redelivery must be a NoOp (or keep the same park). Instead the run is resumed as
if it were a mid-pass retry and the execute pass re-parks the same step with a
NEW call_id, leaving the original tool.parked call with no approval.decided and
no approval.superseded. The client sees two approval requests for one step and
the first one can never be resolved.
"""

from __future__ import annotations

from iris.adapters.memory import chat_response, execute_call
from iris.core.types import ToolParked, UserMessage
from tests.support import DEFAULT_PRINCIPAL, make_harness


def _code(name: str) -> str:
    """Build a FakeSandbox DSL line calling one tool."""
    return f'tools.call {{"name": "{name}", "args": {{}}}}'


def test_duplicate_user_message_does_not_abandon_approval_park() -> None:
    """At-least-once redelivery must not create a second park for one step."""
    harness = make_harness(
        [
            chat_response(tool_calls=[execute_call("c1", _code("danger"))]),
            chat_response(content="done"),
            chat_response(content="done"),
        ]
    )
    harness.add_tool(
        "danger",
        lambda args, _ctx: {"changed": args},
        replay="unsafe",
        approval="required",
        required_scope="sap:approve",
    )
    message = UserMessage(principal=DEFAULT_PRINCIPAL, text="go", message_id="m1")
    first = harness.drive("s1", message)
    assert first.type == "turn.parked"
    harness.drive("s1", message)
    parks = harness.records_of("s1", ToolParked)
    assert len(parks) == 1
