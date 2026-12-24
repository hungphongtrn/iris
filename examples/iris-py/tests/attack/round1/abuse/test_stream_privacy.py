"""Client stream privacy regression: tool results and Principal never leak.

SPEC 5.12: private journal content (raw wire, sandbox blobs, step results,
Principal) never appears in stream events. Only the approval request is allowed
to carry tool args.
"""

from iris.adapters.memory.model import chat_response, execute_call
from iris.core.types import UserMessage
from tests.support import DEFAULT_PRINCIPAL, Harness, make_harness

TOOL_RESULT_TEXT = "TOP-SECRET-TOOL-RESULT"


def test_tool_result_and_principal_are_not_streamed() -> None:
    """A tool result and the caller identity stay in the journal, not the client stream."""
    harness: Harness = make_harness(
        [
            chat_response(tool_calls=[execute_call("c1", 'tools.call {"name": "vault.read"}')]),
            chat_response("done"),
        ]
    )
    harness.add_tool("vault.read", lambda _args, _ctx: TOOL_RESULT_TEXT, replay="safe")
    harness.drive("s", UserMessage(principal=DEFAULT_PRINCIPAL, text="go"))
    blob = "".join(event.model_dump_json() for event in harness.stream("s"))
    assert TOOL_RESULT_TEXT not in blob
    assert DEFAULT_PRINCIPAL.tenant_id not in blob
    assert DEFAULT_PRINCIPAL.actor_id not in blob
