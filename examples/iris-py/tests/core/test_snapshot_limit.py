"""The snapshot cap is checked before anything else about an approval park (SPEC §5.7)."""

from contextlib import AbstractContextManager, nullcontext
from typing import Any, override

from iris.adapters.memory import FakeSandbox, chat_response, execute_call
from iris.core.protocols import HostBridge
from iris.core.types import (
    Parked,
    PendingHostCall,
    SandboxContext,
    SandboxResult,
    TurnFailed,
    UserMessage,
)
from tests.support import DEFAULT_PRINCIPAL, make_harness


class _ParksUnknownTool(FakeSandbox):
    """Parks a call of a tool the registry does not have, with a snapshot."""

    @override
    def open(self, context: SandboxContext) -> AbstractContextManager[Any]:
        return nullcontext(self)

    def execute(
        self, code: str, bridge: HostBridge, state_blob: bytes | None = None
    ) -> SandboxResult:
        del code, bridge, state_blob
        pending = PendingHostCall(
            fn="tools.call", args={"name": "gone", "args": {}}, step_key="run-1.t0.c0"
        )
        return Parked(pending_call=pending, state_blob=b"too big")


def test_an_oversized_snapshot_fails_the_run_before_the_tool_is_looked_up() -> None:
    harness = make_harness(
        [chat_response(tool_calls=[execute_call("c1", "x")])], sandbox=_ParksUnknownTool()
    )
    harness.max_snapshot_bytes = 1

    outcome = harness.drive("s1", UserMessage(principal=DEFAULT_PRINCIPAL, text="go"))

    assert isinstance(outcome, TurnFailed)
    assert outcome.code == "snapshot_too_large"
