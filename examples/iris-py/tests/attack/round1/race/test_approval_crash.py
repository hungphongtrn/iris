"""R1-RACE: a crash after approval.decided loses the approved action.

The decision is committed (clearing the approval park), then the worker dies
before the execute pass dispatches. Redelivering the same ApprovalDecision or the
approval wake is a NoOp because the park is already cleared, so the run stays open
forever and the approved tool never runs (SPEC 5.2 "resume the parked run's
execute pass", 5.7 wake fencing, 5.11 durability).
"""

from contextlib import AbstractContextManager
from types import TracebackType
from typing import override

import pytest

from iris.adapters.memory import chat_response, execute_call
from iris.core.protocols import HostBridge, Sandbox, SandboxSession
from iris.core.types import (
    ApprovalDecision,
    ResumeDelay,
    SandboxContext,
    SandboxResult,
    ToolParked,
    TurnDoneRecord,
    UserMessage,
)
from tests.support import DEFAULT_PRINCIPAL, Harness, make_harness


class _CrashingSession:
    """Sandbox session that dies as soon as the resumed pass tries to execute."""

    def execute(
        self, code: str, bridge: HostBridge, state_blob: bytes | None = None
    ) -> SandboxResult:
        del code, bridge, state_blob
        msg = "worker killed while resuming the approved pass"
        raise RuntimeError(msg)

    def close(self) -> None:
        pass


class _CrashingCM(AbstractContextManager[SandboxSession]):
    @override
    def __enter__(self) -> SandboxSession:
        return _CrashingSession()

    @override
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None


class CrashingSandbox(Sandbox):
    """Delegating sandbox whose execute() always crashes."""

    supports_snapshot = False

    @override
    def open(self, context: SandboxContext) -> AbstractContextManager[SandboxSession]:
        del context
        return _CrashingCM()


def _user(text: str = "go") -> UserMessage:
    return UserMessage(principal=DEFAULT_PRINCIPAL, text=text)


def _parked(harness: Harness) -> ToolParked:
    return harness.records_of("s1", ToolParked)[0]


def test_crash_after_approval_decision_is_recoverable() -> None:
    harness = make_harness(
        [
            chat_response(
                tool_calls=[execute_call("c1", 'tools.call {"name": "pay", "args": {"n": 1}}')]
            ),
            chat_response(content="done"),
        ]
    )
    harness.add_tool(
        "pay",
        lambda args, _ctx: {"paid": args},
        approval="required",
        replay="unsafe",
    )
    harness.drive("s1", _user())
    parked = _parked(harness)
    healthy = harness.sandbox
    harness.sandbox = CrashingSandbox()
    decision = ApprovalDecision(call_id=parked.call_id, approved=True, approver=DEFAULT_PRINCIPAL)
    with pytest.raises(RuntimeError):
        harness.drive("s1", decision)
    harness.sandbox = healthy
    # At-least-once redelivery of the decision, then of the approval wake.
    harness.drive("s1", decision)
    harness.drive("s1", ResumeDelay(wake_id=parked.wake_id))
    assert harness.call_counts.get("pay", 0) == 1
    assert harness.records_of("s1", TurnDoneRecord) != []
