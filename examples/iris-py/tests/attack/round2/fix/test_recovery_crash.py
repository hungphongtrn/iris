"""R2-FIX: the approval-crash recovery path can itself crash mid-dispatch.

R1-RACE-06's fix dispatches an already-decided parked call directly through the
bridge when a decision/wake is redelivered. That dispatch journals step.started
and then runs the tool. If the worker dies between those two, the redelivery is a
NoOp (step.started exists), so the run stays open forever and the interrupted
unsafe step is never turned into step.unconfirmed (SPEC 5.2 "executes exactly
once; the run is then closed", 5.5 "step.started only + unsafe -> step.unconfirmed,
never re-dispatch").
"""

from __future__ import annotations

import pytest

from iris.adapters.memory import chat_response, execute_call
from iris.core.types import (
    ApprovalDecision,
    StepUnconfirmed,
    ToolParked,
    TurnDoneRecord,
    UserMessage,
)
from tests.support import DEFAULT_PRINCIPAL, Harness, SimulatedCrashError, crash_once, make_harness


def _user(text: str = "go") -> UserMessage:
    """A plain user message."""
    return UserMessage(principal=DEFAULT_PRINCIPAL, text=text)


def test_crash_after_recovered_step_started_is_resolved_on_redelivery() -> None:
    """Redelivery after a mid-dispatch crash must fail closed, not silently NoOp."""
    harness: Harness = make_harness(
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
    parked: ToolParked = harness.records_of("s1", ToolParked)[0]
    decision = ApprovalDecision(
        call_id=parked.call_id,
        approved=True,
        approver=DEFAULT_PRINCIPAL,
    )
    with pytest.raises(SimulatedCrashError):
        harness.drive("s1", decision, crash_hook=crash_once("after_step.started"))
    outcome = harness.drive("s1", decision)
    assert harness.records_of("s1", StepUnconfirmed) != []
    assert harness.records_of("s1", TurnDoneRecord) != []
    assert outcome.type in {"turn.done", "turn.failed"}
