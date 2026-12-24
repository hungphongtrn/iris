"""Parking, approval, delay, wake fencing, crash replay and lease tests."""

from typing import Literal

import pytest

from iris.adapters.memory import FakeSandbox, chat_response, execute_call
from iris.core.projection import reconstruct_request_messages
from iris.core.types import (
    ApprovalDecided,
    ApprovalDecision,
    Cancel,
    ExecBudget,
    ExecuteResultRecord,
    InputRejected,
    LlmRequest,
    NoOp,
    Pending,
    Principal,
    ResumeDelay,
    SessionBusy,
    StepCompleted,
    StepStarted,
    StepUnconfirmed,
    ToolParked,
    TurnDone,
    TurnParked,
    TurnParkedRecord,
    UserMessage,
)
from tests.support import (
    DEFAULT_PRINCIPAL,
    Harness,
    SimulatedCrashError,
    crash_once,
    make_harness,
    snapshot_sandbox,
)


def user(text: str = "go", message_id: str | None = None) -> UserMessage:
    """A user message from the default principal."""
    return UserMessage(principal=DEFAULT_PRINCIPAL, text=text, message_id=message_id)


def call_code(name: str, args: str = "{}") -> str:
    """Build the DSL line for a tools.call."""
    return f'tools.call {{"name": "{name}", "args": {args}}}'


APPROVE = ApprovalDecision(
    call_id="call-1",
    approved=True,
    approver=DEFAULT_PRINCIPAL,
    reason="looks good",
)


def _approval_harness(*, sandbox: FakeSandbox | None = None) -> Harness:
    harness = make_harness(
        [
            chat_response(tool_calls=[execute_call("c1", call_code("danger"))]),
            chat_response(content="done"),
        ],
        sandbox=sandbox,
    )
    harness.add_tool(
        "danger",
        lambda args, _ctx: {"changed": args},
        replay="unsafe",
        approval="required",
        required_scope="sap:approve",
        verify_with="status",
        reconcile_note="check status",
    )
    return harness


def _park(harness: Harness) -> TurnParked:
    outcome = harness.drive("s1", user())
    assert isinstance(outcome, TurnParked)
    assert outcome.reason == "approval"
    return outcome


def _decision(
    call_id: str | None, *, approved: bool = True, scopes: list[str] | None = None
) -> ApprovalDecision:
    assert call_id is not None
    return ApprovalDecision(
        call_id=call_id,
        approved=approved,
        approver=Principal(
            tenant_id="tenant-1",
            actor_id="a",
            scopes=scopes if scopes is not None else ["sap:approve"],
        ),
    )


def test_approval_park_persists_snapshot_and_stream() -> None:
    harness = _approval_harness(sandbox=snapshot_sandbox())
    parked = _park(harness)
    record = harness.records_of("s1", ToolParked)[0]
    assert record.call_id == parked.call_id
    assert record.state_blob != ""
    assert record.required_scope == "sap:approve"
    assert harness.stream_types("s1") == [
        "turn.started",
        "tool.parked",
        "approval.requested",
        "turn.parked",
    ]


def test_approval_approved_resumes_without_second_approval() -> None:
    harness = _approval_harness()
    parked = _park(harness)
    outcome = harness.drive("s1", _decision(parked.call_id))
    assert isinstance(outcome, TurnDone)
    assert harness.call_counts == {"danger": 1}
    types = harness.record_types("s1")
    assert types.index("approval.decided") < types.index("step.started")
    assert harness.records_of("s1", ExecuteResultRecord)[0].status == "ok"


def test_approval_approved_on_snapshot_resume() -> None:
    harness = _approval_harness(sandbox=snapshot_sandbox())
    parked = _park(harness)
    outcome = harness.drive("s1", _decision(parked.call_id))
    assert isinstance(outcome, TurnDone)
    assert harness.call_counts == {"danger": 1}


def test_approval_rejected_returns_rejection_without_dispatch() -> None:
    harness = _approval_harness()
    parked = _park(harness)
    outcome = harness.drive("s1", _decision(parked.call_id, approved=False))
    assert isinstance(outcome, TurnDone)
    assert harness.call_counts == {}
    result = harness.records_of("s1", ExecuteResultRecord)[0]
    assert '"rejected"' in result.content


def test_approval_expired_on_decision() -> None:
    harness = _approval_harness()
    parked = _park(harness)
    harness.advance(7200)
    outcome = harness.drive("s1", _decision(parked.call_id))
    assert isinstance(outcome, TurnDone)
    assert harness.call_counts == {}
    decided = harness.records_of("s1", ApprovalDecided)[0]
    assert decided.decision == "rejected"
    assert decided.reason == "expired"
    assert decided.approver is None


def test_approval_expired_on_wake() -> None:
    harness = _approval_harness()
    parked = _park(harness)
    harness.advance(7200)
    outcome = harness.drive("s1", ResumeDelay(wake_id=parked.wake_id))
    assert isinstance(outcome, TurnDone)
    assert harness.records_of("s1", ApprovalDecided)[0].reason == "expired"


def test_approval_wake_before_expiry_returns_same_park() -> None:
    harness = _approval_harness()
    parked = _park(harness)
    before = len(harness.records("s1"))
    outcome = harness.drive("s1", ResumeDelay(wake_id=parked.wake_id))
    assert isinstance(outcome, TurnParked)
    assert outcome.wake_id == parked.wake_id
    assert len(harness.records("s1")) == before


def test_approval_superseded_by_user_message() -> None:
    harness = _approval_harness()
    _park(harness)
    outcome = harness.drive("s1", user("different request"))
    assert isinstance(outcome, TurnDone)
    types = harness.record_types("s1")
    first_user = types.index("user.message")
    assert types.index("approval.superseded") < types.index("user.message", first_user + 1)
    last_request = harness.records_of("s1", LlmRequest)[-1]
    messages = reconstruct_request_messages(
        harness.records("s1"), last_request, system_prompt=harness.system_prompt
    )
    tool_messages = [m for m in messages if m.role == "tool"]
    assert tool_messages[-1].content == '{"completed_calls":[],"status":"superseded"}'


def test_approval_scope_check_rejects_unauthorized_approver() -> None:
    harness = _approval_harness()
    parked = _park(harness)
    outcome = harness.drive("s1", _decision(parked.call_id, scopes=[]))
    assert isinstance(outcome, InputRejected)
    assert outcome.code == "forbidden"
    assert harness.records_of("s1", ApprovalDecided) == []
    # the park is still active and a properly scoped approver can decide it
    outcome2 = harness.drive("s1", _decision(parked.call_id))
    assert isinstance(outcome2, TurnDone)


def test_stale_approval_is_noop() -> None:
    harness = make_harness()
    outcome = harness.drive("s1", _decision("nope"))
    assert isinstance(outcome, NoOp)
    assert outcome.reason == "unknown_session"


def test_stale_wake_after_done_is_noop() -> None:
    harness = make_harness([chat_response(content="done")])
    harness.drive("s1", user())
    outcome = harness.drive("s1", ResumeDelay(wake_id="wake-stale"))
    assert isinstance(outcome, NoOp)
    assert outcome.reason == "stale_wake"


def _delay_harness(wake_at: str) -> Harness:
    state = {"calls": 0}

    def slow(_args: dict[str, object], _ctx: object) -> object:
        state["calls"] += 1
        if state["calls"] == 1:
            return Pending(wake_at=wake_at, note="waiting")
        return {"ok": True}

    harness = make_harness(
        [
            chat_response(tool_calls=[execute_call("c1", call_code("slow"))]),
            chat_response(content="done"),
        ]
    )
    harness.add_tool("slow", slow)
    return harness


def test_delay_park_then_resume_retries_tool() -> None:
    harness = _delay_harness("2026-12-23T00:05:00Z")
    parked = harness.drive("s1", user())
    assert isinstance(parked, TurnParked)
    assert parked.reason == "delay"
    assert "step.pending" in harness.record_types("s1")
    harness.advance(300)
    outcome = harness.drive("s1", ResumeDelay(wake_id=parked.wake_id))
    assert isinstance(outcome, TurnDone)
    assert harness.call_counts == {"slow": 2}
    started = harness.records_of("s1", StepStarted)
    assert [r.attempt for r in started] == [1, 2]
    assert harness.records_of("s1", TurnParkedRecord)[0].reason == "delay"


def test_early_wake_repark_without_appending() -> None:
    harness = _delay_harness("2026-12-23T01:00:00Z")
    parked = harness.drive("s1", user())
    assert isinstance(parked, TurnParked)
    before = len(harness.records("s1"))
    outcome = harness.drive("s1", ResumeDelay(wake_id=parked.wake_id))
    assert isinstance(outcome, TurnParked)
    assert outcome.wake_id == parked.wake_id
    assert outcome.wake_at == parked.wake_at
    assert len(harness.records("s1")) == before


def test_user_message_while_delay_retires_wake() -> None:
    harness = _delay_harness("2026-12-23T00:05:00Z")
    parked = harness.drive("s1", user())
    assert isinstance(parked, TurnParked)
    outcome = harness.drive("s1", user("new plan"))
    assert isinstance(outcome, TurnDone)
    assert "wake.consumed" in harness.record_types("s1")
    stale = harness.drive("s1", ResumeDelay(wake_id=parked.wake_id))
    assert isinstance(stale, NoOp)
    assert stale.reason == "stale_wake"


def test_wait_limit_exceeded_when_no_wakeups_allowed() -> None:
    harness = make_harness(
        [
            chat_response(tool_calls=[execute_call("c1", call_code("slow"))]),
            chat_response(content="done"),
        ],
        budget=ExecBudget(max_wakeups=0),
    )
    harness.add_tool("slow", lambda _args, _ctx: Pending(wake_at="2026-12-23T00:05:00Z"))
    outcome = harness.drive("s1", user())
    assert isinstance(outcome, TurnDone)
    completed = harness.records_of("s1", StepCompleted)[0]
    assert completed.result["status"] == "wait_limit_exceeded"
    assert harness.records_of("s1", TurnParkedRecord) == []


def test_session_busy_when_lease_held() -> None:
    harness = make_harness()
    harness.journal.acquire_lease("s1", 60, harness.clock.now())
    outcome = harness.drive("s1", user())
    assert isinstance(outcome, SessionBusy)
    assert outcome.reason == "lease_held"


def _crash_harness(replay: Literal["safe", "unsafe"]) -> Harness:
    harness = make_harness(
        [
            chat_response(tool_calls=[execute_call("c1", call_code("side"))]),
            chat_response(content="done"),
        ]
    )
    harness.add_tool("side", lambda _args, _ctx: {"done": True}, replay=replay)
    return harness


def test_crash_after_step_started_safe_reexecutes() -> None:
    harness = _crash_harness("safe")
    with pytest.raises(SimulatedCrashError):
        harness.drive("s1", user(message_id="m1"), crash_hook=crash_once("after_step.started"))
    assert harness.call_counts == {}
    assert harness.record_types("s1").count("step.started") == 1
    outcome = harness.drive("s1", user(message_id="m1"))
    assert isinstance(outcome, TurnDone)
    assert harness.call_counts == {"side": 1}
    started = harness.records_of("s1", StepStarted)
    assert [r.attempt for r in started] == [1, 2]
    assert len(harness.records_of("s1", StepCompleted)) == 1


def test_crash_after_step_started_unsafe_becomes_unconfirmed() -> None:
    harness = _crash_harness("unsafe")
    with pytest.raises(SimulatedCrashError):
        harness.drive("s1", user(message_id="m1"), crash_hook=crash_once("after_step.started"))
    outcome = harness.drive("s1", user(message_id="m1"))
    assert isinstance(outcome, TurnDone)
    assert harness.call_counts == {}
    unconfirmed = harness.records_of("s1", StepUnconfirmed)
    assert len(unconfirmed) == 1
    assert unconfirmed[0].unconfirmed.correlation_id == "run-1.t0.c0"
    result = harness.records_of("s1", ExecuteResultRecord)[0]
    assert result.status == "unconfirmed"


def test_crash_before_step_completed_unsafe_is_unconfirmed_without_redispatch() -> None:
    harness = _crash_harness("unsafe")
    with pytest.raises(SimulatedCrashError):
        harness.drive("s1", user(message_id="m1"), crash_hook=crash_once("before_step.completed"))
    assert harness.call_counts == {"side": 1}
    outcome = harness.drive("s1", user(message_id="m1"))
    assert isinstance(outcome, TurnDone)
    assert harness.call_counts == {"side": 1}


def test_crash_before_step_completed_safe_reexecutes() -> None:
    harness = _crash_harness("safe")
    with pytest.raises(SimulatedCrashError):
        harness.drive("s1", user(message_id="m1"), crash_hook=crash_once("before_step.completed"))
    outcome = harness.drive("s1", user(message_id="m1"))
    assert isinstance(outcome, TurnDone)
    assert harness.call_counts == {"side": 2}


def test_multiple_execute_calls_in_one_assistant_message_share_step_counter() -> None:
    harness = make_harness(
        [
            chat_response(
                tool_calls=[
                    execute_call("c1", call_code("echo", '{"i": 1}')),
                    execute_call("c2", call_code("echo", '{"i": 2}')),
                ]
            ),
            chat_response(content="done"),
        ]
    )
    harness.add_tool("echo", lambda args, _ctx: args, replay="safe")
    outcome = harness.drive("s1", user())
    assert isinstance(outcome, TurnDone)
    keys = [r.step_key for r in harness.records_of("s1", StepStarted)]
    assert keys == ["run-1.t0.c0", "run-1.t0.c1"]
    assert harness.call_counts == {"echo": 2}


def test_cancel_while_parked_supersedes_and_finishes() -> None:
    harness = _approval_harness()
    _park(harness)
    outcome = harness.drive("s1", Cancel(principal=DEFAULT_PRINCIPAL, reason="stop"))
    assert isinstance(outcome, TurnDone)
    assert outcome.stop_reason == "cancelled"
    types = harness.record_types("s1")
    assert types[-4:] == ["cancel.requested", "approval.superseded", "execute.result", "turn.done"]
    assert harness.stream_types("s1")[-1] == "turn.done"


def test_cancel_idle_is_noop() -> None:
    harness = make_harness()
    harness.drive("s1", user())
    # empty session with cancel is unknown_session; after a done turn it is idle
    outcome = harness.drive("s1", Cancel())
    assert isinstance(outcome, NoOp)
    assert outcome.reason == "idle"
