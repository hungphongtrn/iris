"""R3-chaos3: deterministic repros for liveness and recovery defects (memory adapters)."""

from __future__ import annotations

import base64
from datetime import timedelta
from typing import TYPE_CHECKING, Any, override

import pytest

from iris.adapters.memory import InMemoryJournal, SnapshotFakeSandbox, chat_response, execute_call
from iris.adapters.memory.sandbox import FakeSandboxSession
from iris.core.loop import TokenThresholdPolicy
from iris.core.types import (
    ApprovalDecided,
    ApprovalDecision,
    Cancel,
    ChatMessage,
    CompactionRecord,
    ExecBudget,
    Pending,
    ResumeDelay,
    SessionCreated,
    StepPending,
    StepStarted,
    StepUnconfirmed,
    ToolParked,
    TurnParked,
    TurnParkedRecord,
    UserMessage,
    UserMessageRecord,
)
from tests.support import (
    DEFAULT_PRINCIPAL,
    Harness,
    SimulatedCrashError,
    crash_once,
    make_harness,
)

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    from iris.core.protocols import HostBridge, Sandbox
    from iris.core.types import (
        AppendResult,
        ClientStreamEvent,
        JournalRecord,
        SandboxContext,
        SandboxResult,
    )


class CrashAfterCommitJournal(InMemoryJournal):
    """Dies once, right after committing an append that holds the armed record type."""

    crash_on: type | None = None

    @override
    def append(
        self,
        session_id: str,
        expected_offset: int,
        lease_token: Any,
        idempotency_key: str,
        records: list[JournalRecord],
        stream_events: list[ClientStreamEvent] | None = None,
    ) -> AppendResult:
        result = super().append(
            session_id, expected_offset, lease_token, idempotency_key, records, stream_events
        )
        armed = self.crash_on
        if armed is not None and any(isinstance(record, armed) for record in records):
            self.crash_on = None
            raise SimulatedCrashError
        return result


def _harness(
    *calls: str, sandbox: Sandbox | None = None, budget: ExecBudget | None = None
) -> tuple[Harness, CrashAfterCommitJournal]:
    code = "\n".join(f'tools.call {{"name": "{name}", "args": {{}}}}' for name in calls)
    harness = make_harness(
        [chat_response(tool_calls=[execute_call("c1", code)]), chat_response(content="ok")],
        sandbox=sandbox,
        budget=budget,
    )
    journal = CrashAfterCommitJournal(clock=harness.clock.now)
    harness.journal = journal
    return harness, journal


def _message() -> UserMessage:
    return UserMessage(principal=DEFAULT_PRINCIPAL, text="go", message_id="m1")


def test_deadline_wake_does_not_fire_a_pending_step() -> None:
    harness, journal = _harness("later")
    harness.add_tool("later", lambda _a, _c: Pending(wake_at="2026-12-23T01:00:00Z"))
    journal.crash_on = StepPending
    with pytest.raises(SimulatedCrashError):
        harness.drive("s", _message())
    harness.deadline_at = harness.clock.now()
    paused = harness.drive("s", _message())
    assert isinstance(paused, TurnParked)
    assert paused.reason == "deadline"
    harness.deadline_at = None
    harness.advance(5)

    outcome = harness.drive("s", ResumeDelay(wake_id=paused.wake_id))

    assert harness.call_counts["later"] == 1
    assert isinstance(outcome, TurnParked)
    assert outcome.reason == "delay"


def test_rejected_decision_recovery_settles_the_interrupted_step() -> None:
    harness, _ = _harness("gated", "pay")
    harness.add_tool("gated", lambda _a, _c: 1, approval="required")
    harness.add_tool("pay", lambda _a, _c: 1, replay="unsafe")
    parked = harness.drive("s", _message())
    assert isinstance(parked, TurnParked)
    decision = ApprovalDecision(
        call_id=parked.call_id or "", approved=False, approver=DEFAULT_PRINCIPAL
    )
    with pytest.raises(SimulatedCrashError):
        harness.drive("s", decision, crash_hook=crash_once("before_step.completed"))

    harness.drive("s", decision)

    assert harness.records_of("s", StepStarted)
    assert harness.records_of("s", StepUnconfirmed)


class _BlobSpySandbox(SnapshotFakeSandbox):
    """Snapshot sandbox that remembers the state_blob of every execute pass."""

    def __init__(self) -> None:
        self.blobs: list[bytes | None] = []

    @override
    def open(self, context: SandboxContext) -> AbstractContextManager[FakeSandboxSession]:
        blobs = self.blobs

        class Session(FakeSandboxSession):
            @override
            def execute(
                self, code: str, bridge: HostBridge, state_blob: bytes | None = None
            ) -> SandboxResult:
                blobs.append(state_blob)
                return super().execute(code, bridge, state_blob)

            def __enter__(self) -> FakeSandboxSession:
                return self

            def __exit__(self, *_exc: object) -> None:
                self.close()

        return Session(context, supports_snapshot=True)


def test_approval_resume_uses_the_parked_snapshot() -> None:
    sandbox = _BlobSpySandbox()
    harness, _ = _harness("gated", sandbox=sandbox)
    harness.add_tool("gated", lambda _a, _c: 1, approval="required")
    parked = harness.drive("s", _message())
    assert isinstance(parked, TurnParked)
    blob = harness.records_of("s", ToolParked)[0].state_blob

    harness.drive(
        "s",
        ApprovalDecision(call_id=parked.call_id or "", approved=True, approver=DEFAULT_PRINCIPAL),
    )

    assert blob
    assert sandbox.blobs[-1] == base64.b64decode(blob)


def test_recovered_call_respects_max_wakeups() -> None:
    harness, journal = _harness("slow", "gated", budget=ExecBudget(max_wakeups=1))
    harness.add_tool(
        "slow",
        lambda _a, _c: (
            1 if harness.call_counts["slow"] > 1 else Pending(wake_at="2026-12-23T00:00:00Z")
        ),
        replay="safe",
    )
    harness.add_tool(
        "gated", lambda _a, _c: Pending(wake_at="2026-12-23T01:00:00Z"), approval="required"
    )
    delayed = harness.drive("s", _message())
    assert isinstance(delayed, TurnParked)
    parked = harness.drive("s", ResumeDelay(wake_id=delayed.wake_id))
    assert isinstance(parked, TurnParked)
    decision = ApprovalDecision(
        call_id=parked.call_id or "", approved=True, approver=DEFAULT_PRINCIPAL
    )
    journal.crash_on = ApprovalDecided
    with pytest.raises(SimulatedCrashError):
        harness.drive("s", decision)

    harness.drive("s", decision)

    delays = [r for r in harness.records_of("s", TurnParkedRecord) if r.reason == "delay"]
    assert len(delays) == 1


def test_retry_dispatch_checks_the_deadline() -> None:
    harness, _ = _harness("flaky")

    def flaky(_args: dict[str, Any], _ctx: object) -> object:
        if harness.call_counts["flaky"] == 1:
            harness.advance(52)
            raise TimeoutError
        return 1

    harness.add_tool("flaky", flaky, replay="safe")
    harness.deadline_at = harness.clock.now() + timedelta(seconds=50)

    harness.drive("s", _message())

    assert harness.call_counts["flaky"] == 1


def test_naive_wake_at_does_not_crash_the_wake() -> None:
    harness, _ = _harness("later")
    harness.add_tool("later", lambda _a, _c: Pending(wake_at="2026-12-23T01:00:00"))
    parked = harness.drive("s", _message())
    assert isinstance(parked, TurnParked)

    outcome = harness.drive("s", ResumeDelay(wake_id=parked.wake_id))

    assert outcome.type in {"turn.parked", "turn.done", "turn.failed", "noop"}


class _Summarizer:
    def summarize(self, _messages: list[ChatMessage]) -> list[ChatMessage]:
        return [ChatMessage(role="system", content="summary")]


def _crashed_right_after_anchor() -> Harness:
    harness, journal = _harness("echo")
    harness.add_tool("echo", lambda _a, _c: 1)
    harness.compaction_policy = TokenThresholdPolicy(threshold=1)
    harness.summarizer = _Summarizer()
    journal.crash_on = CompactionRecord
    with pytest.raises(SimulatedCrashError):
        harness.drive("s", _message())
    assert harness.record_types("s")[-1] == "compaction"
    return harness


def test_redelivery_after_crash_at_anchor_resumes_the_run() -> None:
    harness = _crashed_right_after_anchor()

    outcome = harness.drive("s", _message())

    assert outcome.type == "turn.done"
    assert len(harness.records_of("s", SessionCreated)) == 1
    assert len(harness.records_of("s", UserMessageRecord)) == 1


def test_cancel_after_crash_at_anchor_cancels_the_run() -> None:
    harness = _crashed_right_after_anchor()

    outcome = harness.drive("s", Cancel())

    assert outcome.type == "turn.done"


def test_repeated_wake_after_crash_at_anchor_resumes_the_run() -> None:
    harness, journal = _harness("later")
    harness.add_tool(
        "later",
        lambda _a, _c: (
            1 if harness.call_counts["later"] > 1 else Pending(wake_at="2026-12-23T00:00:00Z")
        ),
        replay="safe",
    )
    harness.compaction_policy = TokenThresholdPolicy(threshold=1)
    harness.summarizer = _Summarizer()
    parked = harness.drive("s", _message())
    assert isinstance(parked, TurnParked)
    wake = ResumeDelay(wake_id=parked.wake_id)
    journal.crash_on = CompactionRecord
    with pytest.raises(SimulatedCrashError):
        harness.drive("s", wake)

    outcome = harness.drive("s", wake)

    assert outcome.type == "turn.done"


def test_redelivered_decision_resumes_after_the_approved_step_completed() -> None:
    harness, _ = _harness("gated", "read")
    harness.add_tool("gated", lambda _a, _c: 1, approval="required")
    harness.add_tool("read", lambda _a, _c: 1, replay="safe")
    parked = harness.drive("s", _message())
    assert isinstance(parked, TurnParked)
    decision = ApprovalDecision(
        call_id=parked.call_id or "", approved=True, approver=DEFAULT_PRINCIPAL
    )
    step = harness.records_of("s", ToolParked)[0].step_key
    second = f"{step.removesuffix('c0')}c1"
    with pytest.raises(SimulatedCrashError):
        harness.drive("s", decision, crash_hook=crash_once("after_step.started", second))

    outcome = harness.drive("s", decision)

    assert outcome.type == "turn.done"
    assert harness.call_counts["gated"] == 1
