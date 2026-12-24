"""At-least-once redelivery of a user message: resume a crashed run, never re-park."""

from datetime import UTC, datetime
from typing import override

import pytest

from iris.adapters.memory import InMemoryJournal, MockModelClient, chat_response, execute_call
from iris.core.protocols import LeaseToken, ModelResult
from iris.core.types import (
    AppendResult,
    ApprovalDecision,
    ChatRequest,
    ClientStreamEvent,
    JournalRecord,
    ResumeDelay,
    ToolParked,
    TurnDone,
    TurnDoneRecord,
    TurnParked,
    TurnPaused,
    UserMessage,
)
from tests.support import DEFAULT_PRINCIPAL, SimulatedCrashError, make_harness

MESSAGE = UserMessage(principal=DEFAULT_PRINCIPAL, text="go", message_id="m1")


class DyingModel(MockModelClient):
    """Model client whose first call kills the worker."""

    died = False

    @override
    def complete(self, request: ChatRequest) -> ModelResult:
        if not self.died:
            self.died = True
            raise SimulatedCrashError
        return super().complete(request)


class DyingJournal(InMemoryJournal):
    """Journal whose first turn.done append kills the worker."""

    died = False

    @override
    def append(
        self,
        session_id: str,
        expected_offset: int,
        lease_token: LeaseToken,
        idempotency_key: str,
        records: list[JournalRecord],
        stream_events: list[ClientStreamEvent] | None = None,
    ) -> AppendResult:
        if not self.died and any(isinstance(record, TurnDoneRecord) for record in records):
            self.died = True
            raise SimulatedCrashError
        return super().append(
            session_id, expected_offset, lease_token, idempotency_key, records, stream_events
        )


def test_redelivery_resumes_a_run_that_died_before_the_model_answered() -> None:
    harness = make_harness(model=DyingModel([chat_response(content="done")]))
    with pytest.raises(SimulatedCrashError):
        harness.drive("s1", MESSAGE)
    assert isinstance(harness.drive("s1", MESSAGE), TurnDone)
    assert harness.record_types("s1").count("user.message") == 1


def test_redelivery_closes_an_answered_run_without_another_model_call() -> None:
    harness = make_harness(
        [chat_response(content="done")],
        journal=DyingJournal(clock=lambda: datetime(2026, 12, 23, tzinfo=UTC)),
    )
    with pytest.raises(SimulatedCrashError):
        harness.drive("s1", MESSAGE)
    assert isinstance(harness.drive("s1", MESSAGE), TurnDone)
    types = harness.record_types("s1")
    assert types.count("llm.request") == 1
    assert types.count("turn.done") == 1


def test_step_with_an_undecided_park_is_rearmed_not_parked_again() -> None:
    harness = make_harness(
        [
            chat_response(tool_calls=[execute_call("c1", 'tools.call {"name": "danger"}')]),
            chat_response(content="done"),
        ]
    )
    harness.add_tool("danger", lambda _args, _ctx: {}, approval="required")
    first = harness.drive("s1", MESSAGE)
    assert isinstance(first, TurnParked)
    # Displace the approval fence by hand so the parked step is executed again.
    now = harness.clock.now()
    token = harness.journal.acquire_lease("s1", 60.0, now)
    tail = harness.journal.read("s1").tail_offset
    paused = TurnPaused(wake_id="w-x", run_id=harness.records("s1")[-1].run_id)
    harness.journal.append("s1", tail, token, "displace", [paused])
    harness.journal.release_lease("s1", token)
    again = harness.drive("s1", ResumeDelay(wake_id="w-x"))
    assert isinstance(again, TurnParked)
    assert again.call_id == first.call_id
    assert len(harness.records_of("s1", ToolParked)) == 1
    approve = ApprovalDecision(
        call_id=first.call_id or "", approved=True, approver=DEFAULT_PRINCIPAL
    )
    assert isinstance(harness.drive("s1", approve), TurnDone)
    assert harness.call_counts == {"danger": 1}
