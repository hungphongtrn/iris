"""Deadline pauses: resume by redelivery or continuation, bounded by a no-progress cap."""

from datetime import timedelta
from typing import override

import pytest

from iris.adapters.memory import MockModelClient, chat_response, execute_call
from iris.adapters.memory.model import Step
from iris.core.loop import TokenThresholdPolicy
from iris.core.protocols import ModelResult
from iris.core.types import (
    ApprovalDecision,
    ChatMessage,
    ChatRequest,
    CompactionRecord,
    ExecBudget,
    ResumeDelay,
    TurnDone,
    TurnFailed,
    TurnParked,
    UserMessage,
    WakeConsumed,
)
from tests.support import DEFAULT_PRINCIPAL, Harness, SimulatedCrashError, make_harness

MESSAGE = UserMessage(principal=DEFAULT_PRINCIPAL, text="go", message_id="m1")
CALL = 'tools.call {"name": "change"}'
WINDOW_S = 10.0
OVERRUN_S = 12.0
"""Past the deadline but inside the lease, which lasts 5 s longer."""


class SlowModel(MockModelClient):
    """Model client whose every call advances the clock past the invocation deadline."""

    harness: Harness | None = None

    @override
    def complete(self, request: ChatRequest) -> ModelResult:
        if self.harness is not None:
            self.harness.advance(OVERRUN_S)
        return super().complete(request)


class Summarizer:
    def summarize(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        del messages
        return [ChatMessage(role="assistant", content="(summary)")]


def _slow_harness(steps: list[Step], budget: ExecBudget | None = None) -> Harness:
    model = SlowModel(steps)
    harness = make_harness(model=model, budget=budget)
    model.harness = harness
    harness.add_tool("change", lambda _args, _ctx: {"changed": True})
    return harness


def _fresh_window(harness: Harness) -> None:
    harness.deadline_at = harness.clock.now() + timedelta(seconds=WINDOW_S)


def _expire(harness: Harness) -> None:
    harness.deadline_at = harness.clock.now()


def _paused(harness: Harness, user_input: UserMessage | ResumeDelay) -> TurnParked:
    outcome = harness.drive("s1", user_input)
    assert isinstance(outcome, TurnParked)
    assert outcome.reason == "deadline"
    return outcome


@pytest.mark.parametrize("finisher", ["redelivery", "continuation"])
def test_resume_after_mid_turn_pause_never_redispatches(finisher: str) -> None:
    harness = make_harness(
        [chat_response(tool_calls=[execute_call("c1", CALL)]), chat_response(content="done")]
    )
    harness.add_tool("change", lambda _args, _ctx: harness.advance(OVERRUN_S))
    _fresh_window(harness)
    parked = _paused(harness, MESSAGE)
    assert harness.call_counts == {"change": 1}
    _fresh_window(harness)
    wake = ResumeDelay(wake_id=parked.wake_id)
    first, second = (MESSAGE, wake) if finisher == "redelivery" else (wake, MESSAGE)
    assert isinstance(harness.drive("s1", first), TurnDone)
    late = harness.drive("s1", second)
    assert late.type == "noop"
    assert late.reason == ("stale_wake" if finisher == "redelivery" else "duplicate_message")
    assert harness.call_counts == {"change": 1}
    consumed = harness.records_of("s1", WakeConsumed)
    assert [(r.wake_id, r.reason) for r in consumed] == [(parked.wake_id, "deadline")]


def test_redelivery_resumes_a_pause_that_followed_an_approval() -> None:
    harness = make_harness(
        [chat_response(tool_calls=[execute_call("c1", CALL)]), chat_response(content="done")]
    )
    harness.add_tool("change", lambda _args, _ctx: {}, approval="required")
    first = harness.drive("s1", MESSAGE)
    assert isinstance(first, TurnParked)
    _expire(harness)
    approve = ApprovalDecision(
        call_id=first.call_id or "", approved=True, approver=DEFAULT_PRINCIPAL
    )
    paused = harness.drive("s1", approve)
    assert isinstance(paused, TurnParked)
    assert paused.reason == "deadline"
    assert harness.drive("s1", approve).type == "noop"
    harness.deadline_at = None
    assert isinstance(harness.drive("s1", MESSAGE), TurnDone)
    assert harness.call_counts == {"change": 1}


def test_an_older_message_id_does_not_resume_a_later_paused_run() -> None:
    harness = make_harness([chat_response(content="done")])
    assert isinstance(harness.drive("s1", MESSAGE), TurnDone)
    _expire(harness)
    _paused(harness, UserMessage(principal=DEFAULT_PRINCIPAL, text="next", message_id="m2"))
    harness.deadline_at = None
    assert harness.drive("s1", MESSAGE).type == "noop"


@pytest.mark.parametrize("cap", [0, 2, 8])
def test_pauses_without_progress_are_capped(cap: int) -> None:
    harness = make_harness([], budget=ExecBudget(max_deadline_continuations=cap))
    _expire(harness)
    outcome = harness.drive("s1", MESSAGE)
    pauses = 0
    while isinstance(outcome, TurnParked):
        pauses += 1
        assert pauses <= cap
        outcome = harness.drive("s1", ResumeDelay(wake_id=outcome.wake_id))
    assert pauses == cap
    assert isinstance(outcome, TurnFailed)
    assert outcome.code == "deadline_continuations_exceeded"
    assert harness.stream_types("s1")[-1] == "turn.failed"


def test_progress_resets_the_pause_count() -> None:
    harness = _slow_harness(
        [chat_response(tool_calls=[execute_call(f"c{i}", CALL)]) for i in range(4)]
        + [chat_response(content="done")],
        ExecBudget(max_deadline_continuations=1),
    )
    _fresh_window(harness)
    outcome = harness.drive("s1", MESSAGE)
    pauses = 0
    while isinstance(outcome, TurnParked):
        pauses += 1
        _fresh_window(harness)
        outcome = harness.drive("s1", ResumeDelay(wake_id=outcome.wake_id))
    assert isinstance(outcome, TurnDone)
    assert pauses > 1
    assert harness.call_counts == {"change": 4}


def test_pause_count_survives_compaction() -> None:
    harness = make_harness(budget=ExecBudget(max_deadline_continuations=1))
    _expire(harness)
    _paused(harness, MESSAGE)

    class Dying(MockModelClient):
        @override
        def complete(self, request: ChatRequest) -> ModelResult:
            raise SimulatedCrashError

    harness.model = Dying([])
    harness.compaction_policy = TokenThresholdPolicy(threshold=1)
    harness.summarizer = Summarizer()
    harness.deadline_at = None
    with pytest.raises(SimulatedCrashError):
        harness.drive("s1", MESSAGE)
    counters = harness.records_of("s1", CompactionRecord)[-1].run_counters
    assert counters is not None
    assert counters.deadline_pauses == 1
    _expire(harness)
    outcome = harness.drive("s1", MESSAGE)
    assert isinstance(outcome, TurnFailed)
    assert outcome.code == "deadline_continuations_exceeded"


def test_redelivery_resumes_a_pause_whose_user_message_was_compacted_away() -> None:
    harness = make_harness(
        [chat_response(tool_calls=[execute_call("c1", CALL)]), chat_response(content="done")]
    )
    harness.add_tool("change", lambda _args, _ctx: harness.advance(OVERRUN_S))
    harness.compaction_policy = TokenThresholdPolicy(threshold=1)
    harness.summarizer = Summarizer()
    _fresh_window(harness)
    _paused(harness, MESSAGE)
    harness.deadline_at = None
    assert isinstance(harness.drive("s1", MESSAGE), TurnDone)
    assert harness.call_counts == {"change": 1}
    assert len(harness.records_of("s1", WakeConsumed)) == 1
