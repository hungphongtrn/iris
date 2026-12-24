"""Repeated wakes recover crashed resumes; the anchor keeps the open run's identity."""

from datetime import timedelta
from typing import override

import pytest

from iris.adapters.memory import MockModelClient, chat_response, execute_call
from iris.core.loop import TokenThresholdPolicy
from iris.core.protocols import ModelResult
from iris.core.types import (
    ChatMessage,
    ChatRequest,
    CompactionRecord,
    ResumeDelay,
    StepCompleted,
    TurnDone,
    TurnParked,
    UserMessage,
    WakeConsumed,
)
from tests.support import DEFAULT_PRINCIPAL, Harness, SimulatedCrashError, crash_once, make_harness

CALL = 'tools.call {"name": "change"}'


class Summarizer:
    def summarize(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        del messages
        return [ChatMessage(role="assistant", content="(summary)")]


class Dying(MockModelClient):
    @override
    def complete(self, request: ChatRequest) -> ModelResult:
        raise SimulatedCrashError


def _message(message_id: str | None = None) -> UserMessage:
    return UserMessage(principal=DEFAULT_PRINCIPAL, text="go", message_id=message_id)


def _paused(harness: Harness, user_input: UserMessage) -> str:
    harness.deadline_at = harness.clock.now()
    outcome = harness.drive("s1", user_input)
    assert isinstance(outcome, TurnParked)
    harness.deadline_at = None
    return outcome.wake_id


def _compacting(harness: Harness) -> None:
    harness.compaction_policy = TokenThresholdPolicy(threshold=1)
    harness.summarizer = Summarizer()


def test_repeated_wake_finds_its_pause_behind_a_compaction_anchor() -> None:
    harness = make_harness()
    wake = ResumeDelay(wake_id=_paused(harness, _message()))
    _compacting(harness)
    harness.model = Dying([])
    with pytest.raises(SimulatedCrashError):
        harness.drive("s1", wake)
    harness.model = MockModelClient([chat_response(content="done")])
    assert isinstance(harness.drive("s1", wake), TurnDone)
    assert len(harness.records_of("s1", WakeConsumed)) == 1
    assert harness.drive("s1", wake).type == "noop"


def test_crash_right_after_the_anchor_resumes_by_message_id_without_reusing_turns() -> None:
    harness = make_harness([chat_response(tool_calls=[execute_call("c1", CALL)])])
    harness.add_tool("change", lambda _args, _ctx: {}, replay="safe")
    with pytest.raises(SimulatedCrashError):
        harness.drive("s1", _message("m1"), crash_hook=crash_once("after_step.started"))
    _compacting(harness)
    harness.model = Dying([])
    with pytest.raises(SimulatedCrashError):
        harness.drive("s1", _message("m1"))
    anchor = harness.records_of("s1", CompactionRecord)[-1]
    assert anchor.open_run_message_id == "m1"
    harness.compaction_policy = None
    harness.model = MockModelClient(
        [chat_response(tool_calls=[execute_call("c2", CALL)]), chat_response(content="done")]
    )
    assert isinstance(harness.drive("s1", _message("m1")), TurnDone)
    assert harness.call_counts == {"change": 2}
    keys = [r.step_key for r in harness.records_of("s1", StepCompleted)]
    assert [key.rsplit(".", 2)[1] for key in keys] == ["t0", "t1"]


@pytest.mark.parametrize("message_id", ["m1", None])
def test_anchor_records_the_open_run_message_id_or_null(message_id: str | None) -> None:
    harness = make_harness([chat_response(content="done")])
    _compacting(harness)
    harness.drive("s1", _message(message_id))
    dumped = harness.records_of("s1", CompactionRecord)[-1].model_dump(mode="json")
    assert "open_run_message_id" in dumped
    assert dumped["open_run_message_id"] == message_id


def test_a_second_anchor_of_the_same_run_keeps_the_message_id() -> None:
    harness = make_harness()
    _compacting(harness)
    harness.model = Dying([])
    for _ in range(2):
        with pytest.raises(SimulatedCrashError):
            harness.drive("s1", _message("m1"))
        harness.advance(timedelta(minutes=10).total_seconds())
    anchors = harness.records_of("s1", CompactionRecord)
    assert [anchor.open_run_message_id for anchor in anchors] == ["m1", "m1"]
