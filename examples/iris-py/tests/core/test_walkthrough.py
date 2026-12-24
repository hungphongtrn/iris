"""Read-me-first walkthrough: three scenarios, each asserting the journal step by step.

Everything runs on in-memory adapters: an `InMemoryJournal`, a `FakeSandbox` that runs a
tiny script language (`tools.call {...}`) and a `MockModelClient` replaying scripted
replies. The journal is the only state: each `drive()` call rebuilds what it needs from it.
The spec sections involved are SPEC 5.3 (run loop), 5.4 (host bridge), 5.5 (replay) and
5.7 (parking).
"""

import pytest

from iris.adapters.memory import chat_response, execute_call
from iris.core.types import (
    ApprovalDecision,
    ExecuteResultRecord,
    StepUnconfirmed,
    TurnDone,
    TurnParked,
    UserMessage,
)
from tests.support import (
    DEFAULT_PRINCIPAL,
    SimulatedCrashError,
    crash_once,
    make_harness,
)


def say(text: str, message_id: str | None = None) -> UserMessage:
    """A user message from the default principal."""
    return UserMessage(principal=DEFAULT_PRINCIPAL, text=text, message_id=message_id)


def script_calling(tool: str) -> str:
    """The sandbox script the model "writes": one `tools.call` of `tool`."""
    return f'tools.call {{"name": "{tool}", "args": {{}}}}'


def test_plain_chat_turn() -> None:
    # The model answers with text only: no tool, so no step records.
    harness = make_harness([chat_response(content="hi there")])

    outcome = harness.drive("s1", say("hello"))

    assert isinstance(outcome, TurnDone)
    assert outcome.stop_reason == "assistant"
    assert harness.record_types("s1") == [
        "session.created",
        "user.message",
        "llm.request",  # the frozen request, journaled before the call
        "llm.response",  # the raw reply, journaled after
        "assistant.message",
        "turn.done",
    ]
    # The client stream is a separate outbox the journal commits atomically with records.
    assert harness.stream_types("s1") == ["turn.started", "text.delta", "turn.done"]


def test_tool_call_parks_for_approval_then_completes() -> None:
    harness = make_harness(
        [
            chat_response(tool_calls=[execute_call("c1", script_calling("danger"))]),
            chat_response(content="done"),
        ]
    )
    harness.add_tool(
        "danger",
        lambda _args, _ctx: {"changed": True},
        approval="required",
        required_scope="sap:approve",
    )

    # First invocation: the bridge hits an approval gate and the turn parks. The handler
    # has NOT run, and the invocation returns; nothing waits in memory.
    parked = harness.drive("s1", say("do it"))
    assert isinstance(parked, TurnParked)
    assert parked.reason == "approval"
    assert harness.call_counts == {}
    assert harness.record_types("s1")[-2:] == ["tool.parked", "turn.parked"]
    assert harness.stream_types("s1") == [
        "turn.started",
        "tool.parked",
        "approval.requested",
        "turn.parked",
    ]

    # Second invocation: a new input, a new drive(). It finds the park in the journal,
    # records the decision, replays the script and this time dispatches the tool once.
    decision = ApprovalDecision(
        call_id=parked.call_id or "", approved=True, approver=DEFAULT_PRINCIPAL
    )
    done = harness.drive("s1", decision)
    assert isinstance(done, TurnDone)
    assert harness.call_counts == {"danger": 1}
    assert harness.record_types("s1")[-8:] == [
        "approval.decided",
        "step.started",  # written BEFORE the handler runs
        "step.completed",  # written after; replay returns this recorded result
        "execute.result",  # what the model sees for its tool call
        "llm.request",
        "llm.response",
        "assistant.message",
        "turn.done",
    ]
    assert harness.records_of("s1", ExecuteResultRecord)[0].status == "ok"


def test_unsafe_tool_lost_after_step_started_is_unconfirmed() -> None:
    harness = make_harness(
        [
            chat_response(tool_calls=[execute_call("c1", script_calling("post_invoice"))]),
            chat_response(content="I will verify first"),
        ]
    )
    harness.add_tool(
        "post_invoice",
        lambda _args, _ctx: {"document": "5100000001"},
        replay="unsafe",
        verify_with="get_invoice",
    )

    # The worker dies right after `step.started` is journaled. We cannot know whether the
    # unsafe effect happened, and the handler never returned to us.
    with pytest.raises(SimulatedCrashError):
        harness.drive("s1", say("post", "m1"), crash_hook=crash_once("after_step.started"))
    assert harness.record_types("s1")[-1] == "step.started"

    # The redelivered message resumes the run. An unsafe step with a start and no result
    # is never re-dispatched: it is closed as `step.unconfirmed` and the model is told so.
    outcome = harness.drive("s1", say("post", "m1"))

    assert isinstance(outcome, TurnDone)
    assert harness.call_counts == {}
    assert harness.record_types("s1")[5:8] == [
        "step.started",
        "step.unconfirmed",
        "execute.result",
    ]
    (unconfirmed,) = harness.records_of("s1", StepUnconfirmed)
    assert unconfirmed.unconfirmed.verify_with == "get_invoice"
    assert harness.records_of("s1", ExecuteResultRecord)[0].status == "unconfirmed"
