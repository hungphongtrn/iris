"""Rules of the run loop and the host bridge: budgets, gone tools, argument types."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import override

import pytest
from pydantic import ValidationError

from iris.adapters.memory import (
    InMemoryJournal,
    InMemoryToolRegistry,
    chat_response,
    execute_call,
)
from iris.core.canonical import sanitize_mark
from iris.core.types import (
    ApprovalDecision,
    ExecBudget,
    ExecuteResultRecord,
    Pending,
    ResumeDelay,
    StepCompleted,
    StepStarted,
    ToolCompletedEvent,
    ToolSpec,
    TurnDone,
    TurnFailed,
    TurnFailedRecord,
    TurnParked,
    Usage,
    UserMessage,
)
from tests.support import (
    DEFAULT_PRINCIPAL,
    Harness,
    SimulatedCrashError,
    crash_once,
    make_harness,
)


def _user(message_id: str = "m1") -> UserMessage:
    return UserMessage(principal=DEFAULT_PRINCIPAL, text="go", message_id=message_id)


def _script(code: str) -> Harness:
    return make_harness(
        [chat_response(tool_calls=[execute_call("c1", code)]), chat_response(content="done")]
    )


def _results(harness: Harness) -> list[object]:
    """The host results of the only execute call, as the fake sandbox returned them."""
    record = harness.records_of("s", ExecuteResultRecord)[0]
    return list[object](json.loads(record.content)["output"])


def test_budgets_and_not_a_round_count_end_a_long_run() -> None:
    call = chat_response(
        tool_calls=[execute_call("c1", 'tools.call {"name": "job", "args": {}}')],
        usage=Usage(cost=1.0),
    )
    harness = make_harness([call] * 520, budget=ExecBudget(max_llm_turns=10**6, max_cost_usd=520.0))
    harness.add_tool("job", lambda _args, _ctx: "ok")

    outcome = harness.drive("s", _user())

    assert outcome == TurnDone(stop_reason="budget_exhausted", session_id="s")
    assert harness.call_counts["job"] == 520


class _CancelSeenOnce(InMemoryJournal):
    """A cancel flag that reads true at the third question only: inside the first pass."""

    def __init__(self) -> None:
        super().__init__(clock=lambda: datetime(2026, 12, 23, tzinfo=UTC))
        self.asked = 0
        self.true_at = 0

    @override
    def cancel_requested(self, session_id: str, run_id: str) -> bool:
        self.asked += 1
        return self.asked == self.true_at


def test_a_stalled_round_fails_the_run_and_closes_it() -> None:
    stalled = 0
    for true_at in range(1, 6):
        journal = _CancelSeenOnce()
        journal.true_at = true_at
        harness = make_harness(
            [
                chat_response(
                    tool_calls=[execute_call("c1", 'tools.call {"name": "job", "args": {}}')]
                ),
                chat_response(content="done"),
                chat_response(content="again"),
            ],
            journal=journal,
        )
        harness.add_tool("job", lambda _args, _ctx: "ok")
        outcome = harness.drive("s", _user())
        if not isinstance(outcome, TurnFailed):
            continue
        stalled += 1
        assert outcome == TurnFailed(error="drive stalled", code="internal", session_id="s")
        assert [r.code for r in harness.records_of("s", TurnFailedRecord)] == ["internal"]
        assert harness.stream_types("s")[-1] == "turn.failed"

        assert isinstance(harness.drive("s", _user("m2")), TurnDone)
    assert stalled == 1


def _pending_once(harness: Harness) -> None:
    due = Pending(wake_at="2026-12-23T00:00:00Z")
    harness.add_tool("job", lambda _args, _ctx: due, replay="safe")


def test_a_tool_gone_at_its_wake_is_answered_without_a_new_start() -> None:
    harness = _script('tools.call {"name": "job", "args": {}}')
    _pending_once(harness)
    parked = harness.drive("s", _user())
    assert isinstance(parked, TurnParked)
    harness.registry.remove_tool("job")

    outcome = harness.drive("s", ResumeDelay(wake_id=parked.wake_id))

    assert isinstance(outcome, TurnDone)
    gone = {"status": "error", "code": "unknown_tool", "tool": "job"}
    assert len(harness.records_of("s", StepStarted)) == 1
    assert [r.result for r in harness.records_of("s", StepCompleted)] == [gone]
    assert [e.status for e in harness.stream("s") if isinstance(e, ToolCompletedEvent)] == ["error"]
    assert _results(harness) == [gone]


class _NoHandlers(InMemoryToolRegistry):
    """A deployment that still declares its tools and can no longer run them."""

    @override
    def get_handler(self, name: str) -> None:
        return None


def test_a_safe_tool_whose_handler_is_gone_after_a_crash_is_answered() -> None:
    harness = _script('tools.call {"name": "job", "args": {}}')
    harness.add_tool("job", lambda _args, _ctx: "ok", replay="safe")
    with pytest.raises(SimulatedCrashError):
        harness.drive("s", _user(), crash_hook=crash_once("after_step.started"))
    registry = _NoHandlers()
    spec = harness.registry.get_tool("job")
    assert isinstance(spec, ToolSpec)
    registry.add_tool(spec, lambda _args, _ctx: "ok")
    harness.registry = registry

    outcome = harness.drive("s", _user())

    assert isinstance(outcome, TurnDone)
    assert len(harness.records_of("s", StepStarted)) == 1
    assert [r.result for r in harness.records_of("s", StepCompleted)] == [
        {"status": "error", "code": "tool_unavailable", "tool": "job"}
    ]


@pytest.mark.parametrize("name", [123, None, ["job"]])
def test_a_tool_name_that_is_not_a_string_runs_nothing(name: object) -> None:
    harness = _script(
        f"tools.call {json.dumps({'name': name, 'args': {}})}\n"
        'tools.call {"name": "job", "args": {}}'
    )
    for tool in ("123", "None", "job"):
        harness.add_tool(tool, lambda _args, ctx: ctx.correlation_id)

    harness.drive("s", _user())

    refused = {
        "status": "error",
        "code": "invalid_arguments",
        "tool": "",
        "detail": "name is not a string",
    }
    assert harness.call_counts == {"job": 1}
    # The refused call used step 0, so the next one is step 1.
    assert _results(harness)[0] == refused
    assert str(_results(harness)[1]).endswith(".c1")


def test_a_refused_tool_name_replays_to_the_same_answer() -> None:
    harness = _script(
        'tools.call {"name": 123, "args": {}}\ntools.call {"name": "job", "args": {}}'
    )
    harness.add_tool("job", lambda _args, _ctx: "ok", replay="safe")
    with pytest.raises(SimulatedCrashError):
        harness.drive("s", _user(), crash_hook=crash_once("after_step.started"))

    outcome = harness.drive("s", _user())

    assert isinstance(outcome, TurnDone)
    assert len(harness.records_of("s", StepCompleted)) == 2
    assert _results(harness)[1] == "ok"
    assert _results(harness)[0] == {
        "status": "error",
        "code": "invalid_arguments",
        "tool": "",
        "detail": "name is not a string",
    }


@pytest.mark.parametrize("args", [[1, 2], None])
def test_tool_arguments_that_are_not_an_object_count_as_empty(args: object) -> None:
    harness = _script(f"tools.call {json.dumps({'name': 'job', 'args': args})}")
    seen: list[object] = []
    harness.add_tool("job", lambda given, _ctx: seen.append(given) or "ok")

    harness.drive("s", _user())

    assert seen == [{}]


@pytest.mark.parametrize(
    ("fn_name", "field"),
    [
        ("tools.search", "query"),
        ("tools.describe", "name"),
        ("skills.load", "name"),
        ("artifacts.read", "artifact_id"),
    ],
)
def test_a_lookup_argument_that_is_not_a_string_is_refused(fn_name: str, field: str) -> None:
    harness = _script(f"{fn_name} {json.dumps({field: 123})}")
    harness.add_tool("123", lambda _args, _ctx: "ok")

    harness.drive("s", _user())

    assert _results(harness) == [
        {"status": "error", "code": "invalid_arguments", "detail": f"{field} is not a string"}
    ]


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_execute_arguments_with_a_number_json_does_not_have_run_nothing(constant: str) -> None:
    arguments = f'{{"code": "stdout ran", "limit": {constant}}}'
    harness = make_harness(
        [
            chat_response(tool_calls=[execute_call("c1", "", arguments=arguments)]),
            chat_response(content="done"),
        ]
    )

    harness.drive("s", _user())

    record = harness.records_of("s", ExecuteResultRecord)[0]
    assert (record.status, json.loads(record.content)["code"]) == ("error", "invalid_arguments")


@pytest.mark.parametrize("approved", ["yes", "true", 1, 0])
def test_only_a_json_boolean_decides_an_approval(approved: object) -> None:
    decision = {
        "type": "approval.decision",
        "call_id": "c",
        "approved": approved,
        "approver": DEFAULT_PRINCIPAL.model_dump(mode="json"),
    }

    with pytest.raises(ValidationError):
        ApprovalDecision.model_validate_json(json.dumps(decision))
    with pytest.raises(ValidationError):
        ApprovalDecision.model_validate(decision)


@pytest.mark.parametrize("value", [{1: "a", "1": "b"}, {1: "\x00", "a": 1}, [{None: 1}]])
def test_a_result_with_a_key_that_is_not_a_string_is_no_result(value: object) -> None:
    harness = _script('tools.call {"name": "job", "args": {}}')
    harness.add_tool("job", lambda _args, _ctx: value, replay="safe")

    assert isinstance(harness.drive("s", _user()), TurnDone)

    [completed] = harness.records_of("s", StepCompleted)
    assert isinstance(completed.result, dict)
    assert completed.result["code"] == "invalid_result"


def test_an_unsafe_result_with_mixed_keys_is_unconfirmed_and_does_not_raise() -> None:
    harness = _script('tools.call {"name": "job", "args": {}}')
    harness.add_tool("job", lambda _args, _ctx: {1: "\x00", "a": 1})

    assert isinstance(harness.drive("s", _user()), TurnDone)

    assert harness.records_of("s", ExecuteResultRecord)[0].status == "unconfirmed"


@pytest.mark.parametrize(
    "value", [{1: "\x00", "a": 1}, {(1, 2): "\x00"}, {"a": {"\x00", 1}, 2: "\x00"}]
)
def test_marking_unsafe_text_never_raises(value: object) -> None:
    assert sanitize_mark(value).sanitized
