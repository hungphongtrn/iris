"""End-to-end drive() tests with the real Monty sandbox and scripted model.

These exercise the whole core loop against pydantic-monty (no fake sandbox): real
Python execute code calls host functions, parks for approval with a VM snapshot,
resumes in a brand-new MontySandbox instance, spills oversized output to the
artifact store and reads it back with artifacts.read.
"""

import json
from collections.abc import Callable

import pytest

from iris.adapters.memory import MockModelClient, chat_response, execute_call
from iris.adapters.memory.model import Step
from iris.adapters.monty.sandbox import MontySandbox
from iris.adapters.postgres.journal import PgJournal
from iris.adapters.postgres.stream import PgConnection
from iris.core.projection import reconstruct_request_messages
from iris.core.protocols import Journal
from iris.core.types import (
    ApprovalDecision,
    ExecBudget,
    ExecuteResultRecord,
    LlmRequest,
    Pending,
    ResumeDelay,
    RuntimeUpdate,
    StepUnconfirmed,
    ToolParked,
    ToolSpec,
    TurnDone,
    TurnParked,
    UserMessage,
)
from tests.support import (
    DEFAULT_PRINCIPAL,
    Harness,
    SimulatedCrashError,
    crash_once,
    make_harness,
)


def user(text: str = "go", message_id: str | None = None) -> UserMessage:
    """A user message from the default principal."""
    return UserMessage(principal=DEFAULT_PRINCIPAL, text=text, message_id=message_id)


def monty_harness(
    steps: list[Step],
    *,
    budget: ExecBudget | None = None,
    approval_ttl_s: float = 3600.0,
    journal: Journal | None = None,
) -> Harness:
    """Harness whose sandbox is the real MontySandbox."""
    return make_harness(
        steps,
        sandbox=MontySandbox(),
        budget=budget,
        approval_ttl_s=approval_ttl_s,
        journal=journal,
    )


def test_happy_path_tool_call() -> None:
    harness = monty_harness(
        [
            chat_response(
                tool_calls=[execute_call("c1", 'result = tools.call("echo", {"x": 1})\nresult')]
            ),
            chat_response(content="done"),
        ]
    )
    harness.add_tool("echo", lambda args, _ctx: {"echo": args}, replay="safe")
    outcome = harness.drive("s1", user())
    assert isinstance(outcome, TurnDone)
    assert harness.call_counts == {"echo": 1}
    result = harness.records_of("s1", ExecuteResultRecord)[0]
    assert result.status == "ok"
    envelope = json.loads(result.content)
    assert envelope["output"] == {"echo": {"x": 1}}
    assert harness.stream_types("s1") == [
        "turn.started",
        "tool.started",
        "tool.completed",
        "text.delta",
        "turn.done",
    ]


def test_approval_park_snapshot_resume_in_new_monty_instance() -> None:
    code = 'print("before")\nx = tools.call("danger", {"id": 7})\nprint("after", x["id"])\n{"x": x}'
    harness = monty_harness(
        [
            chat_response(tool_calls=[execute_call("c1", code)]),
            chat_response(content="done"),
        ]
    )
    harness.add_tool(
        "danger",
        lambda args, _ctx: {"id": args["id"]},
        replay="unsafe",
        approval="required",
        required_scope="sap:approve",
    )
    parked = harness.drive("s1", user())
    assert isinstance(parked, TurnParked)
    assert parked.reason == "approval"
    assert parked.call_id is not None
    parked_record = harness.records_of("s1", ToolParked)[0]
    assert parked_record.state_blob
    assert parked_record.stdout == "before\n"
    assert harness.call_counts == {}
    harness.sandbox = MontySandbox()  # a brand-new sandbox instance resumes the snapshot
    outcome = harness.drive(
        "s1",
        ApprovalDecision(call_id=parked.call_id, approved=True, approver=DEFAULT_PRINCIPAL),
    )
    assert isinstance(outcome, TurnDone)
    assert harness.call_counts == {"danger": 1}
    envelope = json.loads(harness.records_of("s1", ExecuteResultRecord)[0].content)
    assert envelope["output"] == {"x": {"id": 7}}
    assert envelope["stdout"] == "before\nafter 7\n"


def test_unsafe_crash_becomes_unconfirmed() -> None:
    harness = monty_harness(
        [
            chat_response(tool_calls=[execute_call("c1", 'tools.call("writer", {"id": 1})')]),
            chat_response(content="done"),
        ]
    )
    harness.add_tool(
        "writer", lambda _args, _ctx: {"ok": True}, replay="unsafe", verify_with="status"
    )
    with pytest.raises(SimulatedCrashError):
        harness.drive("s1", user(message_id="m1"), crash_hook=crash_once("after_step.started"))
    assert harness.call_counts == {}
    outcome = harness.drive("s1", user(message_id="m1"))
    assert isinstance(outcome, TurnDone)
    unconfirmed = harness.records_of("s1", StepUnconfirmed)
    assert len(unconfirmed) == 1
    assert unconfirmed[0].unconfirmed.correlation_id == "run-1.t0.c0"
    assert harness.call_counts == {}
    result = harness.records_of("s1", ExecuteResultRecord)[0]
    assert result.status == "unconfirmed"


def test_delay_park_then_resume_retries_tool() -> None:
    state = {"calls": 0}

    def slow(_args: dict[str, object], _ctx: object) -> object:
        state["calls"] += 1
        if state["calls"] == 1:
            return Pending(wake_at="2026-12-23T01:00:00Z", note="waiting")
        return {"ok": True}

    harness = monty_harness(
        [
            chat_response(tool_calls=[execute_call("c1", 'tools.call("slow", {})')]),
            chat_response(content="done"),
        ]
    )
    harness.add_tool("slow", slow)
    parked = harness.drive("s1", user())
    assert isinstance(parked, TurnParked)
    assert parked.reason == "delay"
    harness.advance(3600)
    outcome = harness.drive("s1", ResumeDelay(wake_id=parked.wake_id))
    assert isinstance(outcome, TurnDone)
    assert harness.call_counts == {"slow": 2}


def test_artifact_spill_then_artifacts_read_inside_script() -> None:
    harness = monty_harness(
        [
            chat_response(tool_calls=[execute_call("c1", 'tools.call("big", {})')]),
            chat_response(content="first done"),
        ],
        budget=ExecBudget(max_output_bytes=20),
    )
    harness.add_tool("big", lambda _args, _ctx: "x" * 200, replay="safe")
    harness.drive("s1", user())
    spilled = harness.records_of("s1", ExecuteResultRecord)[0]
    assert spilled.artifact is not None
    artifact_id = spilled.artifact.artifact_id
    harness.model = MockModelClient(
        [
            chat_response(tool_calls=[execute_call("c2", f'artifacts.read("{artifact_id}")')]),
            chat_response(content="second done"),
        ]
    )
    harness.drive("s1", user("again"))
    read_back = harness.records_of("s1", ExecuteResultRecord)[1]
    assert "x" * 200 in read_back.content


def test_runtime_update_keeps_frozen_request_prefix() -> None:
    harness = monty_harness(
        [
            chat_response(tool_calls=[execute_call("c1", 'tools.call("echo", {"x": 1})')]),
            chat_response(content="first done"),
        ]
    )
    harness.add_tool("echo", lambda args, _ctx: args, replay="safe")
    harness.drive("s1", user())
    harness.registry.add_tool(
        ToolSpec(name="new_tool", description="spawned"), lambda args, _ctx: args
    )
    harness.model = MockModelClient([chat_response(content="second done")])
    harness.drive("s1", user("next"))
    requests = harness.records_of("s1", LlmRequest)
    assert len(requests) == 3
    records = harness.records("s1")
    first, second = requests[0], requests[2]
    first_messages = reconstruct_request_messages(
        records, first, system_prompt=harness.system_prompt
    )
    second_messages = reconstruct_request_messages(
        records, second, system_prompt=harness.system_prompt
    )
    assert first_messages[0] == second_messages[0]
    assert first.request["tools"] == second.request["tools"]
    update = harness.records_of("s1", RuntimeUpdate)[0]
    assert update.diff.added_tools == ["new_tool"]
    assert any("<runtime-update>" in (message.content or "") for message in second_messages)


@pytest.mark.pg
def test_happy_and_approval_scenario_on_pg(
    connect: Callable[[], PgConnection],
) -> None:
    harness = monty_harness(
        [
            chat_response(tool_calls=[execute_call("c1", 'tools.call("echo", {"x": 2})')]),
            chat_response(content="happy done"),
        ]
    )
    harness.journal = PgJournal(connect, clock=harness.clock.now)
    harness.add_tool("echo", lambda args, _ctx: args, replay="safe")
    outcome = harness.drive("pg-session", user())
    assert isinstance(outcome, TurnDone)
    assert harness.call_counts == {"echo": 1}
    assert harness.records_of("pg-session", ExecuteResultRecord)[0].status == "ok"

    code = 'print("before")\nx = tools.call("danger", {"id": 9})\n{"x": x}'
    harness.model = MockModelClient(
        [
            chat_response(tool_calls=[execute_call("c2", code)]),
            chat_response(content="approval done"),
        ]
    )
    harness.add_tool(
        "danger",
        lambda args, _ctx: {"id": args["id"]},
        replay="unsafe",
        approval="required",
    )
    parked = harness.drive("pg-session-2", user())
    assert isinstance(parked, TurnParked)
    assert parked.reason == "approval"
    assert parked.call_id is not None
    assert harness.records_of("pg-session-2", ToolParked)[0].state_blob
    outcome = harness.drive(
        "pg-session-2",
        ApprovalDecision(call_id=parked.call_id, approved=True, approver=DEFAULT_PRINCIPAL),
    )
    assert isinstance(outcome, TurnDone)
    assert harness.call_counts["danger"] == 1


def test_a_spilled_result_has_the_same_key_order_on_every_pass() -> None:
    code = 'big = tools.call("big", {})\ntools.call("echo", {"first": list(big)[0]})'
    harness = monty_harness(
        [
            chat_response(tool_calls=[execute_call("c1", code)]),
            chat_response(content="done"),
        ]
    )
    harness.inline_limit_bytes = 8
    harness.add_tool("big", lambda _args, _ctx: {"zeta": 1, "alpha": 2}, replay="unsafe")
    harness.add_tool("echo", lambda args, _ctx: args, replay="safe")
    with pytest.raises(SimulatedCrashError):
        harness.drive(
            "s1", user(message_id="m1"), crash_hook=crash_once("after_step.started", "run-1.t0.c1")
        )
    outcome = harness.drive("s1", user(message_id="m1"))
    assert isinstance(outcome, TurnDone)
    assert harness.records_of("s1", ExecuteResultRecord)[0].status == "ok"
    assert harness.call_counts == {"big": 1, "echo": 1}
