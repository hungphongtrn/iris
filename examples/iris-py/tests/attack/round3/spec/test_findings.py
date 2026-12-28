"""Confirmed R3-SPEC findings. Each test states what SPEC.md says and currently fails."""

import math
from datetime import UTC, datetime, timedelta

import pytest

from iris.adapters.memory import InMemoryJournal, MockModelClient, chat_response, execute_call
from iris.adapters.monty import MontySandbox
from iris.core.errors import ModelCallError
from iris.core.loop import TokenThresholdPolicy
from iris.core.projection import project_to_messages
from iris.core.types import (
    ArtifactRef,
    AssistantMessage,
    Cancel,
    ExecBudget,
    ExecuteResultRecord,
    JournalRecord,
    Outcome,
    Pending,
    ResumeDelay,
    SessionCreated,
    StepUnconfirmed,
    TurnDone,
    TurnParked,
    TurnParkedRecord,
    Unconfirmed,
    UserMessage,
    UserMessageRecord,
)
from tests.attack.round3.spec.helpers import (
    CrashAfter,
    DeadSandbox,
    RecordingSandbox,
    Summarizer,
    approve,
    call,
    die,
    message,
    run_code,
)
from tests.support import DEFAULT_PRINCIPAL, Harness, SimulatedCrashError, make_harness


def _crash(harness: Harness, user_input: UserMessage) -> None:
    with pytest.raises(SimulatedCrashError):
        harness.drive("s1", user_input)
    harness.advance(1000)


def test_crash_right_after_a_compaction_anchor_keeps_the_session(harness: Harness) -> None:
    harness.model = MockModelClient([chat_response(content="done")])
    harness.compaction_policy = TokenThresholdPolicy(threshold=1)
    harness.summarizer = Summarizer()
    harness.journal = CrashAfter(harness.journal, "compaction")
    _crash(harness, message(message_id="m1"))
    harness.compaction_policy = None

    cancel = harness.drive("s1", Cancel())
    assert cancel.type == "turn.done", cancel
    assert harness.drive("s1", message(message_id="m1")).type == "noop"
    assert len(harness.records_of("s1", SessionCreated)) == 1


@pytest.mark.parametrize("redelivery", ["decision", "wake"])
def test_superseded_runs_approval_is_never_dispatched(harness: Harness, redelivery: str) -> None:
    harness.model = MockModelClient([run_code(call("danger"))])
    harness.add_tool("danger", lambda _args, _ctx: {}, approval="required")
    parked = harness.drive("s1", message())
    assert isinstance(parked, TurnParked)
    sandbox = harness.sandbox
    harness.sandbox = DeadSandbox()
    with pytest.raises(SimulatedCrashError):
        harness.drive("s1", approve(parked.call_id))
    harness.advance(1000)
    harness.sandbox = sandbox
    harness.model = MockModelClient([die])
    _crash(harness, message("stop, do not do that"))

    stale = (
        approve(parked.call_id) if redelivery == "decision" else ResumeDelay(wake_id=parked.wake_id)
    )
    harness.model = MockModelClient([chat_response(content="new run")])
    harness.drive("s1", stale)
    assert harness.call_counts == {}


def test_call_counter_continues_past_a_call_that_was_not_journaled() -> None:
    change = call("change", '{"x": 1}')
    harness = make_harness(
        [
            chat_response(
                tool_calls=[
                    execute_call("a", call("missing") + "\n" + change),
                    execute_call("b", change),
                ]
            ),
            chat_response(content="done"),
        ]
    )
    harness.add_tool("change", lambda _args, _ctx: {})
    assert isinstance(harness.drive("s1", message()), TurnDone)
    assert harness.call_counts == {"change": 2}


@pytest.mark.parametrize("code", ["print(chr(0))", "raise ValueError(chr(0))"])
def test_nul_in_sandbox_text_is_sanitized(code: str) -> None:
    harness = make_harness([run_code(code), chat_response(content="done")], sandbox=MontySandbox())
    assert isinstance(harness.drive("s1", message()), TurnDone)


def test_system_prompt_is_frozen_for_the_session() -> None:
    harness = make_harness([chat_response(content="a"), chat_response(content="b")])
    harness.drive("s1", message())
    first = harness.model.requests[0].messages[0].content
    harness.frozen_system_prompt = True
    harness.system_prompt = "changed by a deploy"
    harness.drive("s1", message("again"))
    assert harness.model.requests[1].messages[0].content == first


def test_approval_resume_executes_from_the_snapshot() -> None:
    sandbox = RecordingSandbox()
    harness = make_harness(
        [run_code(call("get") + "\n" + call("change")), chat_response(content="done")],
        sandbox=sandbox,
    )
    harness.add_tool("get", lambda _args, _ctx: {}, replay="safe")
    harness.add_tool("change", lambda _args, _ctx: {}, approval="required")
    parked = harness.drive("s1", message())
    assert isinstance(parked, TurnParked)
    harness.drive("s1", approve(parked.call_id))
    assert sandbox.blobs[1] is not None
    assert harness.records_of("s1", ExecuteResultRecord)[0].status == "ok"


@pytest.mark.parametrize("difference", ["message_id", "attachments"])
def test_a_message_that_is_not_identical_supersedes(difference: str) -> None:
    harness = make_harness([die])
    _crash(harness, message("yes", "m1" if difference == "message_id" else None))
    attachment = ArtifactRef(artifact_id="a", mime_type="text/plain", size_bytes=1, sha256="0")
    second = (
        message("yes", "m2")
        if difference == "message_id"
        else UserMessage(principal=DEFAULT_PRINCIPAL, text="yes", attachments=[attachment])
    )
    harness.model = MockModelClient([chat_response(content="done")])
    harness.drive("s1", second)
    assert len(harness.records_of("s1", UserMessageRecord)) == 2


def test_nul_in_a_model_error_is_sanitized() -> None:
    harness = make_harness([ModelCallError("bad\x00body", retryable=False)])
    assert harness.drive("s1", message()).type == "turn.failed"


@pytest.mark.parametrize("value", [object(), math.nan], ids=["object", "nan"])
def test_tool_result_that_is_not_json_does_not_crash(value: object) -> None:
    harness = make_harness([run_code(call("f")), chat_response(content="done")])
    harness.add_tool("f", lambda _args, _ctx: value)
    outcome: Outcome = harness.drive("s1", message())
    assert outcome.type in {"turn.done", "turn.failed"}


def test_deadline_is_checked_before_a_retry_dispatch() -> None:
    harness = make_harness([run_code(call("f"))])
    harness.deadline_at = harness.clock.now() + timedelta(seconds=10)

    def slow_failure(_args: object, _ctx: object) -> object:
        if harness.call_counts["f"] == 1:
            harness.advance(12)
        raise RuntimeError

    harness.add_tool("f", slow_failure, replay="safe")
    harness.drive("s1", message())
    assert harness.call_counts == {"f": 1}


def test_tool_call_ids_stay_unique_across_compaction(harness: Harness) -> None:
    harness.model = MockModelClient(
        [
            run_code("stdout a"),
            chat_response(content="a"),
            chat_response(content="b"),
            run_code("stdout c"),
            chat_response(content="c"),
        ]
    )
    harness.drive("s1", message("1"))
    harness.compaction_policy = TokenThresholdPolicy(threshold=1)
    harness.summarizer = Summarizer()
    harness.drive("s1", message("2"))
    harness.compaction_policy = None
    harness.drive("s1", message("3"))
    ids = [c.id for r in harness.records_of("s1", AssistantMessage) for c in r.tool_calls]
    assert len(ids) == len(set(ids)), ids


def test_dangling_call_does_not_borrow_another_calls_unconfirmed() -> None:
    records: list[JournalRecord] = [
        AssistantMessage(offset=0, tool_calls=[execute_call("A", ""), execute_call("B", "")]),
        StepUnconfirmed(
            offset=1,
            step_key="r.t0.c0",
            tool="t",
            args_hash="h",
            unconfirmed=Unconfirmed(correlation_id="r.t0.c0"),
            pass_id="A",  # noqa: S106  # execute call id, not a password
        ),
        ExecuteResultRecord(offset=2, tool_call_id="A", content="a", status="unconfirmed"),
    ]
    dangling = project_to_messages(records)[-1]
    assert dangling.tool_call_id == "B"
    assert dangling.content == '{"status":"interrupted"}'


def test_pending_retries_only_after_its_own_wake() -> None:
    harness = make_harness([run_code(call("p")), chat_response(content="done")])

    def busy_once(_args: object, _ctx: object) -> object:
        if harness.call_counts["p"] == 1:
            return Pending(wake_at="2026-12-23T01:00:00Z")
        return {}

    harness.add_tool("p", busy_once)
    harness.journal = CrashAfter(harness.journal, "step.pending")
    _crash(harness, message(message_id="m1"))
    harness.deadline_at = harness.clock.now()
    paused = harness.drive("s1", message(message_id="m1"))
    assert isinstance(paused, TurnParked)
    harness.deadline_at = None
    harness.drive("s1", ResumeDelay(wake_id=paused.wake_id))
    assert harness.call_counts == {"p": 1}


def test_recovered_approved_call_respects_max_wakeups() -> None:
    harness = make_harness(
        [run_code(call("p") + "\n" + call("danger")), chat_response(content="done")],
        budget=ExecBudget(max_wakeups=1),
    )

    def busy_once(_args: object, _ctx: object) -> object:
        if harness.call_counts["p"] == 1:
            return Pending(wake_at="2026-12-23T00:00:01Z")
        return {}

    harness.add_tool("p", busy_once, replay="safe")
    harness.add_tool(
        "danger",
        lambda _args, _ctx: Pending(wake_at="2026-12-23T01:00:00Z"),
        approval="required",
    )
    delayed = harness.drive("s1", message())
    assert isinstance(delayed, TurnParked)
    harness.advance(100)
    parked = harness.drive("s1", ResumeDelay(wake_id=delayed.wake_id))
    assert isinstance(parked, TurnParked)
    sandbox = harness.sandbox
    harness.sandbox = DeadSandbox()
    with pytest.raises(SimulatedCrashError):
        harness.drive("s1", approve(parked.call_id))
    harness.advance(100)
    harness.sandbox = sandbox
    harness.drive("s1", approve(parked.call_id))
    delays = [r for r in harness.records_of("s1", TurnParkedRecord) if r.reason == "delay"]
    assert len(delays) == 1


def test_memory_journal_rejects_a_negative_lease_ttl() -> None:
    with pytest.raises(ValueError, match="ttl"):
        InMemoryJournal().acquire_lease("s1", -1, datetime.now(UTC))


def test_wake_for_a_pending_without_utc_offset_returns_an_outcome() -> None:
    harness = make_harness([run_code(call("p")), chat_response(content="done")])
    harness.add_tool("p", lambda _args, _ctx: Pending(wake_at="2026-12-23T00:05:00"))
    parked = harness.drive("s1", message())
    assert isinstance(parked, TurnParked)
    harness.advance(1000)
    harness.drive("s1", ResumeDelay(wake_id=parked.wake_id))
