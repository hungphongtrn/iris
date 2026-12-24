"""Release 0.2.0 safety fixes: park-first resolution, failed-pass unconfirmed, journaled
non-dispatch errors, the compaction boundary, stale decision recovery and fork origin."""

import json
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import Any, override
from unittest.mock import patch

import pytest

from iris.adapters.memory import (
    FakeSandbox,
    InMemoryJournal,
    MockModelClient,
    chat_response,
    execute_call,
)
from iris.adapters.memory.sandbox import FakeSandboxSession
from iris.core.bridge import BridgeContext, JournalBridge, SessionLog
from iris.core.errors import AbortPassError, ParkExecutionError
from iris.core.loop import TokenThresholdPolicy, _StateTracker, compaction_allowed
from iris.core.protocols import HostBridge, ModelResult
from iris.core.types import (
    ApprovalDecision,
    ChatMessage,
    ChatRequest,
    CompactionRecord,
    ExecBudget,
    ExecuteResultRecord,
    Failed,
    JournalRecord,
    NoOp,
    Principal,
    SandboxContext,
    SandboxResult,
    StepCompleted,
    StepStarted,
    StepUnconfirmed,
    TurnDone,
    TurnParked,
    TurnPaused,
    UserMessage,
    UserMessageRecord,
)
from tests.support import (
    DEFAULT_PRINCIPAL,
    Harness,
    SimulatedCrashError,
    crash_once,
    make_harness,
    snapshot_sandbox,
)

EXECUTE_CALL = "tc0000000"
APPROVER = Principal(tenant_id="tenant-1", actor_id="a", scopes=["sap:approve"])
DANGER = 'tools.call {"name": "danger", "args": {"amount": 1}}'


class _Summarizer:
    def summarize(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        del messages
        return [ChatMessage(role="assistant", content="(summary)")]


class _Dying(MockModelClient):
    @override
    def complete(self, request: ChatRequest) -> ModelResult:
        raise SimulatedCrashError


class _Drifting(FakeSandbox):
    """A sandbox whose script changes between passes (a nondeterministic script)."""

    swap: tuple[str, str] | None = None

    @override
    def open(self, context: SandboxContext) -> AbstractContextManager[Any]:
        outer = self

        class Session(FakeSandboxSession):
            @override
            def execute(
                self, code: str, bridge: HostBridge, state_blob: bytes | None = None
            ) -> SandboxResult:
                if outer.swap is not None:
                    code = code.replace(*outer.swap)
                return super().execute(code, bridge, state_blob)

        return nullcontext(Session(context, supports_snapshot=False))


class _Failing(FakeSandbox):
    """A sandbox that fails before running anything once `broken` is set."""

    broken = False

    @override
    def open(self, context: SandboxContext) -> AbstractContextManager[Any]:
        if not self.broken:
            return super().open(context)

        class Session(FakeSandboxSession):
            @override
            def execute(
                self, code: str, bridge: HostBridge, state_blob: bytes | None = None
            ) -> SandboxResult:
                del code, bridge, state_blob
                return Failed(error="interpreter out of memory", stdout="")

        return nullcontext(Session(context, supports_snapshot=False))


def _message(text: str = "go", message_id: str | None = None) -> UserMessage:
    return UserMessage(principal=DEFAULT_PRINCIPAL, text=text, message_id=message_id)


def _decision(call_id: str, *, approved: bool) -> ApprovalDecision:
    return ApprovalDecision(call_id=call_id, approved=approved, approver=APPROVER)


def _parked(sandbox: FakeSandbox | None = None, code: str = DANGER) -> tuple[Harness, str]:
    harness = make_harness(
        [chat_response(tool_calls=[execute_call("c1", code)]), chat_response(content="done")],
        sandbox=sandbox,
    )
    harness.add_tool(
        "danger", lambda a, _c: {"did": a}, approval="required", required_scope="sap:approve"
    )
    outcome = harness.drive("s1", _message())
    assert isinstance(outcome, TurnParked)
    assert outcome.call_id is not None
    return harness, outcome.call_id


def _content(harness: Harness) -> dict[str, Any]:
    (result, *_rest) = harness.records_of("s1", ExecuteResultRecord)
    loaded: dict[str, Any] = json.loads(result.content)
    return loaded


# --------------------------------------------------------------------------- S1


def test_rejected_park_is_not_overridden_by_a_policy_change() -> None:
    harness, call_id = _parked()
    harness.add_tool("danger", lambda a, _c: {"did": a})
    harness.drive("s1", _decision(call_id, approved=False))
    assert harness.call_counts == {}
    assert _content(harness)["output"][0]["status"] == "rejected"
    assert not harness.records_of("s1", StepStarted)


def test_rejected_park_survives_tool_removal() -> None:
    harness, call_id = _parked()
    harness.registry.remove_tool("danger")
    harness.drive("s1", _decision(call_id, approved=False))
    assert _content(harness)["output"][0] == {
        "status": "rejected",
        "call_id": call_id,
        "reason": None,
    }
    assert not harness.records_of("s1", StepCompleted)


@pytest.mark.parametrize("approved", [False, True], ids=["rejected", "approved"])
def test_a_parked_call_with_changed_arguments_is_replay_diverged(*, approved: bool) -> None:
    sandbox = _Drifting()
    harness, call_id = _parked(sandbox)
    sandbox.swap = ('"amount": 1', '"amount": 999')
    harness.drive("s1", _decision(call_id, approved=approved))
    content = _content(harness)
    assert content["status"] == "replay_diverged"
    assert content["step_key"] == "run-1.t0.c0"
    assert harness.call_counts == {}


def test_a_parked_call_of_another_tool_is_replay_diverged() -> None:
    sandbox = _Drifting()
    harness, call_id = _parked(sandbox)
    harness.add_tool("other", lambda _a, _c: 1)
    sandbox.swap = ('"danger"', '"other"')
    harness.drive("s1", _decision(call_id, approved=False))
    assert _content(harness)["status"] == "replay_diverged"
    assert harness.call_counts == {}


def test_approved_park_of_a_removed_tool_returns_the_error_without_dispatch() -> None:
    harness, call_id = _parked()
    harness.registry.remove_tool("danger")
    harness.drive("s1", _decision(call_id, approved=True))
    assert _content(harness)["output"][0]["code"] == "unknown_tool"
    assert harness.call_counts == {}
    assert not harness.records_of("s1", StepStarted)


def test_an_undecided_park_is_parked_again_whatever_the_live_policy_says() -> None:
    harness, _call_id = _parked()
    harness.add_tool("danger", lambda a, _c: {"did": a})
    rehydration = harness.journal.read_from_latest_compaction("s1")
    token = harness.journal.acquire_lease("s1", 60, harness.clock.now())
    log = SessionLog(
        harness.journal,
        session_id="s1",
        lease_token=token,
        records=list(rehydration.records),
        tail_offset=rehydration.tail_offset,
        now_ts="2026-12-23T00:00:00Z",
    )
    bridge = JournalBridge(
        log,
        BridgeContext(
            session_id="s1",
            run_id="run-1",
            turn=0,
            pass_id=EXECUTE_CALL,
            start_n=0,
            principal=DEFAULT_PRINCIPAL,
            now_ts="2026-12-23T00:00:00Z",
            budget=ExecBudget(),
        ),
        harness.registry,
        harness.artifacts,
    )
    with pytest.raises(ParkExecutionError):
        bridge.call("tools.call", {"name": "danger", "args": {"amount": 1}})
    assert harness.call_counts == {}


# --------------------------------------------------------------------------- S2


def _crash_in_flight(sandbox: FakeSandbox, steps: list[Any]) -> Harness:
    harness = make_harness(steps, sandbox=sandbox)
    harness.add_tool("sap_post_invoice", lambda _a, _c: {"document": "51"}, verify_with="sap_get")
    with pytest.raises(SimulatedCrashError):
        harness.drive("s1", _message("post", "m1"), crash_hook=crash_once("after_step.started"))
    return harness


POST = 'tools.call {"name": "sap_post_invoice", "args": {"invoice": "INV-1"}}'


def test_failed_pass_marks_the_step_unconfirmed_in_the_same_append_as_its_result() -> None:
    sandbox = _Failing()
    harness = _crash_in_flight(
        sandbox, [chat_response(tool_calls=[execute_call("c1", POST)]), chat_response(content="ok")]
    )
    sandbox.broken = True
    with patch.object(harness.journal, "append", wraps=harness.journal.append) as spy:
        outcome = harness.drive("s1", _message("post", "m1"))
    appends = [[record.type for record in call.args[4]] for call in spy.call_args_list]
    assert isinstance(outcome, TurnDone)
    assert ["step.unconfirmed", "execute.result"] in appends
    (marked,) = harness.records_of("s1", StepUnconfirmed)
    assert marked.step_key == "run-1.t0.c0"
    assert marked.reason == "pass_failed"
    content = _content(harness)
    assert content["status"] == "error"
    assert content["unconfirmed"] == [
        {
            "status": "unconfirmed",
            "correlation_id": "run-1.t0.c0",
            "verify_with": "sap_get",
            "reconcile_note": None,
        }
    ]
    tool_message = next(m for m in harness.model.requests[1].messages if m.role == "tool")
    assert json.loads(str(tool_message.content))["unconfirmed"][0]["correlation_id"] == (
        "run-1.t0.c0"
    )


def test_failed_pass_without_an_in_flight_step_has_no_unconfirmed_member() -> None:
    harness = make_harness(
        [chat_response(tool_calls=[execute_call("c1", "raise boom")]), chat_response(content="ok")]
    )
    harness.drive("s1", _message())
    assert _content(harness) == {"error": "boom", "status": "error", "stdout": ""}


def test_tool_call_limit_marks_the_in_flight_step_unconfirmed() -> None:
    harness = _crash_in_flight(
        FakeSandbox(),
        [chat_response(tool_calls=[execute_call("c1", POST)]), chat_response(content="ok")],
    )
    harness.budget = ExecBudget(max_tool_calls_per_turn=0)
    harness.drive("s1", _message("post", "m1"))
    (marked,) = harness.records_of("s1", StepUnconfirmed)
    content = _content(harness)
    assert content["code"] == "max_tool_calls_per_turn"
    assert [u["correlation_id"] for u in content["unconfirmed"]] == [marked.step_key]
    types = harness.record_types("s1")
    assert types.index("step.unconfirmed") + 1 == types.index("execute.result")


# --------------------------------------------------------------------------- S3


@pytest.mark.parametrize("snapshot", [False, True], ids=["replay", "snapshot"])
def test_unknown_tool_answer_is_replayed_after_the_tool_is_registered(*, snapshot: bool) -> None:
    code = 'tools.call {"name": "late", "args": {}}\n' + DANGER
    harness, call_id = _parked(snapshot_sandbox() if snapshot else FakeSandbox(), code)
    harness.add_tool("late", lambda _a, _c: {"side": "effect"})
    harness.drive("s1", _decision(call_id, approved=True))
    assert harness.call_counts == {"danger": 1}
    output = _content(harness)["output"]
    if not snapshot:
        assert output[0] == {"status": "error", "code": "unknown_tool", "tool": "late"}
    (first, *_rest) = harness.records_of("s1", StepCompleted)
    assert (first.step_key, first.tool) == ("run-1.t0.c0", "late")
    assert first.args_hash is not None
    assert [r.step_key for r in harness.records_of("s1", StepStarted)] == ["run-1.t0.c1"]
    events = [e.step_key for e in harness.stream("s1") if e.type == "tool.started"]
    assert events == ["run-1.t0.c1"]


def _call(harness: Harness, args: dict[str, object], session_id: str = "s1") -> object:
    """One `tools.call` of a fresh bridge over the journal as it stands (a replayed pass)."""
    rehydration = harness.journal.read_from_latest_compaction(session_id)
    token = harness.journal.acquire_lease(session_id, 60, harness.clock.now())
    log = SessionLog(
        harness.journal,
        session_id=session_id,
        lease_token=token,
        records=list(rehydration.records),
        tail_offset=rehydration.tail_offset,
        now_ts="2026-12-23T00:00:00Z",
    )
    bridge = JournalBridge(
        log,
        BridgeContext(
            session_id=session_id,
            run_id="run-1",
            turn=0,
            pass_id=EXECUTE_CALL,
            start_n=0,
            principal=DEFAULT_PRINCIPAL,
            now_ts="2026-12-23T00:00:00Z",
            budget=ExecBudget(),
        ),
        harness.registry,
        harness.artifacts,
    )
    try:
        return bridge.call("tools.call", args)
    finally:
        harness.journal.release_lease(session_id, token)


def test_invalid_arguments_are_journaled_with_a_null_hash_and_replayed() -> None:
    harness = make_harness([chat_response(tool_calls=[execute_call("c1", "raise x")])])
    harness.add_tool("side", lambda _a, _c: 1, replay="safe")
    harness.drive("s1", _message())
    bad: dict[str, object] = {"name": "side", "args": {"x": float("nan")}}
    first = _call(harness, bad)
    assert isinstance(first, dict)
    assert first["code"] == "invalid_arguments"
    (record,) = harness.records_of("s1", StepCompleted)
    assert (record.tool, record.args_hash) == ("side", None)
    assert _call(harness, bad) == first
    with pytest.raises(AbortPassError) as diverged:
        _call(harness, {"name": "side", "args": {"x": 1}})
    assert diverged.value.reason == "replay_diverged"
    with pytest.raises(AbortPassError):
        _call(harness, {"name": "other", "args": {"x": float("nan")}})
    assert harness.call_counts == {}


def test_non_json_arguments_on_a_step_with_other_records_are_replay_diverged() -> None:
    harness = make_harness([chat_response(tool_calls=[execute_call("c1", "raise x")])])
    harness.add_tool("side", lambda _a, _c: 1, replay="safe")
    harness.drive("s1", _message())
    _call(harness, {"name": "side", "args": {"x": 1}})
    with pytest.raises(AbortPassError) as diverged:
        _call(harness, {"name": "side", "args": {"x": float("nan")}})
    assert diverged.value.reason == "replay_diverged"


def test_an_unknown_tool_answer_is_not_progress_for_deadline_pauses() -> None:
    harness = make_harness([chat_response(tool_calls=[execute_call("c1", "raise x")])])
    harness.drive("s1", _message())
    base = list(harness.records("s1"))
    paused = TurnPaused(wake_id="w", run_id="run-1")
    answered = StepCompleted(
        step_key="run-1.t0.c0", tool="nope", args_hash="a" * 64, run_id="run-1"
    )
    executed = StepCompleted(step_key="run-1.t0.c1", result=1, run_id="run-1")

    def pauses(extra: Sequence[JournalRecord]) -> int:
        tracker = _StateTracker.from_anchor(None, [*base, paused, *extra])
        return tracker.state().counters.deadline_pauses

    assert pauses([]) == 1
    assert pauses([answered]) == 1
    assert pauses([executed]) == 0


# --------------------------------------------------------------------------- C1


def _completed_run() -> Harness:
    harness = make_harness(
        [chat_response(tool_calls=[execute_call("c1", POST)]), chat_response(content="ok")]
    )
    harness.add_tool("sap_post_invoice", lambda _a, _c: {"document": "51"})
    assert isinstance(harness.drive("s1", _message()), TurnDone)
    return harness


@pytest.mark.parametrize(
    ("last", "allowed"),
    [
        ("session.created", True),
        ("user.message", True),
        ("llm.request", False),
        ("assistant.message", False),
        ("step.started", False),
        ("step.completed", False),
        ("execute.result", True),
        ("turn.done", True),
    ],
)
def test_compaction_boundary_along_a_run(*, last: str, allowed: bool) -> None:
    records = list(_completed_run().records("s1"))
    for cut in [i for i, r in enumerate(records) if r.type == last]:
        prefix = records[: cut + 1]
        assert compaction_allowed(prefix) is allowed, [r.type for r in prefix]


def test_the_second_llm_request_blocks_until_its_response_unless_one_is_superseded() -> None:
    records = list(_completed_run().records("s1"))
    cut = [i for i, r in enumerate(records) if r.type == "llm.request"][1]
    prefix = records[: cut + 1]
    assert not compaction_allowed(prefix)
    assert compaction_allowed(prefix, before_next_request=True)


def test_an_approval_parked_session_refuses_compaction() -> None:
    harness, _call_id = _parked()
    assert not compaction_allowed(harness.records("s1"))


def test_a_decided_but_unresumed_approval_refuses_compaction() -> None:
    harness, call_id = _parked()
    records = list(harness.records("s1"))
    decided = ApprovalDecision(call_id=call_id, approved=True, approver=APPROVER)
    harness.drive("s1", decided)
    full = harness.records("s1")
    cut = next(i for i, r in enumerate(full) if r.type == "approval.decided")
    assert not compaction_allowed(full[: cut + 1])
    assert len(records) <= cut


def test_a_delay_parked_session_refuses_compaction() -> None:
    from iris.core.types import Pending  # noqa: PLC0415  # only this test needs it

    harness = make_harness(
        [chat_response(tool_calls=[execute_call("c1", 'tools.call {"name": "later"}')])]
    )
    harness.add_tool("later", lambda _a, _c: Pending(wake_at="2026-12-23T00:10:00Z"), replay="safe")
    outcome = harness.drive("s1", _message())
    assert isinstance(outcome, TurnParked)
    assert outcome.reason == "delay"
    assert not compaction_allowed(harness.records("s1"))


def test_a_deadline_paused_session_refuses_compaction() -> None:
    harness = make_harness([chat_response(content="never asked")])
    harness.deadline_at = harness.clock.now()
    outcome = harness.drive("s1", _message())
    assert isinstance(outcome, TurnParked)
    assert outcome.reason == "deadline"
    assert not compaction_allowed(harness.records("s1"))


def test_a_cancel_request_in_the_open_run_refuses_compaction() -> None:
    from iris.core.types import CancelRequested  # noqa: PLC0415  # only this test needs it

    records = [*_completed_run().records("s1")[:2], CancelRequested(run_id="run-1")]
    assert not compaction_allowed(records)


def test_compaction_allowed_reads_the_tail_after_an_anchor() -> None:
    harness = make_harness([chat_response(content="a"), chat_response(content="b")])
    harness.compaction_policy = TokenThresholdPolicy(threshold=1)
    harness.summarizer = _Summarizer()
    harness.drive("s1", _message())
    rehydration = harness.journal.read_from_latest_compaction("s1")
    assert rehydration.compaction is not None
    assert compaction_allowed(rehydration.records, rehydration.compaction)


# --------------------------------------------------------------------------- C2


def _answered_then_crashed(*, compact: bool) -> tuple[Harness, str]:
    harness = make_harness(
        [
            chat_response(tool_calls=[execute_call("c1", DANGER)]),
            chat_response(tool_calls=[execute_call("c2", 'tools.call {"name": "read"}')]),
            chat_response(content="done"),
        ]
    )
    harness.add_tool("danger", lambda a, _c: a, approval="required", required_scope="sap:approve")
    harness.add_tool("read", lambda _a, _c: 2, replay="safe")
    if compact:
        harness.compaction_policy = TokenThresholdPolicy(threshold=1)
        harness.summarizer = _Summarizer()
    outcome = harness.drive("s1", _message("go", "m1"))
    assert isinstance(outcome, TurnParked)
    assert outcome.call_id is not None
    return harness, outcome.call_id


@pytest.mark.parametrize("compact", [False, True], ids=["no_anchor", "anchor"])
def test_a_stale_decision_after_a_crash_in_a_later_turn_is_a_noop(*, compact: bool) -> None:
    harness, call_id = _answered_then_crashed(compact=compact)
    live_model = harness.model
    harness.model = _Dying([])
    with pytest.raises(SimulatedCrashError):
        harness.drive("s1", _decision(call_id, approved=True))
    assert harness.call_counts == {"danger": 1}
    assert bool(harness.records_of("s1", CompactionRecord)) is compact
    before = harness.record_types("s1")

    outcome = harness.drive("s1", _decision(call_id, approved=True))

    assert isinstance(outcome, NoOp)
    assert outcome.reason == "stale_approval"
    assert harness.record_types("s1") == before
    assert harness.call_counts == {"danger": 1}
    harness.model = live_model
    harness.compaction_policy = None
    assert isinstance(harness.drive("s1", _message("go", "m1")), TurnDone)
    assert harness.call_counts == {"danger": 1, "read": 1}


def test_a_redelivered_decision_still_recovers_while_its_call_is_unanswered() -> None:
    harness, call_id = _answered_then_crashed(compact=False)
    with pytest.raises(SimulatedCrashError):
        harness.drive(
            "s1", _decision(call_id, approved=True), crash_hook=crash_once("before_step.completed")
        )
    outcome = harness.drive("s1", _decision(call_id, approved=True))
    assert isinstance(outcome, TurnDone)


def test_an_anchor_names_an_approval_only_while_its_call_is_unanswered() -> None:
    harness, call_id = _answered_then_crashed(compact=True)
    harness.model = _Dying([])
    with pytest.raises(SimulatedCrashError):
        harness.drive("s1", _decision(call_id, approved=True))
    anchors = harness.records_of("s1", CompactionRecord)
    assert [a.open_run_approval_call_id for a in anchors] == [None, None]


# --------------------------------------------------------------------------- C3


def _strip_origin(harness: Harness, session_id: str) -> None:
    journal = harness.journal
    assert isinstance(journal, InMemoryJournal)
    for record in journal.raw_records(session_id):
        if isinstance(record, UserMessageRecord):
            record.__dict__["session_id"] = None


def test_a_fork_closes_an_inherited_run_whose_user_message_lacks_session_id() -> None:
    harness, call_id = _parked()
    _strip_origin(harness, "s1")
    harness.journal.fork("s1", harness.journal.read("s1").tail_offset, "f1")
    before = len(harness.records("f1"))
    outcome = harness.drive("f1", _decision(call_id, approved=True))
    assert isinstance(outcome, NoOp)
    assert len(harness.records("f1")) == before
    harness.model = MockModelClient([chat_response(content="fresh")])
    assert isinstance(
        harness.drive("f1", UserMessage(principal=DEFAULT_PRINCIPAL, text="hi")), TurnDone
    )
    assert harness.call_counts == {}
    assert "fork_closed_inherited_run" in [getattr(r, "code", None) for r in harness.records("f1")]
    assert not harness.records_of("f1", StepStarted)


def test_a_run_without_session_id_in_its_own_session_is_not_inherited() -> None:
    harness, call_id = _parked()
    _strip_origin(harness, "s1")
    outcome = harness.drive("s1", _decision(call_id, approved=True))
    assert isinstance(outcome, TurnDone)
    assert harness.call_counts == {"danger": 1}
