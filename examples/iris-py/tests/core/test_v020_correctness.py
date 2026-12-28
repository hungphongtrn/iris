"""Release 0.2.0 correctness fixes: LLM turn counting, lease padding and deadline propagation,
fork close, ToolPolicy validation, journal integrity and the approver tenant check."""

from contextlib import AbstractContextManager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any, override

import httpx
import pytest
from pydantic import ValidationError

from iris.adapters.memory import (
    FakeSandbox,
    FixedClock,
    InMemoryJournal,
    MockModelClient,
    chat_response,
    execute_call,
)
from iris.adapters.monty import MontySandbox
from iris.adapters.monty.sandbox import DEFAULT_MAX_DURATION_MS, _resolve_deadline
from iris.adapters.openrouter import OpenRouterClient
from iris.core.errors import (
    IdempotentReplayError,
    JournalIntegrityError,
    LeaseError,
    ModelCallError,
)
from iris.core.loop import DEFAULT_LEASE_PADDING_S, TokenThresholdPolicy, drive
from iris.core.protocols import ModelResult
from iris.core.types import (
    ApprovalDecided,
    ApprovalDecision,
    Cancel,
    ChatMessage,
    ChatRequest,
    CompactionRecord,
    ExecBudget,
    ExecLimits,
    Input,
    InputRejected,
    LlmRequest,
    NoOp,
    Principal,
    ResumeDelay,
    SandboxContext,
    ToolPolicy,
    ToolSpec,
    TurnDone,
    TurnFailed,
    TurnParked,
    UserMessage,
    format_timestamp,
)
from tests.support import DEFAULT_PRINCIPAL, Harness, make_harness

OTHER_TENANT = Principal(tenant_id="tenant-2", actor_id="a", scopes=["sap:approve"])
CALL = 'tools.call {"name": "echo", "args": {}}'
DANGER = 'tools.call {"name": "danger", "args": {}}'


def _user(text: str = "go", message_id: str | None = None) -> UserMessage:
    return UserMessage(principal=DEFAULT_PRINCIPAL, text=text, message_id=message_id)


def _echo(args: dict[str, Any], _ctx: object) -> dict[str, Any]:
    return {"echo": args}


# --------------------------------------------------------------------------- T1


def test_retries_of_one_turn_do_not_consume_max_llm_turns() -> None:
    harness = make_harness(
        [
            ModelCallError("503", retryable=True),
            ModelCallError("503", retryable=True),
            chat_response(tool_calls=[execute_call("c1", CALL)]),
            chat_response(content="final"),
        ],
        budget=ExecBudget(max_llm_turns=2),
    )
    harness.add_tool("echo", _echo, replay="safe")
    outcome = harness.drive("s1", _user())
    assert isinstance(outcome, TurnDone)
    assert outcome.stop_reason == "assistant"
    assert len(harness.records_of("s1", LlmRequest)) == 4


def test_the_turn_budget_still_stops_after_max_llm_turns_responses() -> None:
    harness = make_harness(
        [
            ModelCallError("503", retryable=True),
            chat_response(tool_calls=[execute_call("c1", CALL)]),
            chat_response(content="never"),
        ],
        budget=ExecBudget(max_llm_turns=1),
    )
    harness.add_tool("echo", _echo, replay="safe")
    outcome = harness.drive("s1", _user())
    assert isinstance(outcome, TurnDone)
    assert outcome.stop_reason == "budget_exhausted"


class _Summarizer:
    def summarize(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        del messages
        return [ChatMessage(role="assistant", content="(summary)")]


def test_the_compaction_checkpoint_counts_turns_not_requests() -> None:
    harness = make_harness(
        [
            ModelCallError("503", retryable=True),
            chat_response(tool_calls=[execute_call("c1", CALL)]),
            chat_response(content="final"),
        ],
        budget=ExecBudget(max_llm_turns=2),
    )
    harness.compaction_policy = TokenThresholdPolicy(threshold=1)
    harness.summarizer = _Summarizer()
    harness.add_tool("echo", _echo, replay="safe")
    outcome = harness.drive("s1", _user())
    assert isinstance(outcome, TurnDone)
    assert outcome.stop_reason == "assistant"
    anchors = harness.records_of("s1", CompactionRecord)
    assert anchors
    records = harness.records("s1")
    for anchor in anchors:
        responses = [
            r
            for r in records
            if r.type == "llm.response" and (r.offset or 0) < (anchor.offset or 0)
        ]
        assert anchor.run_counters is not None
        assert anchor.run_counters.llm_turns == len(responses)


def test_a_failed_turn_keeps_its_codes_by_how_the_attempts_ended() -> None:
    errors = make_harness(
        [ModelCallError("503", retryable=True)] * 3, budget=ExecBudget(restart_limit=3)
    )
    failed = errors.drive("s1", _user())
    assert isinstance(failed, TurnFailed)
    assert failed.code == "llm_error"


# --------------------------------------------------------------------------- T2


class _DeadlineModel:
    """A client that declares `deadline_at` and records what the loop hands it."""

    def __init__(self) -> None:
        self.inner = MockModelClient([chat_response(content="ok")])
        self.deadlines: list[datetime | None] = []

    def complete(self, request: ChatRequest, deadline_at: datetime | None = None) -> ModelResult:
        self.deadlines.append(deadline_at)
        return self.inner.complete(request)


class _RecordingSandbox(FakeSandbox):
    """Keeps the context of every opened session."""

    contexts: list[SandboxContext]

    def __init__(self) -> None:
        super().__init__()
        self.contexts = []

    @override
    def open(self, context: SandboxContext) -> AbstractContextManager[Any]:
        self.contexts.append(context)
        return super().open(context)


def _deadline(harness: Harness, seconds: float = 10.0) -> datetime:
    return harness.clock.now() + timedelta(seconds=seconds)


def _lease_held_after(padding_s: float | None, wait_s: float) -> bool:
    """Whether the session lease is still held `wait_s` after the drive started."""
    harness = make_harness([chat_response(tool_calls=[execute_call("c1", CALL)])])
    harness.deadline_at = _deadline(harness)
    held: list[bool] = []

    def probe(_args: dict[str, Any], _ctx: object) -> dict[str, Any]:
        harness.advance(wait_s)
        try:
            harness.journal.acquire_lease("s1", 1.0, harness.clock.now())
        except LeaseError:
            held.append(True)
        else:
            held.append(False)
        return {}

    harness.add_tool("echo", probe, replay="safe")
    deps = harness.deps()
    if padding_s is not None:
        deps = replace(deps, lease_padding_s=padding_s)
    drive("s1", _user(), deps, harness.budget, harness.deadline_at)
    return held[0]


def test_the_lease_padding_defaults_to_five_seconds_and_is_configurable() -> None:
    assert DEFAULT_LEASE_PADDING_S == 5.0
    assert _lease_held_after(None, 14.0)
    assert not _lease_held_after(None, 16.0)
    assert not _lease_held_after(1.0, 12.0)
    assert _lease_held_after(30.0, 20.0)


def test_the_deadline_reaches_tools_sandboxes_and_deadline_aware_models() -> None:
    sandbox = _RecordingSandbox()
    model = _DeadlineModel()
    harness = make_harness([], sandbox=sandbox)
    harness.deadline_at = _deadline(harness)
    outcome = drive(
        "s1",
        _user(),
        replace(harness.deps(), model=model),
        harness.budget,
        harness.deadline_at,
    )
    assert isinstance(outcome, TurnDone)
    assert model.deadlines == [harness.deadline_at]

    seen: list[datetime | None] = []
    harness = make_harness([chat_response(tool_calls=[execute_call("c1", CALL)])], sandbox=sandbox)
    harness.deadline_at = _deadline(harness)
    harness.add_tool("echo", lambda _a, ctx: seen.append(ctx.deadline_at) or {}, replay="safe")
    harness.drive("s2", _user())
    assert seen == [harness.deadline_at]
    assert sandbox.contexts[-1].deadline_at == format_timestamp(harness.deadline_at)


def test_a_model_without_a_deadline_parameter_is_still_called() -> None:
    harness = make_harness([chat_response(content="ok")])
    harness.deadline_at = _deadline(harness)
    assert isinstance(harness.drive("s1", _user()), TurnDone)


def test_without_a_deadline_the_model_is_called_without_one() -> None:
    sandbox = _RecordingSandbox()
    model = _DeadlineModel()
    harness = make_harness([], sandbox=sandbox)
    drive("s1", _user(), replace(harness.deps(), model=model), harness.budget, None)
    assert model.deadlines == [None]


def _openrouter(status: int, calls: list[httpx.Request], now: datetime) -> OpenRouterClient:
    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(status, json={"error": {"message": "busy"}})

    return OpenRouterClient(
        httpx.Client(transport=httpx.MockTransport(respond)),
        api_key="k",
        retry_base_delay_s=10.0,
        now=lambda: now,
    )


def _request() -> ChatRequest:
    return ChatRequest(model="m", messages=[ChatMessage(role="user", content="hi")])


def test_openrouter_does_not_sleep_past_the_deadline() -> None:
    clock = FixedClock(datetime(2026, 12, 23, tzinfo=UTC))
    calls: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(503, json={"error": {"message": "busy"}})

    client = OpenRouterClient(
        httpx.Client(transport=httpx.MockTransport(respond)),
        api_key="k",
        retry_base_delay_s=10.0,
        sleep=clock.advance,
        now=clock.now,
    )
    deadline = clock.now() + timedelta(seconds=3)
    with pytest.raises(ModelCallError) as caught:
        client.complete(_request(), deadline_at=deadline)
    assert caught.value.retryable
    assert len(calls) == 1
    assert clock.now() == deadline


def test_openrouter_does_not_call_after_the_deadline_and_bounds_the_wait() -> None:
    now = datetime(2026, 12, 23, tzinfo=UTC)
    calls: list[httpx.Request] = []
    client = _openrouter(200, calls, now)
    with pytest.raises(ModelCallError):
        client.complete(_request(), deadline_at=now)
    assert calls == []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"choices": []})

    bounded = OpenRouterClient(
        httpx.Client(transport=httpx.MockTransport(respond), timeout=60.0),
        api_key="k",
        now=lambda: now,
    )
    bounded.complete(_request(), deadline_at=now + timedelta(seconds=7))
    assert calls[0].extensions["timeout"]["read"] == 7.0
    assert calls[0].extensions["timeout"]["connect"] == 7.0


def test_monty_caps_its_wall_time_at_the_time_left() -> None:
    now = datetime(2026, 12, 23, tzinfo=UTC)

    def capped(deadline: datetime | None, limit_ms: int | None = None) -> int | None:
        limits = ExecLimits(max_duration_ms=limit_ms)
        context = SandboxContext(
            session_id="s",
            limits=limits,
            deadline_at=None if deadline is None else format_timestamp(deadline),
        )
        return _resolve_deadline(context, lambda: now).limits.max_duration_ms

    assert capped(None) is None
    assert capped(now + timedelta(seconds=2)) == 2000
    assert capped(now + timedelta(seconds=60)) == DEFAULT_MAX_DURATION_MS
    assert capped(now + timedelta(seconds=60), 1000) == 1000
    assert capped(now - timedelta(seconds=5)) == 1
    session = MontySandbox(now=lambda: now).open(
        SandboxContext(session_id="s", deadline_at=format_timestamp(now + timedelta(seconds=2)))
    )
    assert session is not None


# --------------------------------------------------------------------------- T3


def _parked_fork() -> tuple[Harness, str, str, str]:
    """A parent parked on an approval, forked as f1: (harness, call_id, wake_id, message_id)."""
    harness = make_harness([chat_response(tool_calls=[execute_call("c1", DANGER)])])
    harness.add_tool("danger", lambda a, _c: a, approval="required", required_scope="sap:approve")
    parked = harness.drive("s1", _user(message_id="m1"))
    assert isinstance(parked, TurnParked)
    assert parked.call_id is not None
    harness.journal.fork("s1", harness.journal.read("s1").tail_offset, "f1")
    return harness, parked.call_id, parked.wake_id, "m1"


def test_a_fork_acts_on_no_inherited_wait_and_writes_nothing() -> None:
    harness, call_id, wake_id, message_id = _parked_fork()
    before = harness.journal.read("f1").tail_offset
    stream_before = len(harness.stream("f1"))
    inputs: list[tuple[Input, str]] = [
        (ResumeDelay(wake_id=wake_id), "stale_wake"),
        (
            ApprovalDecision(call_id=call_id, approved=True, approver=DEFAULT_PRINCIPAL),
            "stale_approval",
        ),
        (ApprovalDecision(call_id=call_id, approved=True, approver=OTHER_TENANT), "stale_approval"),
        (Cancel(principal=DEFAULT_PRINCIPAL), "idle"),
        (_user(message_id=message_id), "duplicate_message"),
    ]
    for given, reason in inputs:
        outcome = harness.drive("f1", given)
        assert isinstance(outcome, NoOp)
        assert outcome.reason == reason
        assert outcome.park_reason is None
        assert outcome.wake_id is None
        assert harness.journal.read("f1").tail_offset == before
        assert len(harness.stream("f1")) == stream_before
    assert harness.call_counts == {}


def test_only_a_new_user_message_closes_the_inherited_run() -> None:
    harness, _call_id, _wake_id, _message_id = _parked_fork()
    harness.model = MockModelClient([chat_response(content="fresh")])
    outcome = harness.drive("f1", _user("again", message_id="m2"))
    assert isinstance(outcome, TurnDone)
    codes = [getattr(r, "code", None) for r in harness.records("f1")]
    assert "fork_closed_inherited_run" in codes
    types = harness.record_types("f1")
    assert types.index("turn.failed") < max(i for i, t in enumerate(types) if t == "user.message")
    assert harness.call_counts == {}


# --------------------------------------------------------------------------- T4


def test_a_scope_without_approval_is_not_a_valid_policy() -> None:
    with pytest.raises(ValidationError, match="required_scope"):
        ToolPolicy(approval="none", required_scope="sap:approve")
    with pytest.raises(ValidationError, match="required_scope"):
        ToolPolicy.model_validate({"required_scope": "sap:approve"})
    with pytest.raises(ValidationError, match="required_scope"):
        ToolSpec(name="t", policy=ToolPolicy.model_construct(approval="none", required_scope="s"))
    assert (
        ToolPolicy(approval="required", required_scope="sap:approve").required_scope
        == "sap:approve"
    )
    assert ToolPolicy(approval="required").required_scope is None
    assert ToolPolicy().required_scope is None


def test_registering_a_tool_with_a_scope_but_no_approval_fails() -> None:
    harness = make_harness([])
    with pytest.raises(ValidationError, match="required_scope"):
        harness.add_tool("t", _echo, required_scope="sap:approve")


# --------------------------------------------------------------------------- T5


class _ConflictingJournal(InMemoryJournal):
    """Answers every append as a key reused with a different payload."""

    @override
    def append(self, session_id: str, *args: Any, **kwargs: Any) -> Any:
        raise IdempotentReplayError(session_id, "lease-token-123")


def test_a_conflicting_replay_is_an_integrity_error_not_a_busy_session() -> None:
    clock = FixedClock(datetime(2026, 12, 23, tzinfo=UTC))
    journal = _ConflictingJournal(clock=clock.now)
    harness = make_harness([chat_response(content="x")], journal=journal)
    with pytest.raises(JournalIntegrityError) as caught:
        harness.drive("s1", _user())
    assert caught.value.code == "journal_integrity"
    assert "lease-token-123" not in str(caught.value)
    harness.journal.acquire_lease("s1", 1.0, harness.clock.now())


# --------------------------------------------------------------------------- T6


def _parked_approval(scope: str | None = "sap:approve") -> tuple[Harness, str]:
    harness = make_harness(
        [chat_response(tool_calls=[execute_call("c1", DANGER)]), chat_response(content="done")]
    )
    harness.add_tool("danger", lambda a, _c: a, approval="required", required_scope=scope)
    parked = harness.drive("s1", _user())
    assert isinstance(parked, TurnParked)
    assert parked.call_id is not None
    return harness, parked.call_id


def _decision(call_id: str, approver: Principal) -> ApprovalDecision:
    return ApprovalDecision(call_id=call_id, approved=True, approver=approver)


@pytest.mark.parametrize("scope", ["sap:approve", None])
def test_an_approver_of_another_tenant_is_rejected_like_a_missing_scope(scope: str | None) -> None:
    harness, call_id = _parked_approval(scope)
    before = harness.journal.read("s1").tail_offset
    outcome = harness.drive("s1", _decision(call_id, OTHER_TENANT))
    assert isinstance(outcome, InputRejected)
    assert (outcome.code, outcome.error) == ("forbidden", "tenant_mismatch")
    assert harness.journal.read("s1").tail_offset == before
    assert harness.call_counts == {}
    assert isinstance(harness.drive("s1", _decision(call_id, DEFAULT_PRINCIPAL)), TurnDone)
    assert harness.call_counts == {"danger": 1}


def test_a_missing_scope_is_still_reported_as_a_missing_scope() -> None:
    harness, call_id = _parked_approval()
    scopeless = Principal(tenant_id="tenant-1", actor_id="a", scopes=[])
    outcome = harness.drive("s1", _decision(call_id, scopeless))
    assert isinstance(outcome, InputRejected)
    assert outcome.error == "approver lacks required scope"


def test_cross_tenant_approval_is_an_explicit_opt_in() -> None:
    harness, call_id = _parked_approval()
    deps = replace(harness.deps(), allow_cross_tenant_approval=True)
    outcome = drive("s1", _decision(call_id, OTHER_TENANT), deps, harness.budget, None)
    assert isinstance(outcome, TurnDone)
    assert harness.call_counts == {"danger": 1}
    decided = harness.records_of("s1", ApprovalDecided)
    assert decided[0].approver == OTHER_TENANT
