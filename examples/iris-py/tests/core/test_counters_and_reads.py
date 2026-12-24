"""Iris ids come from counters, and nothing behind a compaction anchor is read."""

from datetime import datetime
from typing import override

import pytest

from iris.adapters.memory import InMemoryJournal, MockModelClient, chat_response, execute_call
from iris.adapters.monty import MontySandbox
from iris.adapters.postgres.journal import PgJournal
from iris.core.canonical import sanitize_text
from iris.core.errors import ModelCallError
from iris.core.loop import TokenThresholdPolicy
from iris.core.protocols import Journal, ModelResult
from iris.core.types import (
    AppendResult,
    ApprovalDecision,
    AssistantMessage,
    ChatMessage,
    ChatResponse,
    ClientStreamEvent,
    ExecuteResultRecord,
    JournalRead,
    JournalRecord,
    LeaseToken,
    NoOp,
    Pending,
    Rehydration,
    ResumeDelay,
    StepStarted,
    StreamPage,
    ToolParked,
    TurnDone,
    TurnFailed,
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


class _Summarizer:
    def summarize(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        del messages
        return [ChatMessage(role="assistant", content="(summary)")]


class _Counting(Journal):
    """Counts full-log reads and the records rehydration hands over."""

    def __init__(self, inner: Journal) -> None:
        self.inner = inner
        self.full_reads = 0
        self.rehydrated = 0

    @override
    def request_cancel(self, session_id: str, run_id: str) -> None:
        self.inner.request_cancel(session_id, run_id)

    @override
    def cancel_requested(self, session_id: str, run_id: str) -> bool:
        return self.inner.cancel_requested(session_id, run_id)

    @override
    def read(self, session_id: str, from_offset: int = 0) -> JournalRead:
        self.full_reads += 1
        return self.inner.read(session_id, from_offset)

    @override
    def read_from_latest_compaction(self, session_id: str) -> Rehydration:
        loaded = self.inner.read_from_latest_compaction(session_id)
        self.rehydrated += len(loaded.records)
        return loaded

    @override
    def acquire_lease(self, session_id: str, ttl_s: float, now: datetime) -> LeaseToken:
        return self.inner.acquire_lease(session_id, ttl_s, now)

    @override
    def release_lease(self, session_id: str, lease_token: LeaseToken) -> None:
        self.inner.release_lease(session_id, lease_token)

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
        return self.inner.append(
            session_id, expected_offset, lease_token, idempotency_key, records, stream_events
        )

    @override
    def fork(self, source_session_id: str, at_offset: int, new_session_id: str) -> None:
        self.inner.fork(source_session_id, at_offset, new_session_id)

    @override
    def read_stream(self, session_id: str, offset: int, limit: int = 100) -> StreamPage:
        return self.inner.read_stream(session_id, offset, limit)


def _message(text: str = "go", message_id: str | None = None) -> UserMessage:
    return UserMessage(principal=DEFAULT_PRINCIPAL, text=text, message_id=message_id)


def _script(*names: str) -> str:
    return "\n".join(f'tools.call {{"name": "{name}", "args": {{}}}}' for name in names)


def _run(*names: str, call_id: str = "model-id") -> ChatResponse:
    return chat_response(tool_calls=[execute_call(call_id, _script(*names))])


@pytest.mark.parametrize(
    "backend", [pytest.param("memory"), pytest.param("pg", marks=pytest.mark.pg)]
)
def test_an_anchored_session_is_never_read_behind_its_anchor(
    backend: str, request: pytest.FixtureRequest
) -> None:
    harness = make_harness([])
    inner: Journal = InMemoryJournal(clock=harness.clock.now)
    if backend == "pg":
        inner = PgJournal(request.getfixturevalue("connect"), clock=harness.clock.now)
    counting = _Counting(inner)
    harness.journal = counting
    harness.compaction_policy = TokenThresholdPolicy(threshold=1)
    harness.summarizer = _Summarizer()
    harness.add_tool("read", lambda _a, _c: 1, replay="safe")
    harness.add_tool("gated", lambda _a, _c: 1, approval="required")
    steps = [_run("read") for _ in range(5)]
    harness.model = MockModelClient(
        [*steps, chat_response(content="done"), _run("gated"), chat_response(content="done")]
    )
    harness.drive("s", _message())
    parked = harness.drive("s", _message("again"))
    assert isinstance(parked, TurnParked)
    total = len(inner.read("s").records)

    counting.full_reads = counting.rehydrated = 0
    assert isinstance(harness.drive("s", ResumeDelay(wake_id="other")), NoOp)
    decision = ApprovalDecision(
        call_id=parked.call_id or "", approved=True, approver=DEFAULT_PRINCIPAL
    )
    assert isinstance(harness.drive("s", decision), TurnDone)
    assert isinstance(harness.drive("s", decision), NoOp)
    assert isinstance(harness.drive("s", ResumeDelay(wake_id=parked.wake_id)), NoOp)

    assert counting.full_reads == 0
    assert counting.rehydrated < total
    ids = [
        c.id
        for r in inner.read("s").records
        if isinstance(r, AssistantMessage)
        for c in r.tool_calls
    ]
    assert ids == [f"tc{n:07d}" for n in range(6)]


def test_a_crash_after_start_behind_compaction_reuses_no_step_key_or_call_id() -> None:
    harness = make_harness(
        [_run("write"), _run("write"), _run("write"), chat_response(content="done")]
    )
    harness.compaction_policy = TokenThresholdPolicy(threshold=1)
    harness.summarizer = _Summarizer()
    harness.add_tool("write", lambda _a, _c: 1)
    second = crash_once("after_step.started", "run-1.t1.c0")
    with pytest.raises(SimulatedCrashError):
        harness.drive("s", _message(message_id="m"), crash_hook=second)
    assert "compaction" in harness.record_types("s")
    assert isinstance(harness.drive("s", _message(message_id="m")), TurnDone)
    keys = [r.step_key for r in harness.records_of("s", StepStarted)]
    assert keys == ["run-1.t0.c0", "run-1.t1.c0", "run-1.t2.c0"]
    ids = [c.id for r in harness.records_of("s", AssistantMessage) for c in r.tool_calls]
    assert ids == ["tc0000000", "tc0000001", "tc0000002"]


def test_a_step_number_consumed_before_a_crash_is_never_given_to_another_call() -> None:
    harness = make_harness(
        [
            chat_response(
                tool_calls=[
                    execute_call("a", _script("nope", "write")),
                    execute_call("b", _script("write")),
                ]
            ),
            chat_response(content="done"),
        ]
    )
    harness.add_tool("write", lambda _a, _c: 1)
    with pytest.raises(SimulatedCrashError):
        harness.drive("s", _message(message_id="m"), crash_hook=crash_once("after_step.started"))
    assert isinstance(harness.drive("s", _message(message_id="m")), TurnDone)
    keys = [r.step_key for r in harness.records_of("s", StepStarted)]
    assert keys == ["run-1.t0.c1", "run-1.t0.c2"]


class _OldWriter(InMemoryJournal):
    """Writes execute results without the optional step counter."""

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
        stripped = [
            r.model_copy(update={"next_step_index": None})
            if isinstance(r, ExecuteResultRecord)
            else r
            for r in records
        ]
        return super().append(
            session_id, expected_offset, lease_token, idempotency_key, stripped, stream_events
        )


def test_records_without_a_step_counter_still_number_from_the_step_records() -> None:
    harness = make_harness(
        [
            chat_response(
                tool_calls=[
                    execute_call("a", _script("write")),
                    execute_call("b", _script("write")),
                ]
            ),
            chat_response(content="done"),
        ]
    )
    harness.journal = _OldWriter(clock=harness.clock.now)
    harness.add_tool("write", lambda _a, _c: 1)
    assert isinstance(harness.drive("s", _message()), TurnDone)
    keys = [r.step_key for r in harness.records_of("s", StepStarted)]
    assert keys == ["run-1.t0.c0", "run-1.t0.c1"]


def test_every_unsafe_character_has_one_replacement() -> None:
    assert sanitize_text("a\x00b") == "a\ufffdb"
    assert sanitize_text("\ud800\ud800x\udc00") == "\ufffd\ufffdx\ufffd"
    assert sanitize_text("\ud83d\ude00") == "\U0001f600"


def test_sanitized_text_from_every_source_is_marked() -> None:
    harness = make_harness(
        [_run("gated", "note"), chat_response(content="done")],
    )
    harness.add_tool("gated", lambda _a, _c: {"v": "a\x00"}, approval="required")
    harness.add_tool("note", lambda _a, _c: Pending(wake_at="2026-12-23T01:00:00Z", note="n\x00"))
    parked = harness.drive("s", _message())
    assert isinstance(parked, TurnParked)
    harness.drive(
        "s",
        ApprovalDecision(
            call_id=parked.call_id or "",
            approved=True,
            approver=DEFAULT_PRINCIPAL,
            reason="r\x00",
        ),
    )
    marked = {r.type: r for r in harness.records("s") if getattr(r, "sanitized", False)}
    assert set(marked) == {"approval.decided", "step.completed", "step.pending"}
    assert all(getattr(r, "raw_sha256", None) for r in marked.values())


def test_a_raw_model_reply_or_error_that_was_changed_is_marked() -> None:
    clean = chat_response(content="a\x00")
    raw = ModelResult(raw_request={}, raw_response={"text": "a\x00"}, response=clean, events=[])
    harness = make_harness([raw, ModelCallError("bad\x00", retryable=False)])
    harness.drive("s", _message())
    assert isinstance(harness.drive("s", _message("again")), TurnFailed)
    marked = [r for r in harness.records("s") if getattr(r, "sanitized", False)]
    assert [r.type for r in marked] == ["llm.response", "turn.failed"]


def test_monty_resumes_two_approvals_from_snapshots_keeping_earlier_output() -> None:
    code = (
        "from tools import call\n"
        "print('one')\n"
        "a = call('read', {})\n"
        "b = call('gated', {})\n"
        "print('two')\n"
        "c = call('gated', {})\n"
        "print('three')\n"
        "[a, b, c]"
    )
    harness: Harness = make_harness(
        [chat_response(tool_calls=[execute_call("x", code)]), chat_response(content="done")],
        sandbox=MontySandbox(),
    )
    harness.add_tool("read", lambda _a, _c: 1, replay="safe")
    harness.add_tool("gated", lambda _a, _c: 2, approval="required")
    outcome = harness.drive("s", _message())
    for _ in range(2):
        assert isinstance(outcome, TurnParked)
        assert harness.records_of("s", ToolParked)[-1].state_blob
        outcome = harness.drive(
            "s",
            ApprovalDecision(
                call_id=outcome.call_id or "", approved=True, approver=DEFAULT_PRINCIPAL
            ),
        )
    assert isinstance(outcome, TurnDone)
    assert harness.call_counts == {"read": 1, "gated": 2}
    result = harness.records_of("s", ExecuteResultRecord)[0]
    assert result.status == "ok", result.content
    assert "one\\ntwo\\nthree" in result.content
