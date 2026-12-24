"""Invariant checker tests: one clean session plus one corruption per check."""

from datetime import UTC, datetime
from typing import override

from bench.invariants import check_session, validate_messages
from iris.adapters.memory import InMemoryJournal
from iris.core.canonical import sha256_hex
from iris.core.types import (
    ApprovalRequestedEvent,
    AssistantMessage,
    ChatMessage,
    ClientStreamEvent,
    CompactionRecord,
    FunctionCall,
    JournalRead,
    JournalRecord,
    LlmRequest,
    LlmResponse,
    Manifest,
    Principal,
    SessionCreated,
    StepCompleted,
    StepPending,
    StepStarted,
    StreamPage,
    TextDelta,
    ToolCall,
    ToolParked,
    TurnDoneEvent,
    TurnDoneRecord,
    TurnParkedRecord,
    UserMessageRecord,
    WakeConsumed,
)

PRINCIPAL = Principal(tenant_id="t", actor_id="a")
NOW = datetime(2026, 1, 1, tzinfo=UTC)
_SENT = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello"}]


def _base_records() -> list[JournalRecord]:
    return [
        SessionCreated(session_id="s1", system_prompt="sys", manifest=Manifest()),
        UserMessageRecord(principal=PRINCIPAL, text="hello", run_id="run-1"),
        LlmRequest(
            generation_id="g1",
            request={},
            message_count=2,
            messages_sha256=sha256_hex(_SENT),
            turn=0,
            run_id="run-1",
        ),
        LlmResponse(generation_id="g1", response={"choices": []}, run_id="run-1"),
        AssistantMessage(generation_id="g1", text="hi", run_id="run-1"),
        TurnDoneRecord(stop_reason="assistant", run_id="run-1"),
    ]


def _base_events() -> list[ClientStreamEvent]:
    return [
        TextDelta(generation_id="g1", delta="hi"),
        TurnDoneEvent(stop_reason="assistant"),
    ]


def _append(
    journal: InMemoryJournal,
    records: list[JournalRecord],
    events: list[ClientStreamEvent] | None = None,
) -> None:
    token = journal.acquire_lease("s1", 60.0, NOW)
    tail = journal.read("s1").tail_offset
    journal.append("s1", tail, token, f"k{tail}", records, events)
    journal.release_lease("s1", token)


def _journal() -> InMemoryJournal:
    return InMemoryJournal(clock=lambda: NOW)


def _checks(journal: InMemoryJournal, *, unsafe_tools: frozenset[str] = frozenset()) -> set[str]:
    return {
        violation.check for violation in check_session(journal, "s1", unsafe_tools=unsafe_tools)
    }


def test_clean_session_has_no_violations() -> None:
    journal = _journal()
    _append(journal, _base_records(), _base_events())
    assert _checks(journal) == set()


def test_stream_projection_mismatch_detected() -> None:
    journal = _journal()
    _append(journal, _base_records())
    assert "stream" in _checks(journal)


def test_duplicate_terminal_step_detected() -> None:
    journal = _journal()
    records = [
        *_base_records(),
        StepCompleted(step_key="run-1.t0.c0"),
        StepCompleted(step_key="run-1.t0.c0"),
    ]
    _append(journal, records, _base_events())
    assert "steps" in _checks(journal)


def test_duplicate_unsafe_dispatch_detected() -> None:
    journal = _journal()
    records = [
        *_base_records(),
        StepStarted(step_key="run-1.t0.c0", tool="danger", args_hash="h"),
        StepStarted(step_key="run-1.t0.c0", tool="danger", args_hash="h"),
    ]
    _append(journal, records, _base_events())
    assert "steps" in _checks(journal, unsafe_tools=frozenset({"danger"}))


def test_unresolved_park_detected() -> None:
    journal = _journal()
    records = [
        *_base_records(),
        ToolParked(
            call_id="c1",
            step_key="run-1.t0.c0",
            tool="danger",
            args={},
            wake_id="w1",
        ),
        TurnParkedRecord(reason="approval", wake_id="w1", call_id="c1"),
        TurnDoneRecord(stop_reason="cancelled"),
    ]
    _append(journal, records, _base_events())
    assert "parked" in _checks(journal)


def test_request_that_does_not_match_its_hash_is_detected() -> None:
    journal = _journal()
    records = [
        *_base_records(),
        LlmRequest(
            generation_id="g2",
            request={},
            message_count=2,
            messages_sha256="0" * 64,
            turn=0,
            run_id="run-1",
        ),
    ]
    _append(journal, records, _base_events())
    assert "wire" in _checks(journal)


def test_private_field_in_stream_detected() -> None:
    journal = _journal()
    _append(journal, _base_records(), _base_events())
    _append(
        journal,
        [],
        [
            ApprovalRequestedEvent(
                call_id="c1",
                step_key="run-1.t0.c0",
                tool="danger",
                args={"state_blob": "secret"},
            )
        ],
    )
    assert "private" in _checks(journal)


def test_state_blob_leak_detected() -> None:
    journal = _journal()
    records = [
        *_base_records(),
        ToolParked(
            call_id="c1",
            step_key="run-1.t0.c0",
            tool="danger",
            args={},
            state_blob="c2VjcmV0",
            wake_id="w1",
        ),
    ]
    _append(journal, records, _base_events())
    _append(journal, [], [TextDelta(generation_id="g9", delta="c2VjcmV0")])
    assert "private" in _checks(journal)


class GappedJournal(InMemoryJournal):
    """Journal whose stored offsets are corrupted (gap after the first record)."""

    @override
    def read(self, session_id: str, from_offset: int = 0) -> JournalRead:
        page = super().read(session_id, from_offset)
        records = list(page.records)
        if len(records) > 1:
            records[1] = records[1].model_copy(update={"offset": 99})
        return page.model_copy(update={"records": records})

    @override
    def read_stream(self, session_id: str, offset: int, limit: int = 100) -> StreamPage:
        page = super().read_stream(session_id, offset, limit)
        events = list(page.events)
        if len(events) > 1:
            events[1] = events[1].model_copy(update={"offset": 99})
        return page.model_copy(update={"events": events})


def test_offset_gap_detected() -> None:
    journal = GappedJournal(clock=lambda: NOW)
    _append(journal, _base_records(), _base_events())
    assert "offsets" in _checks(journal)


def _pending_retry(*between: JournalRecord) -> list[JournalRecord]:
    return [
        *_base_records(),
        StepStarted(step_key="run-1.t0.c0", tool="danger", args_hash="h", attempt=1),
        StepPending(
            step_key="run-1.t0.c0",
            tool="danger",
            wake_at="2026-01-01T00:05:00Z",
            attempt=1,
        ),
        *between,
        StepStarted(step_key="run-1.t0.c0", tool="danger", args_hash="h", attempt=2),
        StepCompleted(step_key="run-1.t0.c0"),
    ]


def test_pending_retry_is_not_unsafe_double_dispatch() -> None:
    journal = _journal()
    records = _pending_retry(WakeConsumed(wake_id="w1", reason="delay"))
    _append(journal, records, _base_events())
    assert "steps" not in _checks(journal, unsafe_tools=frozenset({"danger"}))


def test_retry_without_a_delay_wake_is_double_dispatch() -> None:
    journal = _journal()
    _append(journal, _pending_retry(), _base_events())
    assert "steps" in _checks(journal, unsafe_tools=frozenset({"danger"}))


def test_compaction_summary_system_message_allowed_after_system_prompt() -> None:
    summary = ChatMessage(role="system", content="summary of earlier turns")
    messages = [
        ChatMessage(role="system", content="frozen prompt"),
        summary,
        ChatMessage(role="user", content="hi"),
    ]
    assert validate_messages(messages, [summary]) == []
    assert validate_messages(messages) != []
    assert validate_messages([*messages, summary], [summary]) != []
    other = ChatMessage(role="system", content="not the summary")
    assert validate_messages([messages[0], other], [summary]) != []


def test_compacted_session_final_projection_is_wire_valid() -> None:
    journal = _journal()
    compaction = CompactionRecord(
        compacted_up_to_offset=5,
        summary_messages=[ChatMessage(role="system", content="summary")],
        manifest_snapshot=Manifest(),
    )
    _append(journal, [*_base_records(), compaction], _base_events())
    assert "wire" not in _checks(journal)


def test_validate_messages_wire_rules() -> None:
    valid = [
        ChatMessage(role="system", content="sys"),
        ChatMessage(role="user", content="hi"),
        ChatMessage(
            role="assistant",
            tool_calls=[ToolCall(id="c1", function=FunctionCall(name="execute", arguments="{}"))],
        ),
        ChatMessage(role="tool", tool_call_id="c1", content="{}"),
        ChatMessage(role="assistant", content="done"),
    ]
    assert validate_messages(valid) == []
    invalid = [
        ChatMessage(role="user", content="hi"),
        ChatMessage(role="system", content="too late"),
        ChatMessage(role="assistant", content=""),
        ChatMessage(role="tool", tool_call_id="nope", content=""),
    ]
    errors = validate_messages(invalid)
    assert len(errors) >= 3
