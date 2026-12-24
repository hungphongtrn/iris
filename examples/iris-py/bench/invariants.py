"""Post-run invariant checker over a session's journal and client stream outbox.

Checks (per session):
  * journal and stream offsets are contiguous and monotonic from 0;
  * no step_key has two terminal records and unsafe tools are never dispatched twice;
  * every parked approval is decided/superseded or still parked at the tail;
  * the client stream equals the outbox projection implied by the journal;
  * every journaled LLM request and the final projection are wire-valid;
  * client stream events never carry private fields (raw wire, state_blob, principal,
    or tool args outside the intentional approval.requested payload).

Returns a list of violations; an empty list means the run is clean.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from iris.core.canonical import sha256_hex
from iris.core.projection import project_to_messages, reconstruct_request_messages
from iris.core.types import (
    ApprovalDecided,
    ApprovalRequestedEvent,
    ApprovalSuperseded,
    AssistantMessage,
    ChatMessage,
    CompactionRecord,
    GenerationAborted,
    LlmRequest,
    SessionCreated,
    StepCompleted,
    StepPending,
    StepStarted,
    StepUnconfirmed,
    TextDelta,
    ToolCompletedEvent,
    ToolParked,
    ToolParkedEvent,
    ToolStartedEvent,
    TurnDoneEvent,
    TurnDoneRecord,
    TurnFailedEvent,
    TurnFailedRecord,
    TurnParkedEvent,
    TurnParkedRecord,
    TurnPaused,
    UserMessageRecord,
    WakeConsumed,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from iris.core.protocols import Journal
    from iris.core.types import ClientStreamEvent, JournalRecord

STREAM_READ_LIMIT = 1_000_000
"""Page size used when draining the outbox stream."""

TERMINAL_AFTER_PARK = (TurnDoneRecord, TurnFailedRecord, UserMessageRecord)
"""Records that end a park without a decision (they must be preceded by a fence record)."""

FORBIDDEN_STREAM_KEYS = frozenset(
    {"state_blob", "principal", "raw_request", "raw_response", "request", "response", "lease_token"}
)
"""Keys that must never appear in a client stream event (any depth)."""

CONDITIONAL_STREAM_KEYS = frozenset({"args"})
"""Keys allowed only on the approval.requested event (client-renderable payload)."""


@dataclass(frozen=True, slots=True)
class Violation:
    """One invariant failure."""

    session_id: str
    check: str
    detail: str

    def render(self) -> str:
        """Return a single-line human-readable form.

        Returns:
            Formatted violation.
        """
        return f"[{self.check}] {self.session_id}: {self.detail}"


def _empty(text: str | None) -> bool:
    """True when a wire content field is absent or empty."""
    return text is None or text == ""


@dataclass(slots=True)
class _WireState:
    """Accumulated wire-validation state for one message list."""

    summary: Sequence[ChatMessage] = ()
    errors: list[str] = field(default_factory=list)
    pending: list[str] = field(default_factory=list)

    def system(self, index: int, message: ChatMessage) -> None:
        """Validate a system message: first, or part of the compaction summary."""
        in_summary = 0 < index <= len(self.summary) and message == self.summary[index - 1]
        if index != 0 and not in_summary:
            self.errors.append(f"message {index}: system message is not first")
        if self.pending:
            self.errors.append(f"message {index}: system message while tool results pending")
        if _empty(message.content):
            self.errors.append(f"message {index}: empty system content")

    def tool(self, index: int, message: ChatMessage) -> None:
        """Validate a tool result message against pending assistant calls."""
        if not self.pending:
            self.errors.append(f"message {index}: orphan tool message")
        elif message.tool_call_id not in self.pending:
            self.errors.append(
                f"message {index}: tool_call_id {message.tool_call_id!r} does not match"
                " a pending assistant call"
            )
        else:
            self.pending.remove(message.tool_call_id)
        if _empty(message.content):
            self.errors.append(f"message {index}: empty tool content")

    def conversation(self, index: int, message: ChatMessage) -> None:
        """Validate a user or assistant message."""
        if self.pending:
            self.errors.append(
                f"message {index}: {message.role} message while tool results pending {self.pending}"
            )
        if message.role == "user":
            if _empty(message.content):
                self.errors.append(f"message {index}: empty user content")
        else:
            self._assistant(index, message)

    def _assistant(self, index: int, message: ChatMessage) -> None:
        """Validate an assistant message and open its pending tool calls."""
        calls = message.tool_calls or []
        if _empty(message.content) and not calls:
            self.errors.append(f"message {index}: assistant has neither content nor tool calls")
        ids = [call.id for call in calls]
        if any(not call_id for call_id in ids):
            self.errors.append(f"message {index}: assistant tool call with empty id")
        if len(set(ids)) != len(ids):
            self.errors.append(f"message {index}: duplicate tool call ids {ids}")
        self.pending = list(ids)


def validate_messages(
    messages: list[ChatMessage], summary: Sequence[ChatMessage] = ()
) -> list[str]:
    """Strictly validate a projected chat message list against the wire rules.

    Rules: the system message is only allowed first, except for the compaction
    summary messages that SPEC 5.9 places right after it; user/tool/system content
    is non-empty; an assistant message has content or tool calls; tool_call ids are
    unique and each is answered by exactly one immediately following tool message;
    no orphan tool messages and no new message while tool results are pending.

    Args:
        messages: Projected messages.
        summary: Summary messages of the compaction anchor in effect, if any.

    Returns:
        Error strings (empty when valid).
    """
    state = _WireState(summary=summary)
    for index, message in enumerate(messages):
        if message.role == "system":
            state.system(index, message)
        elif message.role == "tool":
            state.tool(index, message)
        else:
            state.conversation(index, message)
    if state.pending:
        state.errors.append(f"unanswered tool calls at end: {state.pending}")
    return state.errors


def _drain_stream(journal: Journal, session_id: str) -> list[ClientStreamEvent]:
    """Read every outbox event for one session."""
    events: list[ClientStreamEvent] = []
    offset = 0
    for _ in range(10_000):
        page = journal.read_stream(session_id, offset, STREAM_READ_LIMIT)
        events.extend(page.events)
        if page.up_to_date or page.next_offset <= offset:
            return events
        offset = page.next_offset
    return events


def _expected_stream(records: list[JournalRecord]) -> list[tuple[str, str, str]]:
    """Project journal records into the expected client stream event sequence."""
    expected: list[tuple[str, str, str]] = []
    for record in records:
        if isinstance(record, AssistantMessage) and record.text:
            expected.append(("text.delta", record.generation_id or "", record.text))
        elif isinstance(record, StepStarted):
            expected.append(("tool.started", record.step_key, ""))
        elif isinstance(record, (StepCompleted, StepUnconfirmed)):
            expected.append(("tool.completed", record.step_key, ""))
        elif isinstance(record, ToolParked):
            expected.append(("tool.parked", record.call_id, ""))
            expected.append(("approval.requested", record.call_id, ""))
        elif isinstance(record, (TurnParkedRecord, TurnPaused)):
            expected.append(("turn.parked", record.wake_id, record.reason))
        elif isinstance(record, TurnDoneRecord):
            expected.append(("turn.done", "", record.stop_reason))
        elif isinstance(record, TurnFailedRecord):
            expected.append(("turn.failed", "", record.code or ""))
    return expected


def _actual_stream(events: list[ClientStreamEvent]) -> list[tuple[str, str, str]]:
    """Map real outbox events to comparable (type, key, detail) tuples."""
    actual: list[tuple[str, str, str]] = []
    for event in events:
        item = _event_key(event)
        if item is not None:
            actual.append(item)
    return actual


def _event_key(event: ClientStreamEvent) -> tuple[str, str, str] | None:
    """Map one stream event to a comparable tuple (None for unmodelled events)."""
    if isinstance(event, TextDelta):
        return ("text.delta", event.generation_id, event.delta)
    if isinstance(event, GenerationAborted):
        return None
    tool = _tool_event_key(event)
    if tool is not None:
        return tool
    return _turn_event_key(event)


def _tool_event_key(event: ClientStreamEvent) -> tuple[str, str, str] | None:
    """Map tool-level stream events to comparable tuples."""
    if isinstance(event, ToolStartedEvent):
        return ("tool.started", event.step_key, "")
    if isinstance(event, ToolCompletedEvent):
        return ("tool.completed", event.step_key, "")
    if isinstance(event, ToolParkedEvent):
        return ("tool.parked", event.call_id, "")
    if isinstance(event, ApprovalRequestedEvent):
        return ("approval.requested", event.call_id, "")
    return None


def _turn_event_key(event: ClientStreamEvent) -> tuple[str, str, str] | None:
    """Map turn-level stream events to comparable tuples."""
    if isinstance(event, TurnDoneEvent):
        return ("turn.done", "", event.stop_reason)
    if isinstance(event, TurnParkedEvent):
        return ("turn.parked", event.wake_id, event.reason)
    if isinstance(event, TurnFailedEvent):
        return ("turn.failed", "", event.code or "")
    return None


def _scan_keys(
    value: object,
    *,
    path: str,
    allow_args: bool,
    errors: list[str],
) -> None:
    """Recursively flag forbidden keys in a JSON-native event dump."""
    if isinstance(value, dict):
        for key, item in value.items():
            child = f"{path}.{key}"
            if key in FORBIDDEN_STREAM_KEYS:
                errors.append(f"private field {child}")
            if key in CONDITIONAL_STREAM_KEYS and not (allow_args and path == ""):
                errors.append(f"private field {child}")
            _scan_keys(item, path=child, allow_args=False, errors=errors)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _scan_keys(item, path=f"{path}[{index}]", allow_args=False, errors=errors)


def _check_private_fields(
    events: list[ClientStreamEvent],
    state_blobs: set[str],
) -> list[str]:
    """Return private-field violations for stream events."""
    errors: list[str] = []
    for index, event in enumerate(events):
        dumped = event.model_dump(mode="json")
        allow_args = event.type == "approval.requested"
        _scan_keys(dumped, path="", allow_args=allow_args, errors=errors)
        rendered = json.dumps(dumped)
        errors.extend(
            f"event {index}: leaks a sandbox state_blob"
            for blob in state_blobs
            if blob and blob in rendered
        )
    return errors


def _unresolved_park_errors(
    call_id: str, parked_offset: int, records: list[JournalRecord]
) -> list[str]:
    """Return errors for a parked call with no decision record."""
    later = [record for record in records if (record.offset or 0) > parked_offset]
    fenced = any(
        isinstance(record, (TurnParkedRecord, TurnPaused))
        and getattr(record, "call_id", None) == call_id
        for record in later
    )
    if not fenced:
        return [f"parked call {call_id} has no turn.parked fence"]
    for record in later:
        if isinstance(record, (TERMINAL_AFTER_PARK, WakeConsumed)):
            return [f"parked call {call_id} ended by {record.type} without a decision"]
    return []


def _check_parked(records: list[JournalRecord]) -> list[str]:
    """Check that every parked approval is resolved or still parked."""
    parked: dict[str, int] = {
        record.call_id: record.offset or 0 for record in records if isinstance(record, ToolParked)
    }
    decisions: Counter[str] = Counter(
        record.call_id
        for record in records
        if isinstance(record, (ApprovalDecided, ApprovalSuperseded))
    )
    errors = [
        f"call {call_id} has {count} decisions (expected at most one)"
        for call_id, count in decisions.items()
        if count > 1
    ]
    errors.extend(
        f"decision for unknown parked call {call_id}"
        for call_id in decisions
        if call_id not in parked
    )
    for call_id, parked_offset in parked.items():
        if call_id not in decisions:
            errors.extend(_unresolved_park_errors(call_id, parked_offset, records))
    return errors


def _check_steps(records: list[JournalRecord], unsafe_tools: frozenset[str]) -> list[str]:
    """Check for duplicated terminal records and duplicated unsafe dispatch.

    The SPEC 5.6 Pending retry (step.pending, then wake.consumed for the delay
    park, then step.started with the next attempt) is not a second dispatch.
    """
    terminals: Counter[str] = Counter()
    starts: Counter[str] = Counter()
    pending: dict[str, int] = {}
    woken: set[str] = set()
    tools: dict[str, str] = {}
    for record in records:
        if isinstance(record, StepStarted):
            key = record.step_key
            tools[key] = record.tool
            attempt = pending.pop(key, None)
            if key not in woken or attempt is None or record.attempt != attempt + 1:
                starts[key] += 1
            woken.discard(key)
        elif isinstance(record, StepPending):
            pending[record.step_key] = record.attempt
        elif isinstance(record, WakeConsumed) and record.reason == "delay":
            woken.update(pending)
        elif isinstance(record, (StepCompleted, StepUnconfirmed)):
            terminals[record.step_key] += 1
    errors = [
        f"step {step_key} has {count} terminal records"
        for step_key, count in terminals.items()
        if count > 1
    ]
    errors.extend(
        f"unsafe step {step_key} ({tools[step_key]}) dispatched {count} times"
        for step_key, count in starts.items()
        if count > 1 and tools.get(step_key) in unsafe_tools
    )
    return errors


def _check_offsets(records: list[JournalRecord], stream: list[ClientStreamEvent]) -> list[str]:
    """Check journal and stream offsets are contiguous from 0."""
    errors: list[str] = []
    record_offsets = [record.offset for record in records]
    if record_offsets != list(range(len(records))):
        errors.append(f"journal offsets are not contiguous from 0: {record_offsets[:20]}...")
    stream_offsets = [event.offset for event in stream]
    if stream_offsets != list(range(len(stream))):
        errors.append(f"stream offsets are not contiguous from 0: {stream_offsets[:20]}...")
    return errors


def _check_wire(records: list[JournalRecord]) -> list[str]:
    """Validate the last LLM request and the final session projection.

    Only the last request is rebuilt: each rebuild reads the whole log, and
    seeded history holds requests that were never sent.
    """
    errors: list[str] = []
    summary: list[ChatMessage] = []
    system_prompt = next(
        (record.system_prompt for record in records if isinstance(record, SessionCreated)),
        None,
    )
    last: LlmRequest | None = None
    for record in records:
        if isinstance(record, CompactionRecord):
            summary = project_to_messages([], summary_messages=record.summary_messages)
        if isinstance(record, LlmRequest):
            last = record
    if last is not None:
        sent = reconstruct_request_messages(records, last, system_prompt=system_prompt)
        digest = sha256_hex([item.model_dump(mode="json", exclude_none=True) for item in sent])
        if (len(sent), digest) != (last.message_count, last.messages_sha256):
            errors.append(f"llm.request at {last.offset}: messages do not match the journal")
        errors.extend(
            f"llm.request at {last.offset}: {error}" for error in validate_messages(sent, summary)
        )
    projected = project_to_messages(records, system_prompt=system_prompt)
    errors.extend(f"final projection: {error}" for error in validate_messages(projected, summary))
    return errors


def check_session(
    journal: Journal,
    session_id: str,
    *,
    unsafe_tools: frozenset[str] = frozenset(),
) -> list[Violation]:
    """Run every invariant check for one session.

    Args:
        journal: Journal to read.
        session_id: Session to inspect.
        unsafe_tools: Tool names whose dispatch must never repeat.

    Returns:
        Violations found (empty when clean).
    """
    records = journal.read(session_id).records
    stream = _drain_stream(journal, session_id)
    violations: list[Violation] = []

    def report(check: str, detail: str) -> None:
        violations.append(Violation(session_id=session_id, check=check, detail=detail))

    for detail in _check_offsets(records, stream):
        report("offsets", detail)
    for detail in _check_steps(records, unsafe_tools):
        report("steps", detail)
    for detail in _check_parked(records):
        report("parked", detail)
    expected = _expected_stream(records)
    actual = _actual_stream(stream)
    if expected != actual:
        for index, (want, got) in enumerate(zip(expected, actual, strict=False)):
            if want != got:
                report("stream", f"event {index}: expected {want}, got {got}")
                break
        else:
            report("stream", f"length mismatch: expected {len(expected)}, got {len(actual)}")
    for detail in _check_wire(records):
        report("wire", detail)
    blobs = {
        record.state_blob
        for record in records
        if isinstance(record, ToolParked) and record.state_blob
    }
    for detail in _check_private_fields(stream, blobs):
        report("private", detail)
    return violations


def check_run(
    journal: Journal,
    session_ids: list[str],
    *,
    unsafe_tools: frozenset[str] = frozenset(),
) -> list[Violation]:
    """Run check_session for every session and concatenate the violations.

    Args:
        journal: Journal to read.
        session_ids: Sessions created by the run.
        unsafe_tools: Tool names whose dispatch must never repeat.

    Returns:
        All violations (empty when clean).
    """
    violations: list[Violation] = []
    for session_id in session_ids:
        violations.extend(check_session(journal, session_id, unsafe_tools=unsafe_tools))
    return violations
