"""Pure projection of journal records into wire-valid OpenRouter chat messages.

`project_to_messages` is total: whatever the journal contains (crashes, cancels,
superseded approvals, dangling execute calls) it returns a request body OpenRouter
accepts. Invariants (SPEC 5.9):

1. Every assistant `tool_call` is immediately followed by exactly one matching
   `tool` message.
2. Dangling calls are closed with a synthetic non-empty result.
3. Orphan tool messages are dropped.
4. No empty content blocks or empty-content assistant messages.
5. The system prompt in force is always first, followed by compaction summaries.
"""

from dataclasses import dataclass, field

from iris.core.canonical import canonical_json
from iris.core.types import (
    AssistantMessage,
    ChatMessage,
    CompactionRecord,
    ExecuteResultRecord,
    JournalRecord,
    LlmRequest,
    RuntimeUpdate,
    StepUnconfirmed,
    ToolCall,
    UserMessageRecord,
)

INTERRUPTED_RESULT = '{"status":"interrupted"}'
SUPERSEDED_RESULT = '{"status":"superseded"}'
EMPTY_USER_PLACEHOLDER = "(empty message)"
INTERRUPTED_CUE = "\n\n[interrupted by the user]"


def _non_empty(text: str | None, placeholder: str = "(empty)") -> str:
    """Return `text` when it has content, else the placeholder."""
    return text or placeholder


def _wire_summary(messages: list[ChatMessage]) -> list[ChatMessage]:
    """Keep only wire-valid summary messages (system/user/assistant, no tools, non-empty)."""
    kept: list[ChatMessage] = []
    for message in messages:
        if message.role not in ("system", "user", "assistant"):
            continue
        has_calls = message.tool_calls is not None and len(message.tool_calls) > 0
        if has_calls or message.tool_call_id is not None:
            continue
        if message.content is None or message.content == "":
            continue
        kept.append(ChatMessage(role=message.role, content=message.content))
    return kept


def _as_list(records: list[JournalRecord]) -> list[JournalRecord]:
    """Return the records as a plain list, copying a non-list sequence view once.

    The projection indexes records by position; a single O(n) materialization of a
    custom list-like view keeps it linear (and never slices the view per record).
    """
    raw: object = records
    if type(raw) is list:
        return records
    return list(records)


def _seed(
    system_prompt: str | None, summary_messages: list[ChatMessage] | None
) -> list[ChatMessage]:
    """Start a projection with the system prompt and optional summaries."""
    messages: list[ChatMessage] = []
    if system_prompt is not None:
        messages.append(ChatMessage(role="system", content=_non_empty(system_prompt)))
    if summary_messages is not None and len(summary_messages) > 0:
        messages.extend(_wire_summary(summary_messages))
    return messages


def _execute_results(records: list[JournalRecord]) -> dict[str, list[str]]:
    """Index execute.result content by tool_call_id (in offset order, per occurrence)."""
    results: dict[str, list[str]] = {}
    for record in records:
        if isinstance(record, ExecuteResultRecord):
            results.setdefault(record.tool_call_id, []).append(_non_empty(record.content, "{}"))
    return results


def _synthetic_result(records: list[JournalRecord], start: int, end: int, call_id: str) -> str:
    """Close a dangling execute call: superseded, unconfirmed, or interrupted.

    Scans only the [start, end) window of records following one assistant message;
    no list slicing is performed.
    """
    for index in range(start, end):
        if records[index].type == "approval.superseded":
            return SUPERSEDED_RESULT
    for index in range(start, end):
        record = records[index]
        if isinstance(record, StepUnconfirmed) and record.pass_id in (None, call_id):
            return canonical_json(record.unconfirmed)
    return INTERRUPTED_RESULT


def _next_assistant_indexes(records: list[JournalRecord]) -> list[int]:
    """For every index, the index of the next assistant.message (or len(records)).

    Computed in one backward pass so the projection never rescans or slices the
    remaining record list per entry.
    """
    total = len(records)
    next_index = [total] * total
    following = total
    for index in range(total - 1, -1, -1):
        next_index[index] = following
        if isinstance(records[index], AssistantMessage):
            following = index
    return next_index


def _normalized_calls(
    tool_calls: list[ToolCall], seen: set[str], start: int
) -> list[tuple[ToolCall, str]]:
    """Return (wire call, original id) pairs with deterministic unique non-empty ids.

    Model-supplied ids are untrusted: an empty id becomes `call_<index>` and a
    duplicate becomes `<id>-<n>` so every call keeps its own tool result and the
    projected request stays wire-valid. Valid ids are passed through unchanged.
    `seen` is shared by the whole projection pass so a reused id is renamed even
    when it recurs in a later assistant message.
    """
    normalized: list[tuple[ToolCall, str]] = []
    for offset, call in enumerate(tool_calls):
        index = start + offset
        original = call.id
        candidate = original or f"call_{index}"
        if candidate in seen:
            suffix = 2
            while f"{candidate}-{suffix}" in seen:
                suffix += 1
            candidate = f"{candidate}-{suffix}"
        seen.add(candidate)
        wire_call = call if candidate == original else call.model_copy(update={"id": candidate})
        normalized.append((wire_call, original))
    return normalized


@dataclass(frozen=True, slots=True)
class _ProjectionIndex:
    """Precomputed lookups shared by every assistant message in one projection."""

    records: list[JournalRecord]
    next_assistant: list[int]
    results: dict[str, list[str]]


@dataclass(slots=True)
class _PairingState:
    """Occurrence bookkeeping shared by the whole projection pass.

    One counter per original id (the Nth call with an id pairs with the Nth result
    for it, in journal order) and one seen set for wire-id normalization, so a
    later assistant message can never reuse an earlier call's id or result.
    """

    seen_ids: set[str] = field(default_factory=set)
    occurrences: dict[str, int] = field(default_factory=dict)


def _append_assistant(
    messages: list[ChatMessage],
    record: AssistantMessage,
    index: _ProjectionIndex,
    start: int,
    pairing: _PairingState,
) -> None:
    """Append an assistant message and one tool result per call (synthesized if dangling)."""
    calls = _normalized_calls(record.tool_calls, pairing.seen_ids, start)
    if not record.text and not calls:
        return
    text = record.text + INTERRUPTED_CUE if record.interrupted else record.text
    messages.append(
        ChatMessage(
            role="assistant",
            content=text or None,
            tool_calls=[call for call, _original in calls] or None,
        )
    )
    for call, original in calls:
        occurrence = pairing.occurrences.get(original, 0)
        pairing.occurrences[original] = occurrence + 1
        cached = index.results.get(original)
        content = (
            cached[occurrence]
            if cached is not None and occurrence < len(cached)
            else _synthetic_result(index.records, start, index.next_assistant[start], original)
        )
        messages.append(
            ChatMessage(role="tool", tool_call_id=call.id, content=_non_empty(content, "{}"))
        )


def project_to_messages(
    records: list[JournalRecord],
    *,
    system_prompt: str | None = None,
    summary_messages: list[ChatMessage] | None = None,
) -> list[ChatMessage]:
    """Project journal records into a wire-valid OpenRouter message list.

    A compaction record inside `records` resets the projection to that record's
    system prompt plus its summaries, so the function also implements
    "rehydrate from the latest compaction" when fed the full log. A runtime.update
    that carries a prompt replaces the system message.

    The function is O(n): one pass for the execute-result index, one backward pass
    for assistant windows, one forward pass building messages (no per-record
    slicing or rescans).

    Args:
        records: Journal records in offset order (post-compaction tail is enough).
        system_prompt: Prompt in force where `records` start; omitted when None.
        summary_messages: Compaction summaries to place right after the system prompt.

    Returns:
        Messages that always satisfy the OpenRouter wire invariants.

    SPEC §5.9.
    """
    items = _as_list(records)
    prompt = system_prompt
    messages = _seed(prompt, summary_messages)
    index = _ProjectionIndex(
        records=items,
        next_assistant=_next_assistant_indexes(items),
        results=_execute_results(items),
    )
    pairing = _PairingState()
    for position, record in enumerate(items):
        if isinstance(record, CompactionRecord):
            prompt = prompt if record.system_prompt is None else record.system_prompt
            messages = _seed(prompt, record.summary_messages)
        elif isinstance(record, UserMessageRecord):
            messages.append(
                ChatMessage(role="user", content=_non_empty(record.text, EMPTY_USER_PLACEHOLDER))
            )
        elif isinstance(record, RuntimeUpdate):
            if record.system_prompt is not None:
                # Slice assignment: replaces the system message, or adds one if there is none.
                messages[: 0 if prompt is None else 1] = _seed(record.system_prompt, None)
                prompt = record.system_prompt
                if not record.rendered_text:
                    continue
            messages.append(
                ChatMessage(
                    role="user", content=_non_empty(record.rendered_text, "(runtime update)")
                )
            )
        elif isinstance(record, AssistantMessage):
            _append_assistant(messages, record, index, position, pairing)
    return messages


def reconstruct_request_messages(
    records: list[JournalRecord],
    request_record: LlmRequest,
    *,
    system_prompt: str | None = None,
    summary_messages: list[ChatMessage] | None = None,
) -> list[ChatMessage]:
    """Rebuild the message list an `llm.request` was sent with.

    It is the projection of the records preceding the request; the record's
    `message_count` and `messages_sha256` verify the result.

    Args:
        records: Journal records for the session (offset ordered).
        request_record: The `llm.request` record to rebuild.
        system_prompt: Prompt of session.created, or of the anchor `records` start after.
        summary_messages: Anchor summary when the compaction record itself is not
            part of `records` (for example after rehydration).

    Returns:
        The complete message list that was sent to the model.

    SPEC §5.8, §5.9.
    """
    end = request_record.offset or 0
    before = [record for record in records if (record.offset or 0) < end]
    return project_to_messages(
        before, system_prompt=system_prompt, summary_messages=summary_messages
    )
