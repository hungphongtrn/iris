"""Data-only contract for iris: records, inputs, outcomes, streams, wire messages.

Every journal record, input, outcome, client stream event and sandbox result is a
frozen Pydantic v2 model in a tagged discriminated union (discriminator: `type`).
Tagged union members carry `v: Literal[1] = 1`; all models ignore unknown fields
so newer writers can add fields without breaking older readers (additive-only).

Timestamps are RFC 3339 / ISO-8601 UTC strings (for example `2026-12-23T00:14:02Z`).
Embedded value objects (Principal, ToolPolicy, ArtifactRef, ...) are plain frozen
models and intentionally do not carry `v` or `type`.
"""

import re
from datetime import UTC, datetime
from typing import Annotated, Any, ClassVar, Literal, NewType, Self, cast

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ModelWrapValidatorHandler,
    PrivateAttr,
    StrictBool,
    TypeAdapter,
    model_validator,
)

from iris.core.canonical import SanitizeMark, sanitize_mark, sanitize_text

_IDENTIFIER_MAX_LEN = 128

SAFE_TEXT_PATTERN = r"^[^\u0000\ud800-\udfff]*(?![\s\S])"
"""Schema form of the safe-text rule (code-point semantics)."""

IDENTIFIER_PATTERN = r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}(?![\s\S])"
"""Tool and skill names: 1-128 ASCII letters, digits, `_`, `.` or `-`."""


def _validate_safe_text(value: str) -> str:
    """Reject NUL characters and lone surrogates in every text field.

    SPEC §2.8.
    """
    if "\x00" in value:
        msg = "NUL characters are not allowed in iris text fields"
        raise ValueError(msg)
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        msg = "lone surrogates are not allowed in iris text fields"
        raise ValueError(msg) from exc
    return value


SafeStr = Annotated[
    str,
    AfterValidator(_validate_safe_text),
    Field(json_schema_extra={"pattern": SAFE_TEXT_PATTERN}),
]
"""A string that rejects NUL and lone surrogates at validation time."""

SanitizedStr = Annotated[str, AfterValidator(sanitize_text)]
"""Untrusted model/sandbox text: unsafe characters are replaced, never rejected."""


def _validate_identifier(value: str) -> str:
    """Restrict tool and skill names to ASCII letters, digits, `_`, `.` and `-`.

    SPEC §2.8.
    """
    if re.fullmatch(IDENTIFIER_PATTERN, value) is None:
        msg = f"identifier must match {IDENTIFIER_PATTERN!r}: {value!r}"
        raise ValueError(msg)
    return value


Identifier = Annotated[
    str,
    AfterValidator(_validate_identifier),
    Field(
        json_schema_extra={
            "pattern": IDENTIFIER_PATTERN,
            "minLength": 1,
            "maxLength": _IDENTIFIER_MAX_LEN,
        }
    ),
]
"""A tool/skill name restricted to safe identifier characters."""

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MAX_OUTPUT_BYTES = 32768
"""Default byte cap on execute output fed back to the model before artifact spill."""

DEFAULT_HOST_FUNCTIONS: tuple[str, ...] = (
    "tools.call",
    "tools.search",
    "tools.describe",
    "skills.load",
    "artifacts.read",
)
"""Logical host functions exposed to CodeMode scripts through HostBridge."""

EXECUTE_TOOL_NAME = "execute"
"""Name of the single static tool in every frozen LLM request prefix."""


# ---------------------------------------------------------------------------
# Base models
# ---------------------------------------------------------------------------


class IrisModel(BaseModel):
    """Frozen base model. Unknown fields are ignored for additive versioning."""

    model_config = ConfigDict(
        frozen=True,
        extra="ignore",
        allow_inf_nan=False,
        ser_json_bytes="base64",
        val_json_bytes="base64",
    )


class TaggedModel(IrisModel):
    """Base for tagged union members: version tag plus wire `type` discriminator."""

    v: Literal[1] = 1


class JournalRecordBase(TaggedModel):
    """Fields shared by every journal record.

    `offset` is assigned by the Journal on append/read (0-based, contiguous within a
    session). `ts` is the RFC 3339 UTC time stamped by the core. `run_id` groups
    records belonging to one user-initiated run (from user.message until turn.done).

    SPEC §2.5.
    """

    offset: int | None = None
    ts: SafeStr | None = None
    run_id: SafeStr | None = None


class Sanitizing(IrisModel):
    """Audit marker fields shared by everything that records sanitized text.

    SPEC §2.8.
    """

    sanitized: bool = False
    """The replacement rule of SPEC 2.8 changed text carried here."""
    raw_sha256: SafeStr | None = None
    """Audit digest of the value as received; plays no part in replay."""


class SanitizingSource(Sanitizing):
    """A contract that receives untrusted text and marks itself when it is changed.

    SPEC §2.8.
    """

    untrusted_fields: ClassVar[tuple[str, ...]] = ()

    @model_validator(mode="before")
    @classmethod
    def _mark_sanitized(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        given = cast("dict[str, object]", data)
        mark = sanitize_mark({k: given[k] for k in cls.untrusted_fields if k in given})
        if not mark.sanitized:
            return given
        return {**given, "sanitized": True, "raw_sha256": mark.raw_sha256}


class MarkedInput(TaggedModel):
    """A caller-facing input that notes, privately, that sanitizing changed its text.

    The mark is computed from the value as received and is not a field, so a
    caller cannot set or clear it. Core copies it onto the journal record.

    SPEC §2.8.
    """

    untrusted_fields: ClassVar[tuple[str, ...]] = ()
    _mark: SanitizeMark = PrivateAttr(default_factory=SanitizeMark)

    @model_validator(mode="wrap")
    @classmethod
    def _remember_mark(cls, data: object, handler: ModelWrapValidatorHandler[Self]) -> Self:
        model = handler(data)
        if isinstance(data, dict):
            given = cast("dict[str, object]", data)
            mark = sanitize_mark({k: given[k] for k in cls.untrusted_fields if k in given})
            if mark.sanitized:
                model._mark = mark  # noqa: SLF001  # our own just-built instance
        return model

    @property
    def mark(self) -> SanitizeMark:
        """Audit marker for the record journaled from this input."""
        return self._mark


class StreamEventBase(TaggedModel):
    """Fields shared by every client-safe stream event.

    SPEC §2.6.
    """

    offset: int | None = None


# ---------------------------------------------------------------------------
# Value objects
# ---------------------------------------------------------------------------


COMPACTION_ANCHOR_VERSION = 2
"""Layout version written on every compaction anchor.

Version 2 carries everything a reader needs from before the anchor, so nothing
behind it is ever read. No other version is accepted.
"""


class Principal(IrisModel):
    """External identity attached to inputs, approvals and journaled records.

    Never projected into the client stream.
    """

    tenant_id: SafeStr
    actor_id: SafeStr
    scopes: list[SafeStr] = []


class ToolPolicy(IrisModel):
    """Replay and approval policy for a tool.

    `replay`:
      - "safe": pure read or provably idempotent; an interrupted in-flight call may be
        re-executed on replay.
      - "unsafe" (default): if a worker crashes after `step.started` and before
        `step.completed`, replay never re-runs it; an enriched `Unconfirmed` result is
        fed back to the model instead.
    `approval`: "none" (default) or "required" (human approval must be recorded before
    dispatch). `required_scope`: optional scope the approver's Principal must carry; it is
    invalid with `approval="none"`, because nothing would ever check it.

    SPEC §2.1.
    """

    replay: Literal["safe", "unsafe"] = "unsafe"
    approval: Literal["none", "required"] = "none"
    required_scope: SafeStr | None = None

    @model_validator(mode="after")
    def _scope_needs_approval(self) -> Self:
        """A scope on a tool that never asks for approval would silently check nothing."""
        if self.approval == "none" and self.required_scope is not None:
            msg = "required_scope needs approval='required'"
            raise ValueError(msg)
        return self


class ToolSpec(IrisModel):
    """Declarative description of a tool registered in the manifest.

    `verify_with` names a read tool the model should call to reconcile an unconfirmed
    call; `reconcile_note` is the actionable hint embedded in the Unconfirmed payload.
    """

    name: Identifier
    description: SafeStr = ""
    input_schema: dict[str, Any] = {}
    policy: ToolPolicy = ToolPolicy()
    verify_with: SafeStr | None = None
    reconcile_note: SafeStr | None = None


class SkillSpec(IrisModel):
    """Declarative description of a procedural skill (Markdown SOP) loaded via skills.load."""

    name: Identifier
    description: SafeStr = ""
    content: SafeStr = ""


class Manifest(IrisModel):
    """Snapshot of the currently announced tools and skills for a session."""

    tools: list[ToolSpec] = []
    skills: list[SkillSpec] = []


class ManifestDiff(IrisModel):
    """Names added, removed or changed between two announced manifests."""

    added_tools: list[SafeStr] = []
    removed_tools: list[SafeStr] = []
    changed_tools: list[SafeStr] = []
    added_skills: list[SafeStr] = []
    removed_skills: list[SafeStr] = []
    changed_skills: list[SafeStr] = []

    def is_empty(self) -> bool:
        """Return True when no tool or skill was added, removed or changed."""
        return not (
            self.added_tools
            or self.removed_tools
            or self.changed_tools
            or self.added_skills
            or self.removed_skills
            or self.changed_skills
        )


class ArtifactRef(IrisModel):
    """Opaque reference to bytes stored in an ArtifactStore."""

    artifact_id: SafeStr
    mime_type: SafeStr
    size_bytes: int
    sha256: SafeStr


class RunCounters(IrisModel):
    """Cumulative per-run counters that survive compaction.

    They are checkpointed in `CompactionRecord.run_counters` so a drive
    that rehydrates from an anchor still enforces `ExecBudget` limits over the whole run instead
    of only the post-anchor tail.

    SPEC §5.3.
    """

    llm_turns: int = 0
    cost_usd: float = 0.0
    delay_parks: int = 0
    attempts: dict[str, int] = {}
    deadline_pauses: int = 0


class ExecBudget(IrisModel):
    """Per-drive execution budget. Explicit input to drive(), never hardcoded.

    SPEC §5.3.
    """

    max_llm_turns: int = 8
    max_tool_calls_per_turn: int = 16
    max_cost_usd: float = 1.0
    restart_limit: int = 3
    max_wakeups: int = 3
    max_deadline_continuations: int = 8
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES


# ---------------------------------------------------------------------------
# OpenAI / OpenRouter wire models
# ---------------------------------------------------------------------------


class Usage(IrisModel):
    """Token usage, optional cost and optional cached input reported by the provider."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost: float | None = None
    cached_tokens: int | None = None


class FunctionCall(IrisModel):
    """Function name and JSON-encoded arguments inside a wire ToolCall."""

    name: SanitizedStr
    arguments: SanitizedStr


class ToolCall(IrisModel):
    """OpenAI chat-format tool call emitted by an assistant message."""

    id: SanitizedStr
    type: Literal["function"] = "function"
    function: FunctionCall


class ChatMessage(IrisModel):
    """OpenAI/OpenRouter chat message.

    Wire invariants enforced by project_to_messages():
      - role="system": content is non-empty text.
      - role="user": content is non-empty text (e.g. a user message or a runtime delta).
      - role="assistant": either non-empty content or a non-empty tool_calls list.
      - role="tool": tool_call_id matches a preceding assistant tool call and content
        is a non-empty string (synthesized when a call was interrupted or superseded).
    """

    role: Literal["system", "user", "assistant", "tool"]
    content: SanitizedStr | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: SanitizedStr | None = None
    name: SanitizedStr | None = None


class FunctionDef(IrisModel):
    """JSON schema definition of a callable tool function."""

    name: SafeStr
    description: SafeStr = ""
    parameters: dict[str, Any] = {}


class ToolDef(IrisModel):
    """OpenAI chat-format tool definition. Iris declares exactly one: execute."""

    type: Literal["function"] = "function"
    function: FunctionDef


class ChatRequest(IrisModel):
    """OpenAI/OpenRouter chat completions request (non-streaming wire shape)."""

    model: SafeStr
    messages: list[ChatMessage]
    tools: list[ToolDef] = []
    tool_choice: SafeStr | dict[str, Any] | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    stream: bool = False


class Choice(IrisModel):
    """One completion choice returned by the model provider."""

    index: int = 0
    message: ChatMessage
    finish_reason: SanitizedStr | None = None


class ChatResponse(IrisModel):
    """OpenAI/OpenRouter chat completions response body."""

    id: SanitizedStr | None = None
    model: SanitizedStr | None = None
    created: int | None = None
    choices: list[Choice] = []
    usage: Usage | None = None


# ---------------------------------------------------------------------------
# Tool return signals (JSON values returned by tool handlers)
# ---------------------------------------------------------------------------


class Pending(SanitizingSource):
    """Tool signal: no result yet; park the turn until `wake_at` and retry the call.

    SPEC §2.2.
    """

    untrusted_fields: ClassVar[tuple[str, ...]] = ("note",)

    status: Literal["pending"] = "pending"
    wake_at: SanitizedStr
    note: SanitizedStr | None = None


class Unconfirmed(IrisModel):
    """Enriched fail-closed result for an unsafe tool whose outcome is unknown.

    `correlation_id` equals the step_key passed to ToolContext. `verify_with` and
    `reconcile_note` come from the tool's ToolSpec.

    SPEC §2.2.
    """

    status: Literal["unconfirmed"] = "unconfirmed"
    correlation_id: SafeStr
    verify_with: SafeStr | None = None
    reconcile_note: SafeStr | None = None


class ReplayDiverged(IrisModel):
    """Fail-closed signal: replayed script diverged from journaled steps.

    SPEC §2.2.
    """

    status: Literal["replay_diverged"] = "replay_diverged"
    step_key: SafeStr
    tool: SafeStr | None = None
    detail: SafeStr | None = None
    unconfirmed: list[Unconfirmed] = Field(default_factory=list)


class WaitLimitExceeded(IrisModel):
    """Tool result returned when budget.max_wakeups is exhausted.

    SPEC §2.2.
    """

    status: Literal["wait_limit_exceeded"] = "wait_limit_exceeded"
    note: SafeStr | None = None


# ---------------------------------------------------------------------------
# Inputs to drive()
# ---------------------------------------------------------------------------


class UserMessage(MarkedInput):
    """User-authored message that starts a new run (or supersedes a parked turn).

    `message_id` is an optional caller-supplied dedupe key for at-least-once
    delivery: a redelivered message whose id was already accepted (and whose run
    already finished) is a NoOp instead of a new run.

    SPEC §2.3.
    """

    untrusted_fields: ClassVar[tuple[str, ...]] = ("text",)

    type: Literal["user.message"] = "user.message"
    principal: Principal
    text: SanitizedStr
    attachments: list[ArtifactRef] = []
    message_id: SafeStr | None = None


class ApprovalDecision(MarkedInput):
    """Human decision on a parked tool call. `approver` is checked against required_scope.

    SPEC §2.3.
    """

    untrusted_fields: ClassVar[tuple[str, ...]] = ("reason",)

    type: Literal["approval.decision"] = "approval.decision"
    call_id: SafeStr
    approved: StrictBool
    approver: Principal
    reason: SanitizedStr | None = None


class ResumeDelay(TaggedModel):
    """Host wakeup for a delay or deadline park; fenced by `wake_id`.

    SPEC §2.3.
    """

    type: Literal["resume.delay"] = "resume.delay"
    wake_id: SafeStr


class Cancel(MarkedInput):
    """Cooperative cancel request for the session's active run or parked state.

    SPEC §2.3.
    """

    untrusted_fields: ClassVar[tuple[str, ...]] = ("reason",)

    type: Literal["cancel"] = "cancel"
    principal: Principal | None = None
    reason: SanitizedStr | None = None
    run_id: SafeStr | None = None
    """When set and not the open run, the input is a NoOp(idle)."""


# ---------------------------------------------------------------------------
# Outcomes of drive()
# ---------------------------------------------------------------------------


type StopReason = Literal["assistant", "budget_exhausted", "cancelled"]
"""Why a run reached turn.done."""

type ParkReason = Literal["approval", "delay", "deadline"]
"""Why a turn stopped and released compute."""


class TurnDone(TaggedModel):
    """Run finished; no further compute is scheduled.

    SPEC §2.4.
    """

    type: Literal["turn.done"] = "turn.done"
    session_id: SafeStr | None = None
    stop_reason: StopReason = "assistant"


class TurnParked(TaggedModel):
    """Turn parked cleanly and released all compute.

    reason="approval": call_id identifies the pending approval; wake_at is expires_at.
    reason="delay": wake_at is when the host should resume with ResumeDelay(wake_id).
    reason="deadline": wake_at is None; resume with ResumeDelay(wake_id) when time allows.

    SPEC §2.4.
    """

    type: Literal["turn.parked"] = "turn.parked"
    reason: ParkReason
    wake_id: SafeStr
    wake_at: SafeStr | None = None
    call_id: SafeStr | None = None
    session_id: SafeStr | None = None


class TurnFailed(TaggedModel):
    """Run terminated with an error and no retry scheduled."""

    type: Literal["turn.failed"] = "turn.failed"
    error: SafeStr
    code: SafeStr | None = None
    session_id: SafeStr | None = None


class SessionBusy(TaggedModel):
    """Another invocation holds the session lease or the CAS offset raced; retry later.

    SPEC §2.4.
    """

    type: Literal["session.busy"] = "session.busy"
    session_id: SafeStr | None = None
    reason: SafeStr | None = None


class InputRejected(TaggedModel):
    """The input was refused; nothing was appended and the session is unchanged."""

    type: Literal["input.rejected"] = "input.rejected"
    code: SafeStr
    error: SafeStr
    session_id: SafeStr | None = None


class NoOp(TaggedModel):
    """Stale or irrelevant input; nothing was appended.

    When the session has an active park, `park_reason`, `wake_id` and `wake_at`
    describe it so the host can re-arm a lost wake.

    SPEC §2.4.
    """

    type: Literal["noop"] = "noop"
    session_id: SafeStr | None = None
    reason: SafeStr | None = None
    park_reason: ParkReason | None = None
    wake_id: SafeStr | None = None
    wake_at: SafeStr | None = None


# ---------------------------------------------------------------------------
# Journal records
# ---------------------------------------------------------------------------


class SessionCreated(JournalRecordBase):
    """First record of a session: identity, first manifest and first system prompt."""

    type: Literal["session.created"] = "session.created"
    session_id: SafeStr
    manifest: Manifest
    system_prompt: SafeStr = ""
    principal: Principal | None = None
    model: SafeStr | None = None
    agent_id: SafeStr | None = None


class UserMessageRecord(Sanitizing, JournalRecordBase):
    """Journaled copy of an accepted UserMessage."""

    type: Literal["user.message"] = "user.message"
    principal: Principal
    text: SafeStr
    attachments: list[ArtifactRef] = []
    message_id: SafeStr | None = None
    session_id: SafeStr | None = None
    """Session the run started in; a fork reads another id on an inherited run."""


class RuntimeUpdate(JournalRecordBase):
    """Append-only change: a manifest delta, and the new system prompt when it changed."""

    type: Literal["runtime.update"] = "runtime.update"
    diff: ManifestDiff
    announced_manifest: Manifest
    rendered_text: SafeStr
    system_prompt: SafeStr | None = None


class LlmRequest(JournalRecordBase):
    """Intent-first record of an LLM call, written before dispatch.

    `request` holds the wire request without `messages`. The messages are the
    projection of the records preceding this one; `message_count` and
    `messages_sha256` (SHA-256 of the canonical JSON of the whole message list)
    verify a rebuild, so the record does not grow with history. `audit` refers to
    the full wire request when request auditing is on.

    `generation_id` tags the attempted generation; `attempt` is 1-based for retries
    of the same LLM turn.
    """

    type: Literal["llm.request"] = "llm.request"
    generation_id: SafeStr
    request: dict[str, Any]
    message_count: int
    messages_sha256: SafeStr
    turn: int | None = None
    attempt: int = 1
    audit: ArtifactRef | None = None


class LlmResponse(Sanitizing, JournalRecordBase):
    """Completed LLM call: raw wire response JSON plus usage and cost."""

    type: Literal["llm.response"] = "llm.response"
    generation_id: SafeStr
    response: dict[str, Any]
    usage: Usage | None = None
    cost_usd: float = 0.0
    model: SafeStr | None = None
    finish_reason: SafeStr | None = None


class AssistantMessage(JournalRecordBase):
    """Normalized assistant turn: text plus zero or more wire tool calls."""

    type: Literal["assistant.message"] = "assistant.message"
    generation_id: SafeStr | None = None
    text: SafeStr = ""
    tool_calls: list[ToolCall] = []
    interrupted: bool = False
    """The user interrupted the reply; `text` is what had been streamed."""


class StepStarted(JournalRecordBase):
    """Intent-first record written before a host tool call is dispatched."""

    type: Literal["step.started"] = "step.started"
    step_key: SafeStr
    tool: SafeStr
    args_hash: SafeStr
    attempt: int = 1
    pass_id: SafeStr | None = None


class StepCompleted(Sanitizing, JournalRecordBase):
    """Tool call finished. `result` is the JSON value unless one of the artifact fields holds it.

    `tool` is set only when the call was answered with an error without being
    dispatched (no `step.started`); `args_hash` is then the call's hash, or null
    when its arguments were not a JSON value.

    SPEC §2.5, §5.4.
    """

    type: Literal["step.completed"] = "step.completed"
    step_key: SafeStr
    result: Any = None
    artifact: ArtifactRef | None = None
    """A reference the tool itself returned; the script sees the reference."""
    result_artifact: ArtifactRef | None = None
    """Where the core put a result too large to inline; the script sees the value."""
    pass_id: SafeStr | None = None
    tool: SafeStr | None = None
    args_hash: SafeStr | None = None


class StepPending(Sanitizing, JournalRecordBase):
    """Tool returned Pending(wake_at, note); the pass parks until wake_at then retries."""

    type: Literal["step.pending"] = "step.pending"
    step_key: SafeStr
    tool: SafeStr
    wake_at: SafeStr
    note: SafeStr | None = None
    attempt: int = 1
    pass_id: SafeStr | None = None


class StepUnconfirmed(JournalRecordBase):
    """Unsafe tool outcome unknown (crash or exception after step.started).

    SPEC §5.5.
    """

    type: Literal["step.unconfirmed"] = "step.unconfirmed"
    step_key: SafeStr
    tool: SafeStr
    args_hash: SafeStr
    unconfirmed: Unconfirmed
    reason: SafeStr | None = None
    pass_id: SafeStr | None = None


class ToolParked(Sanitizing, JournalRecordBase):
    """Approval gate hit: tool call intent plus optional base64 sandbox snapshot.

    SPEC §5.7.
    """

    type: Literal["tool.parked"] = "tool.parked"
    call_id: SafeStr
    step_key: SafeStr
    tool: SafeStr
    args: dict[str, Any]
    state_blob: SafeStr = ""
    state_artifact: ArtifactRef | None = None
    """Holds the snapshot bytes instead of `state_blob` when they are too large to inline."""
    expires_at: SafeStr | None = None
    required_scope: SafeStr | None = None
    wake_id: SafeStr
    pass_id: SafeStr | None = None
    stdout: SafeStr = ""


class ApprovalDecided(Sanitizing, JournalRecordBase):
    """Approval outcome. `approver` is None only for system auto-expiry rejections."""

    type: Literal["approval.decided"] = "approval.decided"
    call_id: SafeStr
    decision: Literal["approved", "rejected"]
    decided_at: SafeStr
    approver: Principal | None = None
    reason: SafeStr | None = None


class ApprovalSuperseded(JournalRecordBase):
    """A pending approval was abandoned because new input arrived or the run was cancelled."""

    type: Literal["approval.superseded"] = "approval.superseded"
    call_id: SafeStr
    reason: SafeStr = "user_message"


class TurnParkedRecord(JournalRecordBase):
    """Journaled park for approval or delay (deadline parks use turn.paused).

    SPEC §5.7.
    """

    type: Literal["turn.parked"] = "turn.parked"
    reason: Literal["approval", "delay"]
    wake_id: SafeStr
    wake_at: SafeStr | None = None
    call_id: SafeStr | None = None


class TurnPaused(JournalRecordBase):
    """Journaled deadline pause; resumable with ResumeDelay(wake_id)."""

    type: Literal["turn.paused"] = "turn.paused"
    reason: Literal["deadline"] = "deadline"
    wake_id: SafeStr
    deadline_at: SafeStr | None = None


class WakeConsumed(JournalRecordBase):
    """A delay or deadline wake_id was accepted and consumed; duplicates become NoOp."""

    type: Literal["wake.consumed"] = "wake.consumed"
    wake_id: SafeStr
    reason: SafeStr | None = None


class TurnDoneRecord(JournalRecordBase):
    """End of a run (the session itself remains reusable for later messages)."""

    type: Literal["turn.done"] = "turn.done"
    stop_reason: StopReason = "assistant"


class TurnFailedRecord(Sanitizing, JournalRecordBase):
    """End of a run with a fatal error."""

    type: Literal["turn.failed"] = "turn.failed"
    error: SafeStr
    code: SafeStr | None = None


class CancelRequested(Sanitizing, JournalRecordBase):
    """Journaled cooperative cancel flag; checked before every LLM call and execute pass."""

    type: Literal["cancel.requested"] = "cancel.requested"
    principal: Principal | None = None
    reason: SafeStr | None = None


class CompactionRecord(JournalRecordBase):
    """Summary checkpoint. Rows are never deleted; rehydration starts from the latest one.

    `run_counters` checkpoints the open run's cumulative budget counters at the
    anchor so budget enforcement is not reset by compaction. `open_run_message_id`
    is the message_id of the `user.message` that started the open run (null when
    there is no open run or that message had no id). `open_run_principal` is that
    message's caller identity (null when there is no open run); it is identity for
    tools, audit and correlation and authorizes nothing by itself. Readers require
    `anchor_version == COMPACTION_ANCHOR_VERSION`.

    SPEC §5.8.
    """

    type: Literal["compaction"] = "compaction"
    anchor_version: int | None = None
    compacted_up_to_offset: int
    summary_messages: list[ChatMessage]
    manifest_snapshot: Manifest
    run_counters: RunCounters | None = None
    recent_message_ids: list[SafeStr] = []
    open_run_message_id: SafeStr | None = None
    open_run_principal: Principal | None = None
    open_run_session_id: SafeStr | None = None
    open_run_approval_call_id: SafeStr | None = None
    open_run_wake_id: SafeStr | None = None
    system_prompt: SafeStr | None = None
    next_call_seq: int | None = None


type ExecuteStatus = Literal[
    "ok", "error", "unconfirmed", "rejected", "replay_diverged", "wait_limit_exceeded"
]
"""Classification of the execute tool result fed back to the model."""


class ExecuteResultRecord(Sanitizing, JournalRecordBase):
    """The tool result string fed back to the LLM for an execute tool call.

    SPEC §5.3 Step C, §5.10.
    """

    type: Literal["execute.result"] = "execute.result"
    tool_call_id: SafeStr
    content: SafeStr
    status: ExecuteStatus = "ok"
    artifact: ArtifactRef | None = None
    next_step_index: int | None = None


type JournalRecord = Annotated[
    SessionCreated
    | UserMessageRecord
    | RuntimeUpdate
    | LlmRequest
    | LlmResponse
    | AssistantMessage
    | StepStarted
    | StepCompleted
    | StepPending
    | StepUnconfirmed
    | ToolParked
    | ApprovalDecided
    | ApprovalSuperseded
    | TurnParkedRecord
    | TurnPaused
    | WakeConsumed
    | TurnDoneRecord
    | TurnFailedRecord
    | CancelRequested
    | CompactionRecord
    | ExecuteResultRecord,
    Field(discriminator="type"),
]
"""Discriminated union of every journal record type."""


# ---------------------------------------------------------------------------
# Client-safe stream events
# ---------------------------------------------------------------------------


class TextDelta(StreamEventBase):
    """Incremental assistant text chunk, tagged with its generation_id."""

    type: Literal["text.delta"] = "text.delta"
    generation_id: SafeStr
    delta: SafeStr


class TurnStartedEvent(StreamEventBase):
    """A user message started a run."""

    type: Literal["turn.started"] = "turn.started"
    run_id: SafeStr
    message_id: SafeStr | None = None
    text: SafeStr
    attachments: list[ArtifactRef] = []


class GenerationAborted(StreamEventBase):
    """A generation was aborted before completion; clients discard partial draft by id."""

    type: Literal["generation.aborted"] = "generation.aborted"
    generation_id: SafeStr
    reason: SafeStr | None = None


class ToolStartedEvent(StreamEventBase):
    """A host tool call was dispatched. Never contains arguments or results."""

    type: Literal["tool.started"] = "tool.started"
    step_key: SafeStr
    tool: SafeStr


class ToolCompletedEvent(StreamEventBase):
    """A host tool call settled (ok, error or unconfirmed)."""

    type: Literal["tool.completed"] = "tool.completed"
    step_key: SafeStr
    tool: SafeStr
    status: Literal["ok", "error", "unconfirmed"] = "ok"
    call_id: SafeStr | None = None


class ToolParkedEvent(StreamEventBase):
    """A tool call parked awaiting approval (client-safe summary, no args or state blob)."""

    type: Literal["tool.parked"] = "tool.parked"
    call_id: SafeStr
    step_key: SafeStr
    tool: SafeStr
    wake_id: SafeStr
    expires_at: SafeStr | None = None


class ApprovalRequestedEvent(StreamEventBase):
    """Client-renderable approval request: tool, args, scope and expiry."""

    type: Literal["approval.requested"] = "approval.requested"
    call_id: SafeStr
    step_key: SafeStr
    tool: SafeStr
    args: dict[str, Any]
    required_scope: SafeStr | None = None
    expires_at: SafeStr | None = None
    wake_id: SafeStr | None = None


class TurnDoneEvent(StreamEventBase):
    """Stream event mirroring turn.done."""

    type: Literal["turn.done"] = "turn.done"
    stop_reason: StopReason = "assistant"


class TurnParkedEvent(StreamEventBase):
    """Stream event mirroring turn.parked or turn.paused."""

    type: Literal["turn.parked"] = "turn.parked"
    reason: ParkReason
    wake_id: SafeStr
    wake_at: SafeStr | None = None
    call_id: SafeStr | None = None


class TurnFailedEvent(StreamEventBase):
    """Stream event mirroring turn.failed."""

    type: Literal["turn.failed"] = "turn.failed"
    error: SafeStr
    code: SafeStr | None = None


type ClientStreamEvent = Annotated[
    TurnStartedEvent
    | TextDelta
    | GenerationAborted
    | ToolStartedEvent
    | ToolCompletedEvent
    | ToolParkedEvent
    | ApprovalRequestedEvent
    | TurnDoneEvent
    | TurnParkedEvent
    | TurnFailedEvent,
    Field(discriminator="type"),
]
"""Discriminated union of client-safe stream events. Never contains private data."""


# ---------------------------------------------------------------------------
# Model client events (converted by the loop into generation-tagged stream events)
# ---------------------------------------------------------------------------


class ModelTextDelta(TaggedModel):
    """Text chunk emitted by a ModelClient, without a generation_id yet."""

    type: Literal["model.text_delta"] = "model.text_delta"
    text: SanitizedStr


class ModelGenerationAborted(TaggedModel):
    """ModelClient reports that a generation was aborted mid-stream."""

    type: Literal["model.generation_aborted"] = "model.generation_aborted"
    reason: SanitizedStr | None = None


type ModelEvent = Annotated[
    ModelTextDelta | ModelGenerationAborted,
    Field(discriminator="type"),
]
"""Discriminated union of events returned by ModelClient.complete()."""


# ---------------------------------------------------------------------------
# Input / outcome unions
# ---------------------------------------------------------------------------

type Input = Annotated[
    UserMessage | ApprovalDecision | ResumeDelay | Cancel,
    Field(discriminator="type"),
]
"""Discriminated union of all inputs accepted by drive()."""

type Outcome = Annotated[
    TurnDone | TurnParked | TurnFailed | SessionBusy | NoOp | InputRejected,
    Field(discriminator="type"),
]
"""Discriminated union of all outcomes returned by drive()."""


# ---------------------------------------------------------------------------
# Sandbox context and results
# ---------------------------------------------------------------------------


class ExecLimits(IrisModel):
    """Resource limits passed to a sandbox. Adapters map what they can enforce."""

    max_memory_bytes: int | None = None
    max_duration_ms: int | None = None
    max_recursion_depth: int | None = None


class SandboxContext(IrisModel):
    """Environment injected at Sandbox.open(): session id, host fn names and limits."""

    session_id: SafeStr
    host_functions: tuple[str, ...] = DEFAULT_HOST_FUNCTIONS
    limits: ExecLimits = ExecLimits()
    deadline_at: SafeStr | None = None
    """Invocation deadline as a timestamp; a pass MUST NOT run past it (SPEC §3.3)."""


class PendingHostCall(IrisModel):
    """A host call the sandbox paused on, identified by fn name, args and step_key.

    SPEC §2.7.
    """

    fn: SafeStr
    args: dict[str, Any]
    step_key: SafeStr


class Completed(SanitizingSource, TaggedModel):
    """Sandbox pass finished normally.

    SPEC §2.7.
    """

    untrusted_fields: ClassVar[tuple[str, ...]] = ("output", "stdout")

    type: Literal["completed"] = "completed"
    output: Any = None
    stdout: SanitizedStr = ""
    new_state_blob: bytes | None = None


class Parked(SanitizingSource, TaggedModel):
    """Sandbox paused at a host call (approval gate); state_blob is its snapshot.

    SPEC §2.7.
    """

    untrusted_fields: ClassVar[tuple[str, ...]] = ("stdout",)

    type: Literal["parked"] = "parked"
    pending_call: PendingHostCall
    state_blob: bytes | None = None
    stdout: SanitizedStr = ""


class Failed(SanitizingSource, TaggedModel):
    """Sandbox pass failed with an error message and captured stdout.

    SPEC §2.7.
    """

    untrusted_fields: ClassVar[tuple[str, ...]] = ("error", "stdout")

    type: Literal["failed"] = "failed"
    error: SanitizedStr
    stdout: SanitizedStr = ""
    state_blob: bytes | None = None


type SandboxResult = Annotated[
    Completed | Parked | Failed,
    Field(discriminator="type"),
]
"""Discriminated union returned by SandboxSession.execute()."""


# ---------------------------------------------------------------------------
# Journal / stream page models
# ---------------------------------------------------------------------------


class JournalRead(IrisModel):
    """Result of Journal.read(): ordered records plus the session's tail offset."""

    records: list[JournalRecord] = []
    tail_offset: int = 0


class AppendResult(IrisModel):
    """Result of Journal.append(): new tail, assigned record offsets, replay flag."""

    next_offset: int
    offsets: list[int] = []
    replayed: bool = False


class Rehydration(IrisModel):
    """Latest-compaction-anchored view: anchor (or None) plus tail records after it."""

    compaction: CompactionRecord | None = None
    records: list[JournalRecord] = []
    tail_offset: int = 0


class StreamPage(IrisModel):
    """One catch-up page from a StreamSink. `next_offset` is the resume cursor."""

    events: list[ClientStreamEvent] = []
    next_offset: int = 0
    up_to_date: bool = True
    closed: bool = False


LeaseToken = NewType("LeaseToken", str)
"""Opaque fenced lease token returned by Journal.acquire_lease()."""


# ---------------------------------------------------------------------------
# Type adapters and parse helpers
# ---------------------------------------------------------------------------

INPUT_ADAPTER: TypeAdapter[Input] = TypeAdapter(Input)
OUTCOME_ADAPTER: TypeAdapter[Outcome] = TypeAdapter(Outcome)
JOURNAL_RECORD_ADAPTER: TypeAdapter[JournalRecord] = TypeAdapter(JournalRecord)
STREAM_EVENT_ADAPTER: TypeAdapter[ClientStreamEvent] = TypeAdapter(ClientStreamEvent)
MODEL_EVENT_ADAPTER: TypeAdapter[ModelEvent] = TypeAdapter(ModelEvent)
SANDBOX_RESULT_ADAPTER: TypeAdapter[SandboxResult] = TypeAdapter(SandboxResult)
CHAT_MESSAGE_ADAPTER: TypeAdapter[ChatMessage] = TypeAdapter(ChatMessage)
CHAT_REQUEST_ADAPTER: TypeAdapter[ChatRequest] = TypeAdapter(ChatRequest)
CHAT_RESPONSE_ADAPTER: TypeAdapter[ChatResponse] = TypeAdapter(ChatResponse)
MANIFEST_ADAPTER: TypeAdapter[Manifest] = TypeAdapter(Manifest)


def _validate[T](adapter: TypeAdapter[T], data: object) -> T:
    """Validate JSON text/bytes or a Python object with a TypeAdapter.

    Args:
        adapter: TypeAdapter for the target union or model.
        data: JSON string/bytes or already-decoded Python data.

    Returns:
        The validated model instance.
    """
    if isinstance(data, (str, bytes, bytearray)):
        return adapter.validate_json(data)
    return adapter.validate_python(data)


def parse_input(data: object) -> Input:
    """Parse JSON text/bytes or a mapping into the tagged Input union."""
    return _validate(INPUT_ADAPTER, data)


def parse_outcome(data: object) -> Outcome:
    """Parse JSON text/bytes or a mapping into the tagged Outcome union."""
    return _validate(OUTCOME_ADAPTER, data)


def parse_record(data: object) -> JournalRecord:
    """Parse JSON text/bytes or a mapping into a JournalRecord variant."""
    return _validate(JOURNAL_RECORD_ADAPTER, data)


def parse_stream_event(data: object) -> ClientStreamEvent:
    """Parse JSON text/bytes or a mapping into a ClientStreamEvent variant."""
    return _validate(STREAM_EVENT_ADAPTER, data)


def parse_model_event(data: object) -> ModelEvent:
    """Parse JSON text/bytes or a mapping into a ModelEvent variant."""
    return _validate(MODEL_EVENT_ADAPTER, data)


def parse_sandbox_result(data: object) -> SandboxResult:
    """Parse JSON text/bytes or a mapping into a SandboxResult variant."""
    return _validate(SANDBOX_RESULT_ADAPTER, data)


def parse_chat_message(data: object) -> ChatMessage:
    """Parse JSON text/bytes or a mapping into a wire ChatMessage."""
    return _validate(CHAT_MESSAGE_ADAPTER, data)


def parse_chat_request(data: object) -> ChatRequest:
    """Parse JSON text/bytes or a mapping into a wire ChatRequest."""
    return _validate(CHAT_REQUEST_ADAPTER, data)


def parse_chat_response(data: object) -> ChatResponse:
    """Parse JSON text/bytes or a mapping into a wire ChatResponse."""
    return _validate(CHAT_RESPONSE_ADAPTER, data)


def parse_manifest(data: object) -> Manifest:
    """Parse JSON text/bytes or a mapping into a Manifest."""
    return _validate(MANIFEST_ADAPTER, data)


def dump_model(model: BaseModel) -> str:
    """Serialize a model to compact JSON text, omitting None optional fields."""
    return model.model_dump_json(exclude_none=True)


def to_jsonable(model: BaseModel) -> dict[str, Any]:
    """Dump a model to a JSON-native dict (full field set, including None values)."""
    return model.model_dump(mode="json")


def format_timestamp(moment: datetime) -> str:
    """Format an aware datetime as RFC 3339 UTC ending in Z (e.g. 2026-12-23T00:14:02Z).

    Args:
        moment: Timezone-aware datetime; naive datetimes are rejected.

    Returns:
        The UTC timestamp string.
    """
    if moment.tzinfo is None:
        msg = "format_timestamp requires a timezone-aware datetime"
        raise ValueError(msg)
    return moment.astimezone(UTC).isoformat().replace("+00:00", "Z")
