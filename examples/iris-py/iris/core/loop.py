"""The `drive()` state machine: lease, dispatch, run loop, execute passes, parking.

`drive(session_id, input, deps, budget, deadline_at)` is synchronous, never sleeps and
performs no I/O beyond the injected ports. One invocation is one step; waiting is
persisted state (`turn.parked` / `turn.paused`) and the host re-invokes `drive()` on a
wake, approval decision or new user message. See SPEC section 5.
"""

import base64
import contextlib
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import Enum
from typing import Any, Literal, Protocol, cast

from pydantic import TypeAdapter

from iris.core.bridge import (
    ABORT_ARTIFACT,
    ABORT_CANCELLED,
    ABORT_DEADLINE,
    ABORT_DELAY_PARK,
    ABORT_LEASE_LOST,
    ABORT_REPLAY_DIVERGED,
    ABORT_UNCONFIRMED,
    BridgeContext,
    JournalBridge,
    SessionLog,
)
from iris.core.canonical import (
    SanitizeMark,
    canonical_json,
    json_value,
    sanitize_json,
    sanitize_mark,
    sanitize_text,
    sha256_hex,
)
from iris.core.errors import (
    AbortPassError,
    ConflictError,
    IdempotentReplayError,
    JournalIntegrityError,
    LeaseError,
    ModelCallError,
    ParkExecutionError,
    UnsupportedAnchorError,
)
from iris.core.generation import LiveGeneration
from iris.core.interrupt import (
    abandoned_generation,
    answer_abandoned_calls,
    open_steps,
    pass_unconfirmed,
    step_index,
    unanswered_calls,
    unconfirm_in_flight,
)
from iris.core.manifest import diff_manifest, render_runtime_update
from iris.core.projection import project_to_messages
from iris.core.protocols import (
    ArtifactStore,
    Clock,
    IdGen,
    Journal,
    ModelClient,
    ModelResult,
    Sandbox,
    Scheduler,
    Summarizer,
    ToolRegistry,
)
from iris.core.spill import DEFAULT_INLINE_LIMIT_BYTES, cap_content, load_artifact
from iris.core.types import (
    COMPACTION_ANCHOR_VERSION,
    DEFAULT_HOST_FUNCTIONS,
    ApprovalDecided,
    ApprovalDecision,
    ApprovalRequestedEvent,
    ApprovalSuperseded,
    ArtifactRef,
    AssistantMessage,
    Cancel,
    CancelRequested,
    ChatMessage,
    ChatRequest,
    ClientStreamEvent,
    CompactionRecord,
    Completed,
    ExecBudget,
    ExecLimits,
    ExecuteResultRecord,
    ExecuteStatus,
    Failed,
    FunctionDef,
    GenerationAborted,
    Input,
    InputRejected,
    JournalRecord,
    LeaseToken,
    LlmRequest,
    LlmResponse,
    Manifest,
    NoOp,
    Outcome,
    Parked,
    ParkReason,
    Principal,
    ReplayDiverged,
    ResumeDelay,
    RunCounters,
    RuntimeUpdate,
    SafeStr,
    SandboxContext,
    SandboxResult,
    Sanitizing,
    SessionBusy,
    SessionCreated,
    StepCompleted,
    StepPending,
    StepStarted,
    StepUnconfirmed,
    ToolCall,
    ToolDef,
    ToolParked,
    ToolParkedEvent,
    TurnDone,
    TurnDoneEvent,
    TurnDoneRecord,
    TurnFailed,
    TurnFailedEvent,
    TurnFailedRecord,
    TurnParked,
    TurnParkedEvent,
    TurnParkedRecord,
    TurnPaused,
    TurnStartedEvent,
    Unconfirmed,
    Usage,
    UserMessage,
    UserMessageRecord,
    WakeConsumed,
    format_timestamp,
)

APPROVAL_DEFAULT_TTL_S = 24 * 60 * 60.0
DEFAULT_LEASE_PADDING_S = 5.0
"""Seconds a lease outlives `deadline_at` unless the host configures otherwise."""
EARLY_WAKE_TOLERANCE_S = 2.0
DEFAULT_MESSAGE_ID_HORIZON = 256
"""Accepted message ids carried past a compaction anchor for at-least-once dedupe."""
FORK_CLOSED = "fork_closed_inherited_run"
"""Error and code of the turn.failed that closes a run a fork inherited."""


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Wire model settings for the frozen request prefix."""

    model: str
    temperature: float | None = None
    max_tokens: int | None = None


class CompactionPolicy(Protocol):
    """Pluggable trigger deciding when to append a compaction record."""

    def should_compact(self, records: list[JournalRecord], messages: list[ChatMessage]) -> bool:
        """Return True when the projected history should be compacted."""
        ...


@dataclass(frozen=True, slots=True)
class TokenThresholdPolicy:
    """Compact when approximate projected tokens exceed a threshold."""

    threshold: int = 2000

    def should_compact(self, _records: list[JournalRecord], messages: list[ChatMessage]) -> bool:
        """Approximate tokens as characters / 4, stopping once the threshold is met."""
        chars = 0
        for message in messages:
            chars += len(message.content or "")
            for call in message.tool_calls or []:
                chars += len(call.function.arguments)
            if chars // 4 >= self.threshold:
                return True
        return chars // 4 >= self.threshold


@dataclass(frozen=True, slots=True)
class DriveDeps:
    """Every port and configuration value one `drive()` invocation needs."""

    journal: Journal
    sandbox: Sandbox
    registry: ToolRegistry
    model: ModelClient
    artifacts: ArtifactStore
    clock: Clock
    ids: IdGen
    summarizer: Summarizer | None = None
    scheduler: Scheduler | None = None
    system_prompt: str | None = None
    """The deployment's prompt; None names none, so a session keeps the one it has."""
    frozen_system_prompt: bool = False
    """Never take up a changed prompt: a session keeps the one it has."""
    model_config: ModelConfig = ModelConfig(model="mock/model")
    approval_ttl_s: float = APPROVAL_DEFAULT_TTL_S
    compaction_policy: CompactionPolicy | None = None
    message_id_horizon: int = DEFAULT_MESSAGE_ID_HORIZON
    audit_requests: bool = False
    """Also store each full wire request in the ArtifactStore."""
    agent_id: str | None = None
    crash_hook: Callable[[str, str], None] | None = None
    lease_padding_s: float = DEFAULT_LEASE_PADDING_S
    """Seconds the lease outlives `deadline_at` (SPEC §5.1, §3.1)."""
    allow_cross_tenant_approval: bool = False
    """Let an approver of another tenant decide a run (platform admins; SPEC §5.7)."""
    inline_limit_bytes: int = DEFAULT_INLINE_LIMIT_BYTES
    """Larger tool results and snapshots are stored as artifacts (SPEC §5.10)."""
    max_snapshot_bytes: int | None = None
    """A larger sandbox snapshot fails the run instead of parking it."""


@dataclass(frozen=True, slots=True)
class _Park:
    """The currently active park (approval, delay or deadline).

    SPEC §5.7.
    """

    reason: str
    wake_id: str
    wake_at: str | None
    call_id: str | None
    offset: int


@dataclass(frozen=True, slots=True)
class _State:
    """Derived session state from the latest compaction anchor plus tail records.

    `counters` are the open run's cumulative budget counters, seeded from the
    compaction anchor so they survive compaction.

    SPEC §5.1.
    """

    announced: Manifest
    open_run: str | None
    park: _Park | None
    cancelled: bool
    counters: RunCounters = field(default_factory=RunCounters)
    prompt: str | None = None
    """The system prompt last recorded for the session."""


@dataclass(frozen=True, slots=True)
class _PendingCall:
    """An execute tool call with no execute.result yet."""

    assistant: AssistantMessage
    call: ToolCall


@dataclass(slots=True)
class _StateTracker:
    """Incremental fold of tail records into _State.

    The session state is derived once at entry and then updated only from newly
    appended records, so a drive never refolds the whole rehydrated log per loop
    iteration.

    SPEC §5.1.
    """

    announced: Manifest
    open_run: str | None
    park: _Park | None
    cancelled: bool
    prompt: str | None = None
    llm_turns: int = 0
    cost_usd: float = 0.0
    delay_parks: int = 0
    attempts: dict[str, int] = field(default_factory=dict)
    deadline_pauses: int = 0
    index: int = 0
    generation_turns: dict[str, int] = field(default_factory=dict)
    responded_turns: set[int] = field(default_factory=set)

    @classmethod
    def from_anchor(
        cls, anchor: CompactionRecord | None, records: list[JournalRecord]
    ) -> "_StateTracker":
        """Seed from a compaction anchor (manifest, prompt, counters) and fold the tail."""
        tracker = cls(
            announced=anchor.manifest_snapshot if anchor is not None else Manifest(),
            # The anchor is written mid-run, so it names the run even with an empty tail.
            open_run=anchor.run_id if anchor is not None else None,
            park=None,
            cancelled=False,
            prompt=anchor.system_prompt if anchor is not None else None,
        )
        if anchor is not None and anchor.run_counters is not None:
            tracker._load(anchor.run_counters)
        tracker.update(records)
        return tracker

    def update(self, records: list[JournalRecord]) -> _State:
        """Fold records appended since the last update and return the current state."""
        for record in records[self.index :]:
            self._fold(record)
        self.index = len(records)
        return self.state()

    def state(self) -> _State:
        """Snapshot the folded state (one small model built per loop iteration)."""
        return _State(
            announced=self.announced,
            open_run=self.open_run,
            park=self.park,
            cancelled=self.cancelled,
            prompt=self.prompt,
            counters=RunCounters(
                llm_turns=self.llm_turns,
                cost_usd=self.cost_usd,
                delay_parks=self.delay_parks,
                attempts=dict(self.attempts),
                deadline_pauses=self.deadline_pauses,
            ),
        )

    def _load(self, counters: RunCounters) -> None:
        """Replace the folded counters from a checkpoint record."""
        self.llm_turns = counters.llm_turns
        self.cost_usd = counters.cost_usd
        self.delay_parks = counters.delay_parks
        self.attempts = dict(counters.attempts)
        self.deadline_pauses = counters.deadline_pauses

    def _reset(self) -> None:
        """Start counting a new run."""
        self.llm_turns = 0
        self.cost_usd = 0.0
        self.delay_parks = 0
        self.attempts = {}
        self.deadline_pauses = 0
        self.generation_turns = {}
        self.responded_turns = set()

    def _fold(self, record: JournalRecord) -> None:
        """Apply one record to manifest, prompt, run, park, cancel and counter state."""
        self.announced = _announced_after(self.announced, record)
        self.prompt = _prompt_after(self.prompt, record)
        if isinstance(record, UserMessageRecord):
            self.open_run, self.park, self.cancelled = record.run_id, None, False
            self._reset()
            return
        if isinstance(record, (TurnDoneRecord, TurnFailedRecord)):
            if self.open_run is None or record.run_id in (None, self.open_run):
                self.open_run, self.park, self.cancelled = None, None, False
            return
        self.park = _park_after(self.park, record)
        if isinstance(record, CancelRequested) and self.open_run is not None:
            self.cancelled = True
        self.open_run = _run_after(self.open_run, record)
        self._fold_counters(record)

    def _fold_response(self, record: LlmResponse) -> None:
        """Count the response's turn once (retries of a turn share it) and add its cost."""
        turn = self.generation_turns.get(record.generation_id)
        if turn is None:
            self.llm_turns += 1
        elif turn not in self.responded_turns:
            self.responded_turns.add(turn)
            self.llm_turns += 1
        cost = record.cost_usd if math.isfinite(record.cost_usd) else math.inf
        self.cost_usd += max(cost, 0.0)
        self.deadline_pauses = 0

    def _fold_counters(self, record: JournalRecord) -> None:
        """Accumulate per-run budget counters in place, honoring anchor checkpoints."""
        if isinstance(record, CompactionRecord) and record.run_counters is not None:
            self._load(record.run_counters)
        elif isinstance(record, LlmRequest):
            if record.turn is not None:
                key = str(record.turn)
                self.attempts[key] = max(self.attempts.get(key, 0), record.attempt)
                self.generation_turns[record.generation_id] = record.turn
        elif isinstance(record, LlmResponse):
            self._fold_response(record)
        elif isinstance(record, TurnParkedRecord) and record.reason == "delay":
            self.delay_parks += 1
        elif isinstance(record, TurnPaused):
            self.deadline_pauses += 1
        elif isinstance(record, StepCompleted) and record.tool is not None:
            return  # answered without dispatch: not progress (SPEC §5.4)
        elif isinstance(record, (StepCompleted, StepUnconfirmed, StepPending, ExecuteResultRecord)):
            self.deadline_pauses = 0


@dataclass(slots=True)
class _Drive:
    """Shared context threaded through one drive() invocation.

    SPEC §5.1.
    """

    log: SessionLog
    deps: DriveDeps
    budget: ExecBudget
    deadline_at: datetime | None
    session_id: str
    anchor: CompactionRecord | None = None
    tracker: _StateTracker | None = None
    principals: dict[str, Principal] | None = None
    call_seq: int | None = None
    """Number of the next tool-call id, once something needed it."""
    anchor_index: int | None = None
    reported_aborts: set[str] = field(default_factory=set)
    """Generations this invocation already followed with `generation.aborted`."""

    def principal(self, run_id: str) -> Principal:
        """Cached principal of a run (from its user.message record or the anchor)."""
        cache = self.principals if self.principals is not None else {}
        self.principals = cache
        if run_id not in cache:
            found = _run_principal(self, run_id)
            cache[run_id] = found or _principal(self.log.user_messages, run_id)
        return cache[run_id]


# --------------------------------------------------------------------------- entry


_SAFE_STR = TypeAdapter(SafeStr)


def lease_ttl_s(now: datetime, deadline_at: datetime | None, padding_s: float) -> float:
    """Lifetime of the lease drive() takes: past the deadline by `padding_s`."""
    if deadline_at is None:
        return 300.0
    return max((deadline_at - now).total_seconds(), 0.0) + padding_s


def drive(
    session_id: str,
    input: Input,  # noqa: A002  # name fixed by the SPEC signature
    deps: DriveDeps,
    budget: ExecBudget | None = None,
    deadline_at: datetime | None = None,
) -> Outcome:
    """Run one synchronous step of the iris state machine.

    Acquires the fenced session lease, rehydrates from the latest compaction,
    dispatches `input`, then runs LLM turns and execute passes until the run
    finishes, parks or fails. Never sleeps, never owns timers.

    Args:
        session_id: Durable session to drive.
        input: Tagged Input union member (user message, approval, wake, cancel).
        deps: Ports and configuration for this invocation.
        budget: Execution budget; ExecBudget defaults when omitted.
        deadline_at: Optional aware UTC deadline after which the turn pauses.

    Returns:
        A TurnDone, TurnParked, TurnFailed, SessionBusy, NoOp or InputRejected outcome.

    Raises:
        pydantic.ValidationError: The session id contains NUL or a lone surrogate
            (the edge adapter maps invalid input to a 400 before calling drive).

    SPEC §5.1.
    """
    session_id = _SAFE_STR.validate_python(session_id)
    effective_budget = budget if budget is not None else ExecBudget()
    now = deps.clock.now()
    ttl_s = lease_ttl_s(now, deadline_at, deps.lease_padding_s)
    try:
        token = deps.journal.acquire_lease(session_id, ttl_s, now)
    except LeaseError:
        return SessionBusy(session_id=session_id, reason="lease_held")
    try:
        return _drive_locked(
            session_id, input, deps, effective_budget, deadline_at, lease_token=token
        )
    except ConflictError as exc:
        return SessionBusy(
            session_id=session_id, reason=f"conflict:{exc.expected_offset}!={exc.actual_offset}"
        )
    except IdempotentReplayError as exc:
        # The key carries the lease token, so a payload mismatch is never a lost lease.
        raise JournalIntegrityError(
            session_id, "an append reused its idempotency key with a different payload"
        ) from exc
    except LeaseError:
        return SessionBusy(session_id=session_id, reason="lease_lost")
    finally:
        # Callers treat release errors as benign (SPEC §3.1): the lease expires by itself.
        with contextlib.suppress(Exception):
            deps.journal.release_lease(session_id, token)


def _drive_locked(  # noqa: PLR0913  # session identity + deps + budget + deadline + lease
    session_id: str,
    user_input: Input,
    deps: DriveDeps,
    budget: ExecBudget,
    deadline_at: datetime | None,
    *,
    lease_token: LeaseToken,
) -> Outcome:
    """Body of drive() while the lease is held.

    SPEC §5.1.
    """
    now = deps.clock.now()
    now_ts = format_timestamp(now)
    rehydration = deps.journal.read_from_latest_compaction(session_id)
    log = SessionLog(
        deps.journal,
        session_id=session_id,
        lease_token=lease_token,
        records=list(rehydration.records),
        tail_offset=rehydration.tail_offset,
        now_ts=now_ts,
    )
    anchor = rehydration.compaction
    if anchor is not None and not _readable(anchor):
        raise UnsupportedAnchorError(session_id, anchor.anchor_version)
    empty = anchor is None and not rehydration.records and rehydration.tail_offset == 0
    if empty and not isinstance(user_input, UserMessage):
        return NoOp(session_id=session_id, reason="unknown_session")
    tracker = _StateTracker.from_anchor(anchor, log.records)
    state = tracker.state()
    log.run_id = state.open_run
    context = _Drive(
        log,
        deps,
        budget,
        deadline_at,
        session_id,
        anchor,
        tracker=tracker,
    )
    if _inherits_open_run(context, state):
        refusal = _fork_refusal(context, user_input)
        if refusal is not None:
            return refusal
        _close_inherited_run(context, state)
    state = tracker.update(log.records)
    log.run_id = state.open_run
    outcome = _dispatch_input(context, state, user_input, now)
    if outcome is not None:
        return _announce_park(outcome, state.park)
    return _run_loop(context)


def _readable(anchor: CompactionRecord) -> bool:
    """True for the current anchor version carrying everything that version promises."""
    return (
        anchor.anchor_version == COMPACTION_ANCHOR_VERSION
        and anchor.system_prompt is not None
        and anchor.next_call_seq is not None
    )


def _announce_park(outcome: Outcome, park: _Park | None) -> Outcome:
    """Put the active park on a NoOp (which appended nothing, so it still holds)."""
    if not isinstance(outcome, NoOp) or park is None:
        return outcome
    return NoOp(
        session_id=outcome.session_id,
        reason=outcome.reason,
        park_reason=cast("ParkReason", park.reason),
        wake_id=park.wake_id,
        wake_at=park.wake_at,
    )


# --------------------------------------------------------------------------- state


def _announced_after(announced: Manifest, record: JournalRecord) -> Manifest:
    """Update the announced manifest from session.created / runtime.update records."""
    if isinstance(record, SessionCreated):
        return record.manifest
    if isinstance(record, RuntimeUpdate):
        return record.announced_manifest
    return announced


def _prompt_after(prompt: str | None, record: JournalRecord) -> str | None:
    """Update the recorded system prompt from session.created / runtime.update records."""
    if isinstance(record, (SessionCreated, RuntimeUpdate)) and record.system_prompt is not None:
        return record.system_prompt
    return prompt


def _run_after(open_run: str | None, record: JournalRecord) -> str | None:
    """Recover an open run from mid-run records after a compaction cut."""
    if open_run is not None or record.run_id is None or record.run_id == "":
        return open_run
    mid_run = (
        LlmRequest,
        AssistantMessage,
        StepStarted,
        StepPending,
        StepUnconfirmed,
        ToolParked,
    )
    if isinstance(record, mid_run) or record.type in ("turn.parked", "turn.paused"):
        return record.run_id
    return open_run


def _park_after(park: _Park | None, record: JournalRecord) -> _Park | None:
    """Apply one record to the active park fence."""
    if isinstance(record, (TurnParkedRecord, TurnPaused)):
        return _Park(
            reason=record.reason,
            wake_id=record.wake_id,
            wake_at=getattr(record, "wake_at", None),
            call_id=getattr(record, "call_id", None),
            offset=record.offset or 0,
        )
    if isinstance(record, WakeConsumed):
        return None if park and park.wake_id == record.wake_id else park
    if isinstance(record, (ApprovalDecided, ApprovalSuperseded)):
        return None if park and park.call_id == record.call_id else park
    if isinstance(record, (CancelRequested, UserMessageRecord, TurnDoneRecord, TurnFailedRecord)):
        return None
    return park


# --------------------------------------------------------------------------- dispatch


def _dispatch_input(d: _Drive, state: _State, user_input: Input, now: datetime) -> Outcome | None:
    """Handle the incoming input; return an Outcome or None to enter the run loop.

    SPEC §5.2.
    """
    # An anchor at the tail leaves no records to rehydrate; the session still exists.
    if d.anchor is None and not d.log.records and isinstance(user_input, UserMessage):
        return _start_session(d, user_input)
    if isinstance(user_input, UserMessage):
        return _on_user_message(d, state, user_input)
    if isinstance(user_input, ResumeDelay):
        return _on_resume_delay(d, state, user_input, now)
    if isinstance(user_input, ApprovalDecision):
        return _on_approval(d, state, user_input, now)
    return _on_cancel(d, state, user_input)


def _start_session(d: _Drive, message: UserMessage) -> None:
    """Create the session and its first run in one atomic append.

    SPEC §5.2.
    """
    run_id = d.deps.ids.new_id("run")
    d.log.run_id = run_id
    created = SessionCreated(
        session_id=d.session_id,
        manifest=d.deps.registry.manifest(),
        system_prompt=d.deps.system_prompt or "",
        principal=message.principal,
        model=d.deps.model_config.model,
        agent_id=d.deps.agent_id,
    )
    record = UserMessageRecord(
        principal=message.principal,
        text=message.text,
        attachments=message.attachments,
        run_id=run_id,
        message_id=message.message_id,
        session_id=d.session_id,
        sanitized=message.mark.sanitized,
        raw_sha256=message.mark.raw_sha256,
    )
    d.log.append([created, record], [_turn_started(run_id, message)], key="session.start")


def _turn_started(run_id: str, message: UserMessage) -> TurnStartedEvent:
    """Stream event committed with the user.message that starts a run."""
    return TurnStartedEvent(
        run_id=run_id,
        message_id=message.message_id,
        text=message.text,
        attachments=message.attachments,
    )


class _NotADuplicate(Enum):
    """Sentinel type: the message_id has not been accepted before."""

    TOKEN = 0


_NOT_A_DUPLICATE = _NotADuplicate.TOKEN


def _on_user_message(d: _Drive, state: _State, message: UserMessage) -> Outcome | None:
    """Supersede any park, then append the new user message with a fresh run.

    At-least-once delivery is handled here, for messages with a message_id only
    (without one every message starts a new run):
      - a redelivery of the message that owns an open run with no park (the previous
        worker crashed mid-pass) resumes that run instead of starting a new one;
      - a redelivery of the message that owns a deadline-paused run resumes it and
        retires the pause's wake, so a scheduled continuation becomes stale;
      - any other redelivery of an accepted message_id is a NoOp. In particular an
        approval or delay park is waiting on its decision or wake: resuming it would
        execute the same step again and park it twice.

    SPEC §5.2.
    """
    if message.message_id is not None:
        duplicate = _on_duplicate_message(d, state, message.message_id)
        if duplicate is not _NOT_A_DUPLICATE:
            return duplicate
    records: list[JournalRecord] = []
    park = state.park
    if park is not None and park.reason == "approval" and park.call_id is not None:
        records.append(ApprovalSuperseded(call_id=park.call_id, reason="user_message"))
    elif park is not None:
        records.append(WakeConsumed(wake_id=park.wake_id, reason="superseded"))
    run_id = d.deps.ids.new_id("run")
    events: list[ClientStreamEvent] = []
    if state.open_run is not None:
        abandoned, events = _end_early(d, state.open_run, "superseded")
        records.extend(abandoned)
    records.append(
        UserMessageRecord(
            principal=message.principal,
            text=message.text,
            attachments=message.attachments,
            run_id=run_id,
            message_id=message.message_id,
            session_id=d.session_id,
            sanitized=message.mark.sanitized,
            raw_sha256=message.mark.raw_sha256,
        )
    )
    records.extend(_prompt_update(d, state))
    d.log.run_id = run_id
    events.append(_turn_started(run_id, message))
    d.log.append(records, events, key=f"user.message:{run_id}")
    return None


def _prompt_update(d: _Drive, state: _State) -> list[RuntimeUpdate]:
    """The record that takes up a changed prompt, with any manifest change in it.

    Only a message that starts a run appends it, so a run keeps its prompt.

    SPEC §5.2.
    """
    prompt = d.deps.system_prompt
    if d.deps.frozen_system_prompt or prompt is None or prompt == state.prompt:
        return []
    return [_manifest_update(state.announced, d.deps.registry.manifest(), prompt)]


def _on_duplicate_message(
    d: _Drive, state: _State, message_id: str
) -> Outcome | _NotADuplicate | None:
    """Classify a message_id: unseen, resume of its run (None) or NoOp.

    SPEC §5.2.
    """
    park = state.park
    resumable_run = state.open_run if park is None or park.reason == "deadline" else None
    for record in d.log.user_messages:
        if record.message_id == message_id:
            if resumable_run is None or record.run_id != resumable_run:
                return _noop(d, "duplicate_message")
            return _resume_redelivered(d, park)
    anchor = d.anchor
    if anchor is None or (
        message_id != anchor.open_run_message_id and message_id not in anchor.recent_message_ids
    ):
        return _NOT_A_DUPLICATE
    # Compacted mid-run: only the id recorded as the anchor's open run resumes it.
    owns_run = (
        resumable_run is not None
        and anchor.run_id == resumable_run
        and anchor.open_run_message_id == message_id
    )
    return _resume_redelivered(d, park) if owns_run else _noop(d, "duplicate_message")


def _resume_redelivered(d: _Drive, park: _Park | None) -> None:
    """Retire a deadline pause's wake before a redelivery resumes its run."""
    if park is not None:
        _consume_deadline_wake(d, park)


def _consume_deadline_wake(d: _Drive, park: _Park) -> None:
    """Journal that a deadline pause was resumed; its wake_id is stale from now on."""
    d.log.append([WakeConsumed(wake_id=park.wake_id, reason="deadline")], key="wake.deadline")


def _noop(d: _Drive, reason: str) -> NoOp:
    """Build a NoOp outcome for this session."""
    return NoOp(session_id=d.session_id, reason=reason)


def _parse_ts(value: str | None) -> datetime | None:
    """Parse an RFC 3339 timestamp; one without a timezone is read as UTC."""
    if value is None or value == "":
        return None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return None
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def _on_resume_delay(d: _Drive, state: _State, wake: ResumeDelay, now: datetime) -> Outcome | None:
    """Validate a wake_id against the active park and consume or re-park it.

    SPEC §5.7.
    """
    park = state.park
    if state.open_run is None:
        return _noop(d, "stale_wake")
    if park is None:
        return _recover_wake(d, state.open_run, wake)
    if park.wake_id != wake.wake_id:
        return _noop(d, "stale_wake")
    return _resume_park(d, park, now)


def _resume_park(d: _Drive, park: _Park, now: datetime) -> Outcome | None:
    """Consume a matching wake for an approval, delay or deadline park.

    SPEC §5.7.
    """
    if park.reason == "approval":
        return _resume_approval_wake(d, park, now)
    if park.reason == "delay":
        wake_at = _parse_ts(park.wake_at)
        if wake_at is not None and wake_at - now > timedelta(seconds=EARLY_WAKE_TOLERANCE_S):
            return TurnParked(
                reason="delay",
                wake_id=park.wake_id,
                wake_at=park.wake_at,
                session_id=d.session_id,
            )
        d.log.append([WakeConsumed(wake_id=park.wake_id, reason="delay")], key="wake.delay")
        return None
    _consume_deadline_wake(d, park)
    return None


def _resume_approval_wake(d: _Drive, park: _Park, now: datetime) -> Outcome | None:
    """A wake for an approval park only matters once the approval expired.

    SPEC §5.7.
    """
    expires = _parse_ts(park.wake_at)
    if expires is None or now < expires:
        return TurnParked(
            reason="approval",
            wake_id=park.wake_id,
            wake_at=park.wake_at,
            call_id=park.call_id,
            session_id=d.session_id,
        )
    d.log.append(
        [
            ApprovalDecided(
                call_id=park.call_id or "",
                decision="rejected",
                decided_at=format_timestamp(now),
                reason="expired",
            )
        ],
        key="approval.expired",
    )
    return None


def _on_approval(
    d: _Drive, state: _State, decision: ApprovalDecision, now: datetime
) -> Outcome | None:
    """Validate, authorize and record an approval decision.

    SPEC §5.7.
    """
    park = state.park
    if park is None:
        run_id = state.open_run
        if run_id is None or not _recovers_decision(d, run_id, decision.call_id):
            return _noop(d, "stale_approval")
        return None
    if park.reason != "approval" or park.call_id != decision.call_id or state.open_run is None:
        return _noop(d, "stale_approval")
    expires = _parse_ts(park.wake_at)
    if expires is not None and now >= expires:
        d.log.append(
            [
                ApprovalDecided(
                    call_id=decision.call_id,
                    decision="rejected",
                    decided_at=format_timestamp(now),
                    reason="expired",
                )
            ],
            key="approval.expired",
        )
        return None
    forbidden = _approval_forbidden(d, state.open_run, decision)
    if forbidden is not None:
        return forbidden
    d.log.append(
        [
            ApprovalDecided(
                call_id=decision.call_id,
                decision="approved" if decision.approved else "rejected",
                decided_at=format_timestamp(now),
                approver=decision.approver,
                reason=decision.reason,
                sanitized=decision.mark.sanitized,
                raw_sha256=decision.mark.raw_sha256,
            )
        ],
        key=f"approval:{decision.call_id}",
    )
    return None


def _approval_forbidden(d: _Drive, run_id: str, decision: ApprovalDecision) -> InputRejected | None:
    """Reject an approver of another tenant or without the tool's required scope.

    The run's tenant is that of its `user.message` principal (the anchor's
    `open_run_principal` when the message is compacted away). A run whose tenant is
    unknown fails closed.

    SPEC §5.7.
    """
    if not d.deps.allow_cross_tenant_approval:
        owner = _run_principal(d, run_id)
        if owner is None or owner.tenant_id != decision.approver.tenant_id:
            return InputRejected(code="forbidden", error="tenant_mismatch", session_id=d.session_id)
    parked = d.log.tool_parked.get(decision.call_id)
    required = parked.required_scope if parked is not None else None
    if required is not None and required not in decision.approver.scopes:
        return InputRejected(
            code="forbidden", error="approver lacks required scope", session_id=d.session_id
        )
    return None


def _recover_wake(d: _Drive, run_id: str, wake: ResumeDelay) -> Outcome | None:
    """At-least-once: recover from a worker that died after the wait was cleared.

    A wake whose approval park was cleared by a committed decision recovers the
    run like the redelivered decision does. A consumed delay or deadline wake
    resumes the open, unparked run only while it belongs to the run's most recent
    park, so a replayed wake of an earlier pause never attaches to a later one.
    Nothing is appended for the repeat.

    SPEC §5.7.
    """
    parked = d.log.tool_parked_by_wake.get(wake.wake_id)
    if parked is not None:
        if not _recovers_decision(d, run_id, parked.call_id):
            return _noop(d, "stale_wake")
        return None
    if _latest_wake_id(d, run_id) != wake.wake_id:
        return _noop(d, "stale_wake")
    return None


def _latest_wake_id(d: _Drive, run_id: str) -> str | None:
    """Wake id of the run's most recent park or pause.

    A park behind a compaction anchor is named by the anchor.
    """
    for record in reversed(d.log.records):
        if isinstance(record, (TurnParkedRecord, TurnPaused)) and record.run_id == run_id:
            return record.wake_id
    if d.anchor is None or d.anchor.run_id != run_id:
        return None
    return d.anchor.open_run_wake_id


def _recovers_decision(d: _Drive, run_id: str, call_id: str) -> bool:
    """True when `call_id` is the decided call of the run's latest approval park.

    The caller has already established that the run is open and unparked, so the
    worker died after the decision committed. A decision of an earlier park or of
    another run never qualifies, and neither does one whose execute call already has
    its `execute.result`: that decision was served. A park behind a compaction
    anchor is named by the anchor, so no full read is needed.

    SPEC §5.2.
    """
    for park in reversed(d.log.turn_parks):
        if park.reason == "approval" and park.run_id == run_id:
            return (
                park.call_id == call_id
                and call_id in d.log.approval_decisions
                and not _answered_since(d.log, park.offset or 0)
            )
    return _anchored_approval(d, run_id) == call_id


def _answered_since(log: SessionLog, offset: int) -> bool:
    """True when an `execute.result` was journaled after `offset`.

    Calls of one assistant message are answered in order, so the first result after
    an approval park answers the call that parked.
    """
    for record in reversed(log.records):
        if (record.offset or 0) <= offset:
            return False
        if isinstance(record, ExecuteResultRecord):
            return True
    return False


def _anchored_approval(d: _Drive, run_id: str) -> str | None:
    """Latest approval call of a run as carried by the anchor, while its call is unanswered."""
    if d.anchor is None or d.anchor.run_id != run_id:
        return None
    if _answered_since(d.log, d.anchor.offset or 0):
        return None
    return d.anchor.open_run_approval_call_id


def _latest_approval_call(d: _Drive, run_id: str) -> str | None:
    """Call id of the run's latest approval park whose execute call is unanswered.

    Only that call can still be recovered, so an answered one is not carried into
    the next anchor.
    """
    for park in reversed(d.log.turn_parks):
        if park.reason == "approval" and park.run_id == run_id:
            return None if _answered_since(d.log, park.offset or 0) else park.call_id
    return _anchored_approval(d, run_id)


# --------------------------------------------------------------------------- fork


def _run_origin(d: _Drive, run_id: str) -> str | None:
    """Session the run was started in (another one for a run a fork inherited).

    A `user.message` without `session_id` falls back to the session id of the log's
    `session.created`: a fork's log starts with its parent's, so the run reads as
    inherited, never as the fork's own.

    SPEC §5.8.
    """
    for record in reversed(d.log.user_messages):
        if record.run_id == run_id:
            return record.session_id or _created_session_id(d)
    if d.anchor is not None and d.anchor.run_id == run_id:
        return d.anchor.open_run_session_id
    return None


def _created_session_id(d: _Drive) -> str | None:
    """Session id on the log's `session.created` record, when it is rehydrated."""
    for record in d.log.records:
        if isinstance(record, SessionCreated):
            return record.session_id
    return None


def _inherits_open_run(d: _Drive, state: _State) -> bool:
    """True when the open run was started in another session (this one is a fork)."""
    run_id = state.open_run
    return run_id is not None and _run_origin(d, run_id) not in (None, d.session_id)


def _fork_refusal(d: _Drive, user_input: Input) -> NoOp | None:
    """The NoOp for an input that cannot act on a fork's inherited run, or None.

    A fork owns no active wait, so a wake, a decision, a cancel and a redelivered
    message_id change nothing and write nothing. Only a new user message closes the
    inherited run. The NoOp does not announce the parent's park.

    SPEC §5.8.
    """
    if isinstance(user_input, UserMessage):
        if user_input.message_id is not None and _accepted_message_id(d, user_input.message_id):
            return _noop(d, "duplicate_message")
        return None
    if isinstance(user_input, ResumeDelay):
        return _noop(d, "stale_wake")
    if isinstance(user_input, ApprovalDecision):
        return _noop(d, "stale_approval")
    return _noop(d, "idle")


def _accepted_message_id(d: _Drive, message_id: str) -> bool:
    """True when a user.message with this id is in the tail or the anchor's horizon."""
    if any(record.message_id == message_id for record in d.log.user_messages):
        return True
    anchor = d.anchor
    return anchor is not None and (
        message_id == anchor.open_run_message_id or message_id in anchor.recent_message_ids
    )


def _close_inherited_run(d: _Drive, state: _State) -> None:
    """Close a run a fork inherited mid-flight, without executing any of it.

    The parent session still owns that run, so the fork supersedes its approvals,
    retires its wake and answers its unfinished execute calls in one append.

    SPEC §5.8.
    """
    run_id = state.open_run
    if run_id is None:
        return
    abandoned, events = unconfirm_in_flight(d.log, d.deps.registry, run_id)
    marked = {record.step_key: record.unconfirmed for record in abandoned}
    records: list[JournalRecord] = [*abandoned]
    records.extend(
        ApprovalSuperseded(call_id=parked.call_id, reason="fork_parent_in_flight")
        for parked in d.log.tool_parked.values()
        if parked.run_id == run_id and not _settled(d.log, parked.step_key)
    )
    park = state.park
    if park is not None and park.reason != "approval":
        records.append(WakeConsumed(wake_id=park.wake_id, reason="fork_parent_in_flight"))
    records.extend(
        ExecuteResultRecord(
            tool_call_id=call.id,
            content=canonical_json(_forked_result(d.log, call.id, marked)),
            status="error",
        )
        for call in unanswered_calls(d.log, run_id)
    )
    records.append(TurnFailedRecord(error=FORK_CLOSED, code=FORK_CLOSED))
    events.append(TurnFailedEvent(error=FORK_CLOSED, code=FORK_CLOSED))
    d.log.append(records, events, key="fork.close")


def _settled(log: SessionLog, step_key: str) -> bool:
    """True when the step has a terminal record."""
    return any(
        isinstance(record, (StepCompleted, StepUnconfirmed))
        for record in log.step_records.get(step_key, [])
    )


def _close_run(
    d: _Drive,
    run_id: str | None,
    terminal: TurnDoneRecord | TurnFailedRecord,
    key: str,
    before: Sequence[JournalRecord] = (),
) -> None:
    """Append a run's turn.done / turn.failed, leaving no unsafe step unmarked."""
    abandoned, events = unconfirm_in_flight(d.log, d.deps.registry, run_id)
    event = (
        TurnDoneEvent(stop_reason=terminal.stop_reason)
        if isinstance(terminal, TurnDoneRecord)
        else TurnFailedEvent(error=terminal.error, code=terminal.code)
    )
    d.log.append([*before, *abandoned, terminal], [*events, event], key=key)


def _forked_result(
    log: SessionLog, pass_id: str, marked: dict[str, Unconfirmed]
) -> dict[str, object]:
    """Tool result of a call the parent had in flight, naming its unfinished steps."""
    in_flight: list[dict[str, object]] = []
    for step_key, records in open_steps(log, pass_id):
        tools = [
            record.tool
            for record in records
            if isinstance(record, (StepStarted, StepPending, StepUnconfirmed, ToolParked))
        ]
        stored = [r.unconfirmed for r in records if isinstance(r, StepUnconfirmed)]
        unconfirmed = stored[-1] if stored else marked.get(step_key)
        entry = {} if unconfirmed is None else unconfirmed.model_dump(mode="json")
        in_flight.append({**entry, "step_key": step_key, "tool": tools[-1]})
    return {
        "status": "superseded",
        "code": "forked_in_flight",
        "detail": (
            "The parent session had this call in flight when it was forked. It is not run "
            "here, and nothing the parent did has been rolled back."
        ),
        "in_flight": in_flight,
    }


def _on_cancel(d: _Drive, state: _State, cancel: Cancel) -> Outcome | None:
    """Cancel a parked or open run: fence the park and finish the run.

    SPEC §5.2.
    """
    if (state.park is None and state.open_run is None) or cancel.run_id not in (
        None,
        state.open_run,
    ):
        return NoOp(session_id=d.session_id, reason="idle")
    request = CancelRequested(
        principal=cancel.principal,
        reason=cancel.reason,
        sanitized=cancel.mark.sanitized,
        raw_sha256=cancel.mark.raw_sha256,
    )
    return _cancel_run(d, state, "cancel", [request])


def _end_early(
    d: _Drive, run_id: str, status: Literal["cancelled", "superseded"]
) -> tuple[list[JournalRecord], list[ClientStreamEvent]]:
    """What a run ended before its answer leaves behind, for every way of ending it.

    SPEC §5.2.
    """
    records, events = answer_abandoned_calls(
        d.log,
        d.deps.registry,
        d.deps.artifacts,
        d.budget.max_output_bytes,
        run_id,
        status,
    )
    return records, [*abandoned_generation(d.log, run_id, d.reported_aborts), *events]


def _cancel_run(
    d: _Drive, state: _State, key: str, before: Sequence[JournalRecord] = ()
) -> TurnDone:
    """Append the end of a cancelled run: by the Cancel input or by the run's flag."""
    records: list[JournalRecord] = [*before]
    park = state.park
    if park is not None and park.reason == "approval" and park.call_id is not None:
        records.append(ApprovalSuperseded(call_id=park.call_id, reason="cancel"))
    elif park is not None:
        records.append(WakeConsumed(wake_id=park.wake_id, reason="cancel"))
    events: list[ClientStreamEvent] = []
    if state.open_run is not None:
        abandoned, events = _end_early(d, state.open_run, "cancelled")
        records.extend(abandoned)
    d.log.append(
        [*records, TurnDoneRecord(stop_reason="cancelled")],
        [*events, TurnDoneEvent(stop_reason="cancelled")],
        key=key,
    )
    return TurnDone(stop_reason="cancelled", session_id=d.session_id)


def _cancel_requested(d: _Drive, run_id: str) -> bool:
    """True when the run's cancel flag is set (SPEC §3.1)."""
    return d.deps.journal.cancel_requested(d.session_id, run_id)


def _cancel_if_flagged(d: _Drive) -> TurnDone | None:
    """End the open run when its cancel flag is set, else None."""
    if d.tracker is None:
        return None
    state = d.tracker.update(d.log.records)
    if state.open_run is None or not _cancel_requested(d, state.open_run):
        return None
    request = CancelRequested(principal=None, reason=None)
    return _cancel_run(d, state, "cancel.flag", [request])


# --------------------------------------------------------------------------- run loop


def _run_loop(d: _Drive) -> Outcome:
    """Alternate LLM turns and execute passes until an Outcome is produced.

    SPEC §5.3.
    """
    tracker = d.tracker
    if tracker is None:
        return TurnFailed(
            error="drive is missing its state tracker", code="internal", session_id=d.session_id
        )
    _abort_abandoned_generation(d, tracker.update(d.log.records).open_run)
    # Budgets end a run; a round that changes nothing would repeat for ever.
    while True:
        state = tracker.update(d.log.records)
        if state.open_run is not None:
            d.log.run_id = state.open_run
        outcome = _pre_checks(d, state)
        if outcome is not None:
            return outcome
        before = d.log.tail_offset
        pending = _pending_execute_call(d.log, state.open_run)
        if pending is not None:
            outcome = _execute_pass(d, state, pending)
        elif _answered(d.log, state.open_run):
            # The worker died between the final answer and turn.done.
            outcome = _finish_run(d)
        else:
            outcome = _llm_turn(d, state)
        if outcome is not None:
            return outcome
        if d.log.tail_offset == before:
            return _fail_turn(d, "drive stalled", "internal")


def _abort_abandoned_generation(d: _Drive, run_id: str | None) -> None:
    """Tell readers to drop the text a dead worker streamed for the run being resumed."""
    events = abandoned_generation(d.log, run_id, d.reported_aborts)
    if run_id is None or not events:
        return
    generation_id = d.log.llm_requests_by_run[run_id][-1].generation_id
    d.log.append([], events, key=f"llm.abort:{generation_id}:worker")
    d.reported_aborts.add(generation_id)


def _pre_checks(d: _Drive, state: _State) -> Outcome | None:
    """Cancel and deadline fences checked before every LLM call / execute pass.

    SPEC §5.3.
    """
    if state.open_run is not None:
        if state.cancelled:
            return _cancel_run(d, state, "turn.cancelled")
        # A run whose answer is complete ends as answered, flag or not.
        if not _answered(d.log, state.open_run):
            cancelled = _cancel_if_flagged(d)
            if cancelled is not None:
                return cancelled
    if d.deadline_at is not None and _past_deadline(d) and state.open_run is not None:
        if state.counters.deadline_pauses >= d.budget.max_deadline_continuations:
            code = "deadline_continuations_exceeded"
            return _fail_turn(d, code, code)
        wake_id = d.deps.ids.new_id("wake")
        d.log.append(
            [TurnPaused(wake_id=wake_id, deadline_at=format_timestamp(d.deadline_at))],
            [TurnParkedEvent(reason="deadline", wake_id=wake_id)],
            key=f"turn.paused:{wake_id}",
        )
        return TurnParked(reason="deadline", wake_id=wake_id, session_id=d.session_id)
    return None


def _past_deadline(d: _Drive) -> bool:
    """True once the invocation's deadline is reached."""
    return d.deadline_at is not None and d.deps.clock.now() >= d.deadline_at


def _pending_execute_call(log: SessionLog, run_id: str | None) -> _PendingCall | None:
    """First execute tool call in the open run's last assistant message without a result."""
    if run_id is None:
        return None
    calls = unanswered_calls(log, run_id)
    if not calls:
        return None
    return _PendingCall(assistant=log.assistant_messages_by_run[run_id][-1], call=calls[0])


def _answered(log: SessionLog, run_id: str | None) -> bool:
    """True when the run's latest LLM request already got a final (tool-free) answer."""
    if run_id is None:
        return False
    assistants = log.assistant_messages_by_run.get(run_id)
    requests = log.llm_requests_by_run.get(run_id)
    if assistants is None or requests is None or assistants[-1].tool_calls:
        return False
    return (assistants[-1].offset or 0) > (requests[-1].offset or 0)


def _finish_run(d: _Drive) -> TurnDone:
    """Append turn.done for a run whose model has finished.

    SPEC §5.3.
    """
    _close_run(
        d,
        d.log.run_id,
        TurnDoneRecord(stop_reason="assistant"),
        "turn.done",
    )
    return TurnDone(stop_reason="assistant", session_id=d.session_id)


def _next_turn(log: SessionLog, run_id: str, attempts: dict[str, int]) -> int:
    """0-based LLM turn index for the next request in a run.

    `attempts` (turn -> attempts) covers turns whose requests a compaction anchor
    hides, so their step keys are never reused.
    """
    requests = [
        record for record in log.llm_requests_by_run.get(run_id, []) if record.turn is not None
    ]
    if not requests:
        return max((int(turn) + 1 for turn in attempts), default=0)
    last = requests[-1]
    assistants = log.assistant_messages_by_run.get(run_id, [])
    responded = bool(assistants) and (assistants[-1].offset or 0) > (last.offset or 0)
    return (last.turn or 0) + 1 if responded else (last.turn or 0)


def _turn_of(log: SessionLog, run_id: str, assistant: AssistantMessage) -> int:
    """Turn index of the LLM request that produced an assistant message."""
    requests = log.llm_requests_by_run.get(run_id, [])
    for record in requests:
        if record.generation_id == assistant.generation_id:
            return record.turn or 0
    turns = [record.turn or 0 for record in requests]
    return turns[-1] if turns else 0


def _execute_tool_def() -> ToolDef:
    """The single static `execute` tool definition declared on every request."""
    return ToolDef(
        function=FunctionDef(
            name="execute",
            description=(
                "Run Python code in the iris sandbox. Call host functions tools.call, "
                "tools.search, tools.describe, skills.load and artifacts.read."
            ),
            parameters={
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
                "additionalProperties": False,
            },
        )
    )


def _llm_turn(d: _Drive, state: _State) -> Outcome | None:
    """One LLM call: runtime update, budget check, request, response handling.

    Budget counters come from `state.counters`, which is seeded from the latest
    compaction anchor, so `max_llm_turns`, `max_cost_usd` and `restart_limit`
    attempts are enforced over the whole run and not reset by compaction.

    SPEC §5.3 Step B.
    """
    run_id = state.open_run
    if run_id is None:
        return TurnFailed(error="no open run", code="internal", session_id=d.session_id)
    counters = state.counters
    # A call's cost is known only afterwards, so a run can exceed the cap by one call.
    if counters.llm_turns >= d.budget.max_llm_turns or counters.cost_usd >= d.budget.max_cost_usd:
        _close_run(
            d,
            run_id,
            TurnDoneRecord(stop_reason="budget_exhausted"),
            "turn.budget",
        )
        return TurnDone(stop_reason="budget_exhausted", session_id=d.session_id)
    announced = _runtime_update(d, state)
    messages = _project(d)
    if _maybe_compact(d, announced, messages):
        messages = _project(d)
    turn = _next_turn(d.log, run_id, counters.attempts)
    attempt = counters.attempts.get(str(turn), 0) + 1
    if attempt > d.budget.restart_limit:
        return _fail_turn(d, "restart_limit_exceeded", "restart_limit_exceeded")
    generation_id = d.deps.ids.new_id("generation")
    request = _build_request(d, messages)
    d.log.append(
        [_request_record(d, request, generation_id, turn, attempt)],
        key=f"llm.request:{run_id}:{turn}:{attempt}",
    )
    live = LiveGeneration(d.log, generation_id, lambda: _cancel_requested(d, run_id))
    try:
        result = live.call(d.deps.model, request, d.deadline_at)
    except ModelCallError as exc:
        if live.interrupted:
            return _on_interrupted(d, state, generation_id, live.text)
        return _on_model_error(d, exc, generation_id, attempt)
    return _commit_model_result(d, result, live, generation_id)


def _on_interrupted(d: _Drive, state: _State, generation_id: str, text: str) -> TurnDone:
    """End a run the user interrupted mid-reply, keeping the text already streamed.

    SPEC §5.3 Step B.
    """
    d.reported_aborts.add(generation_id)
    before: list[JournalRecord] = [CancelRequested(principal=None, reason=None)]
    if text:
        before.append(AssistantMessage(generation_id=generation_id, text=text, interrupted=True))
    return _cancel_run(d, state, f"llm.interrupted:{generation_id}", before)


def _system_prompt(d: _Drive) -> str:
    """The prompt last recorded, which is not always the one deployed now."""
    return (d.tracker.prompt if d.tracker is not None else None) or ""


def _next_call_seq(d: _Drive) -> int:
    """Number of the next tool-call id: every journaled tool call consumed one.

    A version 2 anchor states the count at the anchor, so only the tail is added.
    """
    if d.call_seq is None:
        anchor = d.anchor
        if anchor is None or anchor.next_call_seq is None:
            base, records = 0, d.log.records
        else:
            base = anchor.next_call_seq
            records = [r for r in d.log.records if (r.offset or 0) > (anchor.offset or 0)]
        d.call_seq = base + sum(
            len(r.tool_calls) for r in records if isinstance(r, AssistantMessage)
        )
    return d.call_seq


def _project(d: _Drive) -> list[ChatMessage]:
    """Project the post-anchor tail (plus anchor summaries) into wire messages.

    Once a compaction anchor has been appended in this drive, everything before it
    is represented by the anchor's summary, so the projection starts at the anchor
    instead of re-walking the compacted-away history on every later turn.

    SPEC §5.9.
    """
    records = d.log.records
    if d.anchor_index is not None:
        records = records[d.anchor_index :]
    return project_to_messages(
        records,
        system_prompt=_system_prompt(d),
        summary_messages=d.anchor.summary_messages if d.anchor is not None else None,
    )


def _build_request(d: _Drive, messages: list[ChatMessage]) -> ChatRequest:
    """Build the frozen-prefix ChatRequest from an already projected message list."""
    return ChatRequest(
        model=d.deps.model_config.model,
        messages=messages,
        tools=[_execute_tool_def()],
        tool_choice="auto",
        stream=True,
        temperature=d.deps.model_config.temperature,
        max_tokens=d.deps.model_config.max_tokens,
    )


def _request_record(
    d: _Drive, request: ChatRequest, generation_id: str, turn: int, attempt: int
) -> LlmRequest:
    """Build the llm.request record: wire settings, message count and message hash.

    The messages themselves are the journal's projection, so they are not stored
    again unless the full-request audit is on.
    """
    wire = request.model_dump(mode="json", exclude_none=True)
    messages = wire.pop("messages")
    audit = None
    if d.deps.audit_requests:
        data = canonical_json({**wire, "messages": messages}).encode("utf-8")
        audit = d.deps.artifacts.put(data, "application/json")
    return LlmRequest(
        generation_id=generation_id,
        request=wire,
        turn=turn,
        attempt=attempt,
        message_count=len(messages),
        messages_sha256=sha256_hex(messages),
        audit=audit,
    )


def _manifest_update(
    announced: Manifest, current: Manifest, system_prompt: str | None = None
) -> RuntimeUpdate:
    """The runtime.update from the announced manifest to the current one."""
    diff = diff_manifest(announced, current)
    return RuntimeUpdate(
        diff=diff,
        announced_manifest=current,
        rendered_text=render_runtime_update(diff, current),
        system_prompt=system_prompt,
    )


def _runtime_update(d: _Drive, state: _State) -> Manifest:
    """Append a runtime.update delta when the registry manifest changed.

    SPEC §5.3 Step A.
    """
    current = d.deps.registry.manifest()
    update = _manifest_update(state.announced, current)
    if update.diff.is_empty():
        return state.announced
    d.log.append([update], key=f"runtime.update:{d.log.tail_offset}")
    return current


def compaction_allowed(
    records: Sequence[JournalRecord],
    anchor: CompactionRecord | None = None,
    *,
    before_next_request: bool = False,
) -> bool:
    """True when a compaction anchor may be appended after `records`.

    `records` are the rehydrated records, after the latest anchor, which is `anchor`
    (an anchor found inside `records` supersedes it). An anchor is allowed only when
    the session is idle or between completed turns: no open run, or an open run with no
    active park or pause, no execute tool call without its `execute.result`, no final
    answer awaiting its `turn.done`, no step in flight, no `llm.request` without its
    `llm.response` and no cancel request.
    Every compactor MUST check this on the records it read and append the anchor with
    `expected_offset` set to that tail. A drive that compacts right before it appends its
    own next `llm.request` (`before_next_request`) supersedes an unanswered earlier one, a
    crashed or failed attempt, so that one does not count.

    SPEC §5.8.
    """
    tail = list(records)
    for index in range(len(tail) - 1, -1, -1):
        latest = tail[index]
        if isinstance(latest, CompactionRecord):
            anchor, tail = latest, tail[index + 1 :]
            break
    state = _StateTracker.from_anchor(anchor, tail).state()
    run_id = state.open_run
    if run_id is None:
        return True
    if state.park is not None or state.cancelled:
        return False
    run = [record for record in tail if record.run_id == run_id]
    request_open = not before_next_request and _request_unanswered(run)
    return not (request_open or _call_unanswered(run) or _step_in_flight(run))


def _request_unanswered(run: Sequence[JournalRecord]) -> bool:
    """True when the run's latest `llm.request` has no `llm.response`."""
    requests = [record for record in run if isinstance(record, LlmRequest)]
    if not requests:
        return False
    answered = {record.generation_id for record in run if isinstance(record, LlmResponse)}
    return requests[-1].generation_id not in answered


def _call_unanswered(run: Sequence[JournalRecord]) -> bool:
    """True when the run's latest assistant message is not settled.

    Not settled: a tool call without its `execute.result`, or a final answer that has
    no `turn.done` yet (the run is still open).
    """
    assistants = [record for record in run if isinstance(record, AssistantMessage)]
    if not assistants:
        return False
    if not assistants[-1].tool_calls:
        return True
    results: dict[str, int] = {}
    for record in run:
        if isinstance(record, ExecuteResultRecord):
            results[record.tool_call_id] = results.get(record.tool_call_id, 0) + 1
    seen: dict[str, int] = {}
    for call in assistants[-1].tool_calls:
        occurrence = seen.get(call.id, 0)
        seen[call.id] = occurrence + 1
        if results.get(call.id, 0) <= occurrence:
            return True
    return False


def _step_in_flight(run: Sequence[JournalRecord]) -> bool:
    """True when a step has `step.started` or `step.pending` and no result."""
    open_keys: set[str] = set()
    for record in run:
        if isinstance(record, (StepStarted, StepPending)):
            open_keys.add(record.step_key)
        elif isinstance(record, (StepCompleted, StepUnconfirmed)):
            open_keys.discard(record.step_key)
    return len(open_keys) > 0


def _maybe_compact(d: _Drive, announced: Manifest, messages: list[ChatMessage]) -> bool:
    """Append a compaction record when the policy asks.

    Returns:
        True when a compaction record was appended.

    SPEC §5.8.
    """
    policy = d.deps.compaction_policy
    summarizer = d.deps.summarizer
    if policy is None or summarizer is None:
        return False
    if not policy.should_compact(d.log.records, messages):
        return False
    if not compaction_allowed(d.log.records, d.anchor, before_next_request=True):
        return False
    summary = summarizer.summarize(messages)
    if len(summary) == 0:
        return False
    counters = d.tracker.state().counters if d.tracker is not None else RunCounters()
    record = CompactionRecord(
        anchor_version=COMPACTION_ANCHOR_VERSION,
        compacted_up_to_offset=d.log.tail_offset - 1,
        summary_messages=summary,
        manifest_snapshot=announced,
        run_counters=counters,
        recent_message_ids=_recent_message_ids(d),
        open_run_message_id=_open_run_message_id(d),
        open_run_principal=_run_principal(d, d.log.run_id) if d.log.run_id is not None else None,
        open_run_session_id=_run_origin(d, d.log.run_id) if d.log.run_id is not None else None,
        open_run_approval_call_id=(
            _latest_approval_call(d, d.log.run_id) if d.log.run_id is not None else None
        ),
        open_run_wake_id=(_latest_wake_id(d, d.log.run_id) if d.log.run_id is not None else None),
        system_prompt=_system_prompt(d),
        next_call_seq=_next_call_seq(d),
    )
    d.log.append([record], key=f"compaction:{d.log.tail_offset}")
    appended = d.log.records[-1]
    d.anchor = appended if isinstance(appended, CompactionRecord) else record
    d.anchor_index = len(d.log.records) - 1
    return True


def _open_run_message_id(d: _Drive) -> str | None:
    """message_id of the user.message that started the open run, if it had one."""
    run_id = d.log.run_id
    for record in reversed(d.log.user_messages):
        if record.run_id == run_id:
            return record.message_id
    if d.anchor is not None and d.anchor.run_id == run_id:
        return d.anchor.open_run_message_id
    return None


def _recent_message_ids(d: _Drive) -> list[str]:
    """Accepted message ids to carry past a compaction anchor (bounded horizon).

    The anchor's set is merged with the session tail so a redelivered message id
    stays a NoOp after its user.message record is no longer rehydrated.
    """
    horizon = d.deps.message_id_horizon
    if horizon <= 0:
        return []
    merged: list[str] = list(d.anchor.recent_message_ids) if d.anchor is not None else []
    seen = set(merged)
    for record in d.log.user_messages:
        message_id = record.message_id
        if message_id is not None and message_id not in seen:
            seen.add(message_id)
            merged.append(message_id)
    return merged[-horizon:]


def _on_model_error(
    d: _Drive, exc: ModelCallError, generation_id: str, attempt: int
) -> Outcome | None:
    """Emit generation.aborted, then retry or fail the turn."""
    error = sanitize_text(str(exc))
    d.log.append(
        [],
        [GenerationAborted(generation_id=generation_id, reason=error)],
        key=f"llm.abort:{generation_id}",
    )
    d.reported_aborts.add(generation_id)
    if exc.retryable and attempt < d.budget.restart_limit:
        return None
    return _fail_turn(d, error, "llm_error", sanitize_mark(str(exc)))


def _fail_turn(d: _Drive, error: str, code: str, mark: SanitizeMark | None = None) -> Outcome:
    """Append turn.failed and return the matching outcome."""
    _close_run(
        d,
        d.log.run_id,
        TurnFailedRecord(
            error=error,
            code=code,
            sanitized=mark is not None and mark.sanitized,
            raw_sha256=None if mark is None else mark.raw_sha256,
        ),
        f"turn.failed:{d.log.tail_offset}",
    )
    return TurnFailed(error=error, code=code, session_id=d.session_id)


def _normalize_cost(d: _Drive, cost: float | None, usage: Usage | None) -> float:
    """Clamp or reject a model-reported cost so it cannot bypass max_cost_usd.

    None (no cost reported) counts as 0. Negative costs are clamped to 0 so they
    cannot offset real spend. NaN/infinity are unpriceable: they are recorded as the
    full budget so the run stops at the next budget check instead of running free.
    """
    if cost is None:
        cost = usage.cost if usage is not None and usage.cost is not None else 0.0
    if not math.isfinite(cost):
        return d.budget.max_cost_usd
    return max(cost, 0.0)


def _number_tool_calls(d: _Drive, tool_calls: list[ToolCall]) -> list[ToolCall]:
    """Replace model-supplied tool-call ids with session counter ids.

    Model ids are untrusted and may be empty or repeat an earlier call's. The
    journaled id comes from the session's monotonic counter alone, so it is unique
    without looking at history; the model's own id stays in `llm.response`.
    """
    numbered: list[ToolCall] = []
    for call in tool_calls:
        sequence = _next_call_seq(d)
        d.call_seq = sequence + 1
        numbered.append(
            call.model_copy(
                update={
                    "id": f"tc{sequence:07d}",
                    "function": call.function.model_copy(
                        update={
                            "name": sanitize_text(call.function.name),
                            "arguments": sanitize_text(call.function.arguments),
                        }
                    ),
                }
            )
        )
    return numbered


def _commit_model_result(
    d: _Drive, result: ModelResult, live: LiveGeneration, generation_id: str
) -> Outcome | None:
    """Journal llm.response + assistant.message with stream events, or finish the run.

    SPEC §5.3 Step B.
    """
    response = result.response
    choice = response.choices[0] if response.choices else None
    message = choice.message if choice is not None else ChatMessage(role="assistant")
    text = sanitize_text(message.content or "")
    tool_calls = _number_tool_calls(d, list(message.tool_calls or []))
    usage = response.usage
    cost = _normalize_cost(d, result.cost_usd, usage)
    mark = sanitize_mark(result.raw_response)
    llm_response = LlmResponse(
        sanitized=mark.sanitized,
        raw_sha256=mark.raw_sha256,
        generation_id=generation_id,
        response=cast("dict[str, Any]", sanitize_json(result.raw_response)),
        usage=usage,
        cost_usd=cost,
        model=sanitize_text(response.model) if response.model is not None else None,
        finish_reason=choice.finish_reason if choice is not None else None,
    )
    assistant = AssistantMessage(generation_id=generation_id, text=text, tool_calls=tool_calls)
    events = live.closing_events(result)
    d.log.append([llm_response, assistant], events, key=f"llm.response:{generation_id}")
    return None if tool_calls else _finish_run(d)


# --------------------------------------------------------------------------- execute


def _execute_pass(d: _Drive, state: _State, pending: _PendingCall) -> Outcome | None:
    """Run one execute pass for a pending tool call and journal its outcome.

    SPEC §5.3 Step C.
    """
    call = pending.call
    if call.function.name != "execute":
        content = {"status": "error", "code": "unknown_tool", "tool": call.function.name}
        _append_execute_result(d.log, call.id, content, "error")
        return None
    code = _parse_code(call)
    if code is None:
        invalid = {"status": "error", "code": "invalid_arguments"}
        _append_execute_result(d.log, call.id, invalid, "error")
        return None
    run_id = pending.assistant.run_id or ""
    turn = _turn_of(d.log, run_id, pending.assistant)
    first_n = _start_n(d.log, pending.assistant, turn, call.id)
    state_blob, start_n, prior_stdout = _resume_context(d, call.id, first_n)
    # A snapshot skips the steps before it, which were already made and counted.
    replay_from = 0 if state_blob is None else start_n
    bridge = JournalBridge(
        d.log,
        BridgeContext(
            session_id=d.session_id,
            run_id=run_id,
            turn=turn,
            pass_id=call.id,
            start_n=start_n,
            principal=d.principal(run_id),
            now_ts=d.log.now_ts,
            budget=d.budget,
            delay_parks=state.counters.delay_parks,
            lease_epoch=str(d.log.lease_token),
            calls_before=start_n - first_n,
            past_deadline=lambda: _past_deadline(d),
            deadline_at=d.deadline_at,
            cancel_requested=lambda: _cancel_requested(d, run_id),
            inline_limit_bytes=d.deps.inline_limit_bytes,
        ),
        d.deps.registry,
        d.deps.artifacts,
        crash=d.deps.crash_hook,
    )
    try:
        result = _run_script(d, bridge, code, state_blob)
    except AbortPassError as exc:
        if exc.reason == ABORT_ARTIFACT and bridge.failure is not None:
            raise bridge.failure from exc
        return _handle_abort(d, exc, call, bridge.next_index)
    except ParkExecutionError as exc:
        result = Parked(pending_call=exc.pending_call, state_blob=None)
    if isinstance(result, Completed):
        return _on_completed(d, result, call, bridge, prior_stdout, replay_from)
    stdout = prior_stdout + result.stdout
    if isinstance(result, Failed):
        content = {"status": "error", "error": result.error, "stdout": stdout}
        _append_failed_pass(d, call.id, content, bridge.next_index, result)
        return None
    return _park_approval(d, result.model_copy(update={"stdout": stdout}), call)


def _run_script(d: _Drive, bridge: JournalBridge, code: str, blob: bytes | None) -> SandboxResult:
    """Run the script; what a host call raised outranks what the sandbox made of it.

    Only a sandbox that itself reports `Parked` for a park keeps its result, and with it
    its snapshot.
    """
    context = SandboxContext(
        session_id=d.session_id,
        host_functions=DEFAULT_HOST_FUNCTIONS,
        limits=ExecLimits(),
        deadline_at=None if d.deadline_at is None else format_timestamp(d.deadline_at),
    )
    result: SandboxResult | None = None
    try:
        with d.deps.sandbox.open(context) as sandbox_session:
            try:
                result = sandbox_session.execute(code, bridge, blob)
            finally:
                bridge.close()
    except Exception:
        if bridge.raised is None:
            raise
    stopped = bridge.raised
    parked = isinstance(stopped, ParkExecutionError) and isinstance(result, Parked)
    if stopped is None or parked:
        return cast("SandboxResult", result)
    raise stopped


def _not_json(constant: str) -> object:
    """Reject NaN and the infinities, which `json` reads and JSON does not have."""
    raise ValueError(constant)


def _parse_code(call: ToolCall) -> str | None:
    """Extract `code` from an execute tool call's JSON arguments."""
    try:
        payload = json.loads(call.function.arguments, parse_constant=_not_json)
    except (ValueError, TypeError, RecursionError):
        return None
    if not isinstance(payload, dict):
        return None
    code = payload.get("code")
    # JSON escapes can smuggle NUL or a lone surrogate past the sanitized arguments.
    return sanitize_text(code) if isinstance(code, str) else None


def _principal(records: list[UserMessageRecord], run_id: str) -> Principal:
    """Principal of a run from its user.message record, else unknown."""
    for record in reversed(records):
        if record.run_id == run_id:
            return record.principal
    return Principal(tenant_id="unknown", actor_id="unknown")


def _run_principal(d: _Drive, run_id: str) -> Principal | None:
    """Principal bound to a run: its user.message, else the anchor that hides it."""
    for record in reversed(d.log.user_messages):
        if record.run_id == run_id:
            return record.principal
    if d.anchor is not None and d.anchor.run_id == run_id:
        return d.anchor.open_run_principal
    return None


def _start_n(log: SessionLog, assistant: AssistantMessage, turn: int, pass_id: str) -> int:
    """First step index of this execute pass (numbers of earlier passes are skipped).

    Every record that consumed a number advances it: each step record of an earlier
    pass (intent, pending, unconfirmed, parked or completed) and the next index each
    earlier pass reports on its `execute.result`, which also covers calls that were
    never journaled. A missing report on an older record is ignored.
    """
    owners = log.step_owners_by_prefix.get(f"{assistant.run_id or ''}.t{turn}", {})
    index = max(
        (step_index(key) + 1 for key, owner in owners.items() if owner != pass_id), default=0
    )
    for record in reversed(log.records):
        if (record.offset or 0) <= (assistant.offset or 0):
            break
        if isinstance(record, ExecuteResultRecord) and record.next_step_index is not None:
            index = max(index, record.next_step_index)
    return index


def _resume_context(d: _Drive, pass_id: str, start_n: int) -> tuple[bytes | None, int, str]:
    """Snapshot bytes, bridge start index and already-printed stdout when resuming.

    Every pass after an approval decision, including one that recovers a crash,
    continues from the call's most recent decided park.
    """
    if not d.deps.sandbox.supports_snapshot:
        return None, start_n, ""
    decided = [
        parked
        for parked in d.log.tool_parked.values()
        if parked.pass_id == pass_id and parked.call_id in d.log.approval_decisions
    ]
    if not decided:
        return None, start_n, ""
    parked = decided[-1]
    if parked.state_artifact is not None:
        blob = load_artifact(d.deps.artifacts, parked.state_artifact)
    elif parked.state_blob:
        blob = base64.b64decode(parked.state_blob)
    else:
        return None, start_n, ""
    return blob, step_index(parked.step_key), parked.stdout


def _append_execute_result(  # noqa: PLR0913  # one parameter per record field
    log: SessionLog,
    tool_call_id: str,
    content: object,
    status: ExecuteStatus,
    artifact: ArtifactRef | None = None,
    *,
    next_step_index: int | None = None,
    source: Sanitizing | None = None,
    before: Sequence[JournalRecord] = (),
    events: list[ClientStreamEvent] | None = None,
) -> None:
    """Append an execute.result record with canonical JSON content."""
    safe_id = sanitize_text(tool_call_id)
    safe_content = sanitize_json(content)
    text = safe_content if isinstance(safe_content, str) else canonical_json(safe_content)
    record = ExecuteResultRecord(
        tool_call_id=safe_id,
        content=text,
        status=status,
        artifact=artifact,
        next_step_index=next_step_index,
        sanitized=source is not None and source.sanitized,
        raw_sha256=None if source is None else source.raw_sha256,
    )
    log.append([*before, record], events, key=f"execute.result:{tool_call_id}:{log.tail_offset}")


def _mark_pass_unconfirmed(
    d: _Drive, call_id: str, reason: str
) -> tuple[list[StepUnconfirmed], list[ClientStreamEvent], list[Unconfirmed]]:
    """Mark the unsafe in-flight steps of one execute call, and list all its unconfirmed steps.

    Nothing is appended here: the caller commits the records and events in the same
    append as the execute.result that ends the pass.

    SPEC §5.3 Step C, §5.6.
    """
    records, events = unconfirm_in_flight(d.log, d.deps.registry, d.log.run_id, call_id, reason)
    return records, events, pass_unconfirmed(d.log, call_id, records)


def _append_failed_pass(
    d: _Drive, call_id: str, content: object, next_n: int, source: Sanitizing | None
) -> None:
    """Answer a pass that ended in error, naming the steps it left unconfirmed.

    Every unsafe step the call left in flight is marked `step.unconfirmed` in the same
    append, and listed as a top-level `unconfirmed` array of the (capped) content.

    SPEC §5.3 Step C, §5.6.
    """
    records, events, listed = _mark_pass_unconfirmed(d, call_id, "pass_failed")
    if listed and isinstance(content, dict):
        content = {**content, "unconfirmed": [u.model_dump(mode="json") for u in listed]}
    _append_capped(
        d,
        call_id,
        canonical_json(content),
        "error",
        next_n,
        source,
        unconfirmed=[u.model_dump(mode="json") for u in listed],
        before=records,
        events=events,
    )


def _append_diverged(d: _Drive, call_id: str, diverged: ReplayDiverged, next_n: int) -> None:
    """Answer a diverged pass, telling the model which of its effects may have landed."""
    records, events, listed = _mark_pass_unconfirmed(d, call_id, "replay_diverged")
    _append_execute_result(
        d.log,
        call_id,
        diverged.model_copy(update={"unconfirmed": listed}),
        "replay_diverged",
        next_step_index=next_n,
        before=records,
        events=events,
    )


def _on_completed(  # noqa: PLR0913, PLR0917  # one pass result and its replay position
    d: _Drive,
    result: Completed,
    call: ToolCall,
    bridge: JournalBridge,
    prior_stdout: str,
    replay_from: int,
) -> Outcome | None:
    """Verify replay completeness, then journal the capped output envelope.

    SPEC §5.3 Step C.
    """
    next_n = bridge.next_index
    missing = _missing_steps(d.log, bridge, call.id, replay_from)
    if missing is not None:
        diverged = ReplayDiverged(step_key=missing, detail="script skipped a journaled step")
        _append_diverged(d, call.id, diverged, next_n)
        return None
    stdout = prior_stdout + result.stdout
    try:
        envelope = canonical_json(json_value({"output": result.output, "stdout": stdout}))
    except ValueError as exc:
        content = {
            "status": "error",
            "code": "invalid_output",
            "detail": str(exc),
            "stdout": stdout,
        }
        _append_failed_pass(d, call.id, sanitize_json(content), next_n, result)
        return None
    _append_capped(d, call.id, envelope, "ok", next_n, result)
    return None


def _append_capped(  # noqa: PLR0913, PLR0917  # one parameter per record field
    d: _Drive,
    tool_call_id: str,
    envelope: str,
    status: ExecuteStatus,
    next_n: int,
    source: Sanitizing | None,
    *,
    unconfirmed: list[dict[str, object]] | None = None,
    before: Sequence[JournalRecord] = (),
    events: list[ClientStreamEvent] | None = None,
) -> None:
    """Journal a pass's output envelope, spilling to an artifact past the byte cap.

    A spilled envelope keeps `unconfirmed` at the top level of the capped content,
    outside the preview, so large output can never hide it.

    SPEC §5.3 Step C, §5.10.
    """
    keep: dict[str, object] = (
        {"unconfirmed": unconfirmed} if unconfirmed is not None and len(unconfirmed) > 0 else {}
    )
    content, ref = cap_content(d.deps.artifacts, envelope, d.budget.max_output_bytes, keep)
    _append_execute_result(
        d.log,
        tool_call_id,
        content,
        status,
        artifact=ref,
        next_step_index=next_n,
        source=source,
        before=before,
        events=events,
    )


def _missing_steps(
    log: SessionLog, bridge: JournalBridge, pass_id: str, replay_from: int
) -> str | None:
    """First journaled step of this pass, from `replay_from` on, never visited."""
    journaled = {
        key for key in log.step_keys_by_pass.get(pass_id, set()) if step_index(key) >= replay_from
    }
    missing = sorted(journaled - bridge.visited)
    return missing[0] if missing else None


def _rearm_park(d: _Drive, parked: ToolParked) -> TurnParked:
    """Re-fence an undecided approval park instead of parking its step a second time.

    SPEC §5.7.
    """
    wake_id, wake_at, call_id = parked.wake_id, parked.expires_at, parked.call_id
    d.log.append(
        [TurnParkedRecord(reason="approval", wake_id=wake_id, wake_at=wake_at, call_id=call_id)],
        [TurnParkedEvent(reason="approval", wake_id=wake_id, wake_at=wake_at, call_id=call_id)],
        key=f"approval.rearm:{call_id}:{d.log.tail_offset}",
    )
    return TurnParked(
        reason="approval",
        wake_id=wake_id,
        wake_at=wake_at,
        call_id=call_id,
        session_id=d.session_id,
    )


def _park_approval(d: _Drive, result: Parked, call: ToolCall) -> Outcome | None:
    """Persist an approval park: tool.parked + turn.parked + client stream events.

    Defensive invariant: a step_key never gets a second tool.parked while an
    earlier one is undecided.

    SPEC §5.7.
    """
    cancelled = _cancel_if_flagged(d)
    if cancelled is not None:
        return cancelled
    pending = result.pending_call
    for parked in d.log.tool_parked.values():
        if parked.step_key == pending.step_key and parked.call_id not in d.log.approval_decisions:
            return _rearm_park(d, parked)
    blob = result.state_blob or b""
    if d.deps.max_snapshot_bytes is not None and len(blob) > d.deps.max_snapshot_bytes:
        return _fail_turn(d, "snapshot_too_large", "snapshot_too_large")
    tool_name = str(pending.args.get("name", ""))
    tool_args = pending.args.get("args") or {}
    spec = d.deps.registry.get_tool(tool_name)
    if spec is None:
        diverged = ReplayDiverged(step_key=pending.step_key, tool=tool_name, detail="unknown tool")
        _append_diverged(d, call.id, diverged, step_index(pending.step_key) + 1)
        return None
    now = d.deps.clock.now()
    args_mark = sanitize_mark(tool_args)
    mark = SanitizeMark(result.sanitized, result.raw_sha256) if result.sanitized else args_mark
    call_id = d.deps.ids.new_id("call")
    wake_id = d.deps.ids.new_id("wake")
    expires_at = format_timestamp(now + timedelta(seconds=d.deps.approval_ttl_s))
    state_b64 = base64.b64encode(blob).decode("ascii")
    state_artifact = None
    if len(state_b64) > d.deps.inline_limit_bytes:
        state_b64 = ""
        state_artifact = d.deps.artifacts.put(blob, "application/octet-stream")
    parked = ToolParked(
        call_id=call_id,
        step_key=pending.step_key,
        tool=tool_name,
        args=cast("dict[str, Any]", sanitize_json(tool_args)),
        state_blob=state_b64,
        state_artifact=state_artifact,
        expires_at=expires_at,
        required_scope=spec.policy.required_scope,
        wake_id=wake_id,
        pass_id=call.id,
        stdout=result.stdout,
        sanitized=mark.sanitized,
        raw_sha256=mark.raw_sha256,
    )
    turn_park = TurnParkedRecord(
        reason="approval", wake_id=wake_id, wake_at=expires_at, call_id=call_id
    )
    events: list[ClientStreamEvent] = [
        ToolParkedEvent(
            call_id=call_id,
            step_key=pending.step_key,
            tool=tool_name,
            wake_id=wake_id,
            expires_at=expires_at,
        ),
        ApprovalRequestedEvent(
            call_id=call_id,
            step_key=pending.step_key,
            tool=tool_name,
            args=tool_args,
            required_scope=spec.policy.required_scope,
            expires_at=expires_at,
            wake_id=wake_id,
        ),
        TurnParkedEvent(reason="approval", wake_id=wake_id, wake_at=expires_at, call_id=call_id),
    ]
    d.log.append([parked, turn_park], events, key=f"approval.park:{call_id}")
    return TurnParked(
        reason="approval",
        wake_id=wake_id,
        wake_at=expires_at,
        call_id=call_id,
        session_id=d.session_id,
    )


def _handle_abort(  # noqa: PLR0911  # one return per abort reason
    d: _Drive, exc: AbortPassError, call: ToolCall, next_n: int
) -> Outcome | None:
    """Translate an AbortPassError into a park, execute.result or error result.

    SPEC §5.6.
    """
    if exc.reason == ABORT_CANCELLED:
        # The call stays unanswered here; ending the run answers it from the journal.
        return _cancel_if_flagged(d)
    if exc.reason == ABORT_DELAY_PARK:
        return _cancel_if_flagged(d) or _park_delay(d, exc)
    if exc.reason == ABORT_DEADLINE and d.tracker is not None:
        # The retry was not dispatched; the call stays unanswered and the run pauses.
        return _pre_checks(d, d.tracker.update(d.log.records))
    if exc.reason == ABORT_UNCONFIRMED:
        payload = exc.payload if exc.payload is not None else {"status": "unconfirmed"}
        _append_execute_result(d.log, call.id, payload, "unconfirmed", next_step_index=next_n)
        return None
    if exc.reason == ABORT_REPLAY_DIVERGED:
        payload = (
            exc.payload if isinstance(exc.payload, ReplayDiverged) else ReplayDiverged(step_key="?")
        )
        _append_diverged(d, call.id, payload, next_n)
        return None
    if exc.reason == ABORT_LEASE_LOST:
        return SessionBusy(session_id=d.session_id, reason="lease_lost")
    code = exc.reason or "abort"
    _append_failed_pass(d, call.id, {"status": "error", "code": code}, next_n, None)
    return None


def _park_delay(d: _Drive, exc: AbortPassError) -> Outcome:
    """Commit a delay park for a Pending tool result.

    SPEC §5.7.
    """
    payload = exc.payload if isinstance(exc.payload, dict) else {}
    wake_id = d.deps.ids.new_id("wake")
    raw_wake_at = payload.get("wake_at")
    wake_at = raw_wake_at if isinstance(raw_wake_at, str) else None
    d.log.append(
        [TurnParkedRecord(reason="delay", wake_id=wake_id, wake_at=wake_at)],
        [TurnParkedEvent(reason="delay", wake_id=wake_id, wake_at=wake_at)],
        key=f"turn.parked:{wake_id}",
    )
    return TurnParked(reason="delay", wake_id=wake_id, wake_at=wake_at, session_id=d.session_id)


__all__ = [
    "CompactionPolicy",
    "DriveDeps",
    "ModelConfig",
    "TokenThresholdPolicy",
    "compaction_allowed",
    "drive",
]
