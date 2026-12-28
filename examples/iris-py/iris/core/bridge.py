"""HostBridge implementation: journaled, sequential host calls with replay safety.

Every `tools.call` from a CodeMode script crosses this bridge. It is the only
place in the core that dispatches side effects, so it owns the intent-first
journaling protocol:

* deterministic step keys `{run_id}.t{turn}.c{n}`;
* `step.started` (with `args_hash`) committed BEFORE dispatch and
  `step.completed` after;
* replay of cached results, verified against tool + args_hash (mismatch fails
  closed as `replay_diverged`);
* safe tools re-execute after a crash, unsafe tools become an enriched
  `Unconfirmed` result;
* approval parking via :class:`~iris.core.errors.ParkExecutionError`;
* `Pending` wake-ups bounded by `max_wakeups` and `restart_limit`.
"""

import base64
import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast, override

from pydantic import BaseModel

from iris.core.canonical import (
    SanitizeMark,
    args_hash,
    canonical_json,
    canonical_order,
    json_value,
    sanitize_mark,
    sanitize_text,
)
from iris.core.errors import AbortPassError, ParkExecutionError
from iris.core.protocols import ArtifactStore, HostBridge, ToolContext, ToolRegistry
from iris.core.spill import DEFAULT_INLINE_LIMIT_BYTES, load_artifact
from iris.core.types import (
    AppendResult,
    ApprovalDecided,
    ArtifactRef,
    AssistantMessage,
    ClientStreamEvent,
    ExecBudget,
    ExecuteResultRecord,
    JournalRecord,
    LeaseToken,
    LlmRequest,
    LlmResponse,
    Pending,
    PendingHostCall,
    Principal,
    ReplayDiverged,
    StepCompleted,
    StepPending,
    StepStarted,
    StepUnconfirmed,
    ToolCompletedEvent,
    ToolParked,
    ToolPolicy,
    ToolStartedEvent,
    TurnDoneRecord,
    TurnFailedRecord,
    TurnParkedRecord,
    Unconfirmed,
    UserMessageRecord,
    WaitLimitExceeded,
    WakeConsumed,
    format_timestamp,
)

if TYPE_CHECKING:
    from iris.core.protocols import Journal

ABORT_DEADLINE = "deadline"
ABORT_DELAY_PARK = "delay_park"
ABORT_UNCONFIRMED = "unconfirmed"
ABORT_REPLAY_DIVERGED = "replay_diverged"
ABORT_MAX_TOOL_CALLS = "max_tool_calls_per_turn"
ABORT_LEASE_LOST = "lease_lost"
ABORT_CANCELLED = "cancelled"
ABORT_ARTIFACT = "artifact_failed"

_STEP_RECORDS = (
    StepStarted,
    StepCompleted,
    StepPending,
    StepUnconfirmed,
    ToolParked,
)
"""Journal records that carry a step_key/pass_id (the only ones step indexes need)."""
"""Abort reason: an append was answered as a replay from another worker's commit.

The step this worker was about to dispatch is already owned by a newer lease
holder, so dispatching it here would execute one step_key twice.
"""

CrashHook = Callable[[str, str], None]
"""Test hook: crash(point, step_key) raises to simulate the worker dying."""

_LOOKUP_ARGS = {
    "tools.search": "query",
    "tools.describe": "name",
    "skills.load": "name",
    "artifacts.read": "artifact_id",
}
"""Each discovery host function and its one argument, a string."""


@dataclass(frozen=True, slots=True)
class BridgeContext:
    """Immutable identity and budget for one execute pass.

    `delay_parks` is the run's cumulative delay-park count at the start of the pass
    (derived from the compaction anchor plus tail), so `max_wakeups` is enforced
    across compaction. `lease_epoch` is an optional opaque lease identity mixed
    into step idempotency keys.

    SPEC §5.4.
    """

    session_id: str
    run_id: str
    turn: int
    pass_id: str
    start_n: int
    principal: Principal
    now_ts: str
    budget: ExecBudget
    delay_parks: int = 0
    lease_epoch: str | None = None
    calls_before: int = 0
    """`tools.call`s a snapshot skips, still counted against the per-pass limit."""
    past_deadline: Callable[[], bool] | None = None
    """Asked before a retry dispatch; a passed deadline pauses the run instead."""
    deadline_at: datetime | None = None
    """The invocation deadline, handed to every tool handler in its ToolContext."""
    cancel_requested: Callable[[], bool] | None = None
    """Asked before every tools.call and retry dispatch; a set flag ends the run."""
    inline_limit_bytes: int = DEFAULT_INLINE_LIMIT_BYTES
    """Results whose canonical JSON is larger go to the ArtifactStore."""


def unconfirmed_for(registry: ToolRegistry, step_key: str, tool_name: str) -> Unconfirmed:
    """Build the enriched Unconfirmed payload from the tool's spec.

    SPEC §5.4.
    """
    spec = registry.get_tool(tool_name)
    return Unconfirmed(
        correlation_id=step_key,
        verify_with=spec.verify_with if spec else None,
        reconcile_note=spec.reconcile_note if spec else None,
    )


class SessionLog:
    """Mutable view of a session log used for CAS appends during one drive().

    Tracks the tail offset, stamps timestamps/run ids, derives deterministic
    idempotency keys and keeps the in-memory record list in offset order so the
    bridge can resolve earlier steps without re-reading the journal.

    SPEC §5.1, §5.13.
    """

    def __init__(  # noqa: PLR0913  # one snapshot handle needs journal+identity+state
        self,
        journal: "Journal",
        *,
        session_id: str,
        lease_token: LeaseToken,
        records: list[JournalRecord],
        tail_offset: int,
        now_ts: str,
        run_id: str | None = None,
    ) -> None:
        """Wrap an already-read journal snapshot for appends under one lease.

        The record list is indexed once here (and kept up to date on every append)
        so bridge and loop lookups by step key, pass id, call id or tool-call id are
        O(1) instead of rescanning the whole log per host call.
        """
        self.journal = journal
        self.session_id = session_id
        self.lease_token = lease_token
        self.records = records
        self.tail_offset = tail_offset
        self.now_ts = now_ts
        self.run_id = run_id
        self.step_records: dict[str, list[JournalRecord]] = {}
        self.step_keys_by_pass: dict[str, set[str]] = {}
        self.step_owners_by_prefix: dict[str, dict[str, str | None]] = {}
        self.execute_result_counts: dict[str, int] = {}
        self.assistant_messages: list[AssistantMessage] = []
        self.turn_parks: list[TurnParkedRecord] = []
        self.user_messages: list[UserMessageRecord] = []
        self.assistant_messages_by_run: dict[str, list[AssistantMessage]] = {}
        self.llm_requests_by_run: dict[str, list[LlmRequest]] = {}
        self.responded_generations: set[str] = set()
        self.user_messages_by_run: dict[str, list[UserMessageRecord]] = {}
        self.approval_decisions: dict[str, ApprovalDecided] = {}
        self.tool_parked: dict[str, ToolParked] = {}
        self.tool_parked_by_wake: dict[str, ToolParked] = {}
        self.consumed_delay_wakes: set[str] = set()
        self.terminal_run_ids: set[str] = set()
        for record in records:
            self._index(record)

    def _index(self, record: JournalRecord) -> None:
        """Add one record to the lookup indexes (offset-ordered records only)."""
        self._index_step(record)
        self._index_record(record)

    def _index_step(self, record: JournalRecord) -> None:
        """Index a record carrying a step_key under its step, pass and turn prefix."""
        if not isinstance(record, _STEP_RECORDS):
            return
        step_key = record.step_key
        self.step_records.setdefault(step_key, []).append(record)
        pass_id = record.pass_id
        if pass_id is not None:
            self.step_keys_by_pass.setdefault(pass_id, set()).add(step_key)
        prefix = step_key.rsplit(".c", 1)[0] if ".c" in step_key else step_key
        self.step_owners_by_prefix.setdefault(prefix, {})[step_key] = pass_id

    def _index_record(self, record: JournalRecord) -> None:
        """Index one record by kind (conversation records first, then control records)."""
        if isinstance(record, ExecuteResultRecord):
            current = self.execute_result_counts.get(record.tool_call_id, 0)
            self.execute_result_counts[record.tool_call_id] = current + 1
        elif isinstance(record, AssistantMessage):
            self.assistant_messages.append(record)
            if record.run_id is not None:
                self.assistant_messages_by_run.setdefault(record.run_id, []).append(record)
        elif isinstance(record, LlmRequest):
            if record.run_id is not None:
                self.llm_requests_by_run.setdefault(record.run_id, []).append(record)
        elif isinstance(record, TurnParkedRecord):
            self.turn_parks.append(record)
        elif isinstance(record, LlmResponse):
            self.responded_generations.add(record.generation_id)
        else:
            self._index_control(record)

    def _index_control(self, record: JournalRecord) -> None:
        """Index park/approval/wake/terminal records."""
        if isinstance(record, UserMessageRecord):
            self.user_messages.append(record)
            if record.run_id is not None:
                self.user_messages_by_run.setdefault(record.run_id, []).append(record)
        elif isinstance(record, ApprovalDecided):
            self.approval_decisions[record.call_id] = record
        elif isinstance(record, ToolParked):
            self.tool_parked[record.call_id] = record
            self.tool_parked_by_wake[record.wake_id] = record
        elif isinstance(record, WakeConsumed):
            if record.reason == "delay":
                self.consumed_delay_wakes.add(record.wake_id)
        elif isinstance(record, (TurnDoneRecord, TurnFailedRecord)) and record.run_id is not None:
            self.terminal_run_ids.add(record.run_id)

    def stamp(self, record: JournalRecord) -> JournalRecord:
        """Stamp missing ts/run_id fields on a record before it is appended."""
        update: dict[str, object] = {}
        if record.ts is None:
            update["ts"] = self.now_ts
        if record.run_id is None and self.run_id is not None:
            update["run_id"] = self.run_id
        return record.model_copy(update=update) if update else record

    def append(
        self,
        records: list[JournalRecord],
        stream_events: list[ClientStreamEvent] | None = None,
        *,
        key: str,
        fence: bool = False,
    ) -> AppendResult:
        """Atomically append records + outbox events with a deterministic key.

        The idempotency key is derived from the session, the observed tail, the
        lease token and the caller's action key. Including the lease token means a
        worker whose lease was fenced by a newer invocation can never have its
        append deduped against (and mistaken for) the new worker's commit.

        Args:
            records: Records to append.
            stream_events: Client-safe stream events committed atomically.
            key: Deterministic action key for this logical append.
            fence: When True, a replayed append (another worker already committed
                this exact key) raises AbortPassError(ABORT_LEASE_LOST) instead of
                returning; the caller must not dispatch the step.

        Returns:
            The AppendResult for a fresh commit (or a harmless replay when not fenced).

        Raises:
            AbortPassError: `fence` was set and the append was answered as a replay.
        """
        stamped = [self.stamp(record) for record in records]
        idempotency = f"{self.session_id}:{self.tail_offset}:{self.lease_token}:{key}"
        result = self.journal.append(
            self.session_id,
            self.tail_offset,
            self.lease_token,
            idempotency,
            stamped,
            stream_events or None,
        )
        if result.replayed:
            if fence:
                raise AbortPassError(ABORT_LEASE_LOST)
            return result
        for record, offset in zip(stamped, result.offsets, strict=True):
            stamped_record = record.model_copy(update={"offset": offset})
            self.records.append(stamped_record)
            self._index(stamped_record)
        self.tail_offset = result.next_offset
        return result


class JournalBridge(HostBridge):
    """Sequential HostBridge that journals every tools.call step.

    SPEC §5.4, §5.5.
    """

    def __init__(
        self,
        log: SessionLog,
        context: BridgeContext,
        registry: ToolRegistry,
        artifacts: ArtifactStore,
        *,
        crash: CrashHook | None = None,
    ) -> None:
        """Create a bridge for one execute pass (fresh passes start at context.start_n)."""
        self._log = log
        self._ctx = context
        self._registry = registry
        self._artifacts = artifacts
        self._crash = crash
        self._n = context.start_n
        self._calls = context.calls_before
        self._parks_this_pass = 0
        self._visited: set[str] = set()
        self.failure: Exception | None = None
        """The ArtifactStore error behind an ABORT_ARTIFACT abort, for drive to re-raise."""
        self.raised: BaseException | None = None
        """What the first failed host call raised; it ends the pass, whoever caught it."""
        self._closed = False

    @property
    def visited(self) -> set[str]:
        """Step keys this pass reached (used for replay-completeness checks)."""
        return set(self._visited)

    @property
    def next_index(self) -> int:
        """Step number after the last `tools.call`, journaled or not."""
        return self._n

    # ------------------------------------------------------------------ host fns

    @override
    def call(self, fn_name: str, args: dict[str, object]) -> object:
        """Serve one host call: discovery reads directly, tools.call through replay.

        Once a call has raised, every later one raises the same and does nothing else.

        Raises:
            RuntimeError: The bridge is closed.
        """
        if self._closed:
            msg = "the execute pass is over"
            raise RuntimeError(msg)
        if self.raised is not None:
            raise self.raised
        try:
            if fn_name == "tools.call":
                answer = self._tool_call(args.get("name", ""), _mapping(args.get("args")))
                return canonical_order(answer)
            return self._discovery(fn_name, args)
        except BaseException as exc:
            self.raised = exc
            raise

    def close(self) -> None:
        """Take no more calls: the script is over."""
        self._closed = True

    def _discovery(self, fn_name: str, args: dict[str, object]) -> object:
        """Serve a non-journaled discovery host function from registry/artifacts.

        SPEC §3.3.
        """
        field = _LOOKUP_ARGS.get(fn_name)
        if field is None:
            return {"status": "error", "code": "unknown_host_function", "fn": fn_name}
        value = args.get(field, "")
        if not isinstance(value, str):
            detail = f"{field} is not a string"
            return {"status": "error", "code": "invalid_arguments", "detail": detail}
        if fn_name == "tools.search":
            specs = sorted(self._registry.search_tools(value), key=lambda spec: spec.name)
            return [spec.model_dump(mode="json") for spec in specs]
        if fn_name == "tools.describe":
            return _spec_json(self._registry.get_tool(value))
        if fn_name == "skills.load":
            return _spec_json(self._registry.get_skill(value))
        return self._read_artifact(value)

    def _read_artifact(self, artifact_id: str) -> object:
        """Return UTF-8 text when decodable, else a base64 envelope, or an error dict.

        SPEC §3.3, §5.10.
        """
        try:
            data = self._artifacts.get(artifact_id)
        except Exception:  # noqa: BLE001  # store errors become tool-visible JSON, not crashes
            return {"status": "error", "code": "artifact_not_found", "artifact_id": artifact_id}
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            return {"encoding": "base64", "data": base64.b64encode(data).decode("ascii")}

    # ------------------------------------------------------------------ tools.call

    def _tool_call(self, name: object, tool_args: dict[str, object]) -> object:
        """Resolve or dispatch one tools.call according to its journaled state.

        Names and arguments come from sandboxed script code, so they are sanitized
        before hashing/journaling: NUL or a lone surrogate must never reach the
        journal adapter as a database error. Arguments that are not JSON values are
        answered with `invalid_arguments` and never dispatched.

        SPEC §5.4.
        """
        self._check_cancelled()
        tool_name = sanitize_text(name if isinstance(name, str) else "")
        self._calls += 1
        if self._calls > self._ctx.budget.max_tool_calls_per_turn:
            raise AbortPassError(ABORT_MAX_TOOL_CALLS)
        step_key = f"{self._ctx.run_id}.t{self._ctx.turn}.c{self._n}"
        self._n += 1
        self._visited.add(step_key)
        records = self._records_for(step_key)
        if not isinstance(name, str):
            return self._invalid_arguments(step_key, tool_name, records, "name is not a string")
        try:
            tool_args = cast("dict[str, object]", json_value(tool_args))
        except ValueError as exc:
            return self._invalid_arguments(step_key, tool_name, records, str(exc))
        digest = args_hash(tool_name, tool_args)
        self._verify_started(records, step_key, tool_name, digest)
        completed = [r for r in records if isinstance(r, StepCompleted)]
        if completed:
            return self._replay_completed(completed[-1])
        unconfirmed = [r for r in records if isinstance(r, StepUnconfirmed)]
        if unconfirmed:
            raise AbortPassError(ABORT_UNCONFIRMED, payload=unconfirmed[-1].unconfirmed)
        pending = [r for r in records if isinstance(r, StepPending)]
        if pending and not self._unsafe_retry_interrupted(tool_name, records, pending[-1]):
            return self._replay_pending(step_key, tool_name, tool_args, digest, pending[-1])
        if any(isinstance(r, StepStarted) for r in records):
            return self._replay_interrupted(step_key, tool_name, tool_args, digest, records)
        return self._resolve_fresh(step_key, tool_name, tool_args, digest, records)

    def _records_for(self, step_key: str) -> list[JournalRecord]:
        """All journal records for one step key, in offset order (indexed lookup)."""
        return self._log.step_records.get(step_key, [])

    def _verify_started(
        self, records: list[JournalRecord], step_key: str, tool_name: str, digest: str
    ) -> None:
        """Fail closed when a replayed call no longer matches a journaled attempt.

        A `step.completed` that names a tool answers a call that was never dispatched
        (SPEC §5.4) and is held to the same identity.
        """
        for record in records:
            if isinstance(record, StepStarted) and (
                record.tool != tool_name or record.args_hash != digest
            ):
                self._diverge(step_key, tool_name, "step identity mismatch")
            if (
                isinstance(record, StepCompleted)
                and record.tool is not None
                and (record.tool != tool_name or record.args_hash != digest)
            ):
                self._diverge(step_key, tool_name, "step identity mismatch")

    def _invalid_arguments(
        self, step_key: str, tool_name: str, records: list[JournalRecord], detail: str
    ) -> object:
        """Answer arguments that are not a JSON value, once; a replay gets the same answer.

        SPEC §5.4.
        """
        if not records:
            result: dict[str, object] = {
                "status": "error",
                "code": "invalid_arguments",
                "tool": tool_name,
                "detail": sanitize_text(detail),
            }
            return self._answer_without_dispatch(step_key, tool_name, None, result)
        recorded = [
            r
            for r in records
            if isinstance(r, StepCompleted) and r.tool == tool_name and r.args_hash is None
        ]
        if len(recorded) != len(records):
            self._diverge(step_key, tool_name, "step identity mismatch")
        return self._replay_completed(recorded[-1])

    def _answer_without_dispatch(
        self, step_key: str, tool_name: str, digest: str | None, result: dict[str, object]
    ) -> object:
        """Journal an error answered without dispatch, so a replay returns it again.

        The record is a `step.completed` with no `step.started` and no stream event.

        SPEC §5.4.
        """
        record, seen = self._completed(step_key, result, tool=tool_name, args_hash=digest)
        self._log.append([record], key=f"step.completed:{step_key}:undispatched")
        return seen

    def _unsafe_retry_interrupted(
        self, tool_name: str, records: list[JournalRecord], pending: StepPending
    ) -> bool:
        """True when an unsafe tool's post-wake retry started and never finished."""
        spec = self._registry.get_tool(tool_name)
        if (spec.policy if spec else ToolPolicy()).replay == "safe":
            return False
        return any(
            isinstance(r, StepStarted) and (r.offset or 0) > (pending.offset or 0) for r in records
        )

    def _replay_completed(self, completed: StepCompleted) -> object:
        """Return a cached completed result (identity already verified).

        SPEC §5.5.
        """
        if completed.artifact is not None:
            return completed.artifact.model_dump(mode="json")
        ref = completed.result_artifact
        if ref is not None:
            return self._artifact_io(lambda: json.loads(load_artifact(self._artifacts, ref)))
        return completed.result

    def _own_wake_fired(self, pending: StepPending) -> bool:
        """True when the delay park made for this pending step had its wake consumed."""
        for park in reversed(self._log.turn_parks):
            if (park.offset or 0) <= (pending.offset or 0):
                break
            if park.reason == "delay" and park.wake_id in self._log.consumed_delay_wakes:
                return True
        return False

    def _replay_pending(
        self,
        step_key: str,
        tool_name: str,
        tool_args: dict[str, object],
        digest: str,
        pending: StepPending,
    ) -> object:
        """Retry a pending call after its wake, or re-park without dispatching.

        SPEC §5.5.
        """
        if not self._own_wake_fired(pending):
            payload = {"step_key": step_key, "wake_at": pending.wake_at, "note": pending.note}
            raise AbortPassError(ABORT_DELAY_PARK, payload=payload)
        # A crash inside an earlier retry leaves its step.started behind; count it.
        started = [r.attempt for r in self._records_for(step_key) if isinstance(r, StepStarted)]
        attempt = max(pending.attempt, *started, 0) + 1
        if attempt > self._ctx.budget.restart_limit:
            return self._finish_with_error(step_key, tool_name, "restart_limit_exceeded")
        return self._retry(step_key, tool_name, tool_args, digest, attempt)

    def _replay_interrupted(
        self,
        step_key: str,
        tool_name: str,
        tool_args: dict[str, object],
        digest: str,
        records: list[JournalRecord],
    ) -> object:
        """Handle a crash after step.started: safe re-exec or fail-closed unconfirmed.

        SPEC §5.5.
        """
        spec = self._registry.get_tool(tool_name)
        policy = spec.policy if spec else ToolPolicy()
        attempts = sum(isinstance(r, StepStarted) for r in records)
        if policy.replay == "safe":
            if attempts >= self._ctx.budget.restart_limit:
                return self._finish_with_error(step_key, tool_name, "restart_limit_exceeded")
            return self._retry(step_key, tool_name, tool_args, digest, attempts + 1)
        unconfirmed = unconfirmed_for(self._registry, step_key, tool_name)
        self._unconfirm(step_key, tool_name, digest, unconfirmed, reason="worker_interrupted")
        raise AbortPassError(ABORT_UNCONFIRMED, payload=unconfirmed)

    def _retry(
        self,
        step_key: str,
        tool_name: str,
        tool_args: dict[str, object],
        digest: str,
        attempt: int,
    ) -> object:
        """Dispatch another attempt of a step, unless the run was cancelled or time is up."""
        self._check_cancelled()
        if self._ctx.past_deadline is not None and self._ctx.past_deadline():
            raise AbortPassError(ABORT_DEADLINE)
        handler = self._registry.get_handler(tool_name)
        if handler is None:
            # Answered before it is started again: the earlier start must not stay open.
            code = "tool_unavailable" if self._registry.get_tool(tool_name) else "unknown_tool"
            result: dict[str, object] = {"status": "error", "code": code, "tool": tool_name}
            return self._complete_with_error(step_key, tool_name, result)
        self._start(step_key, tool_name, digest, attempt)
        return self._dispatch(step_key, tool_name, tool_args, digest, attempt, handler=handler)

    def _resolve_fresh(
        self,
        step_key: str,
        tool_name: str,
        tool_args: dict[str, object],
        digest: str,
        records: list[JournalRecord],
    ) -> object:
        """Resolve a call with no terminal step record (fresh or approval-parked).

        A step with a `tool.parked` is resolved from that record before the live
        registry or policy is consulted, so a deploy between park and resume cannot
        change what the human decided.

        SPEC §5.4.
        """
        parked = [r for r in records if isinstance(r, ToolParked)]
        if parked:
            return self._resolve_parked(step_key, tool_name, tool_args, digest, parked[-1])
        spec = self._registry.get_tool(tool_name)
        handler = self._registry.get_handler(tool_name)
        missing = self._missing_tool(step_key, tool_name, digest, spec, handler)
        if missing is not None:
            return missing
        if spec is not None and spec.policy.approval == "required":
            pending = PendingHostCall(
                fn="tools.call", args={"name": tool_name, "args": tool_args}, step_key=step_key
            )
            raise ParkExecutionError(pending)
        self._start(step_key, tool_name, digest, 1)
        return self._dispatch(step_key, tool_name, tool_args, digest, 1, handler=handler)

    def _missing_tool(
        self,
        step_key: str,
        tool_name: str,
        digest: str,
        spec: object | None,
        handler: object | None,
    ) -> object | None:
        """The journaled error for an unknown or unavailable tool, or None when it exists."""
        if spec is None:
            code = "unknown_tool"
        elif handler is None:
            code = "tool_unavailable"
        else:
            return None
        result: dict[str, object] = {"status": "error", "code": code, "tool": tool_name}
        return self._answer_without_dispatch(step_key, tool_name, digest, result)

    def _resolve_parked(
        self,
        step_key: str,
        tool_name: str,
        tool_args: dict[str, object],
        digest: str,
        last: ToolParked,
    ) -> object:
        """Resolve a parked step from its latest `tool.parked` and decision.

        SPEC §5.4 rule 5, §5.7.
        """
        decision = self._decision_for(last.call_id)
        if decision is None:
            pending = PendingHostCall(
                fn="tools.call", args={"name": tool_name, "args": tool_args}, step_key=step_key
            )
            raise ParkExecutionError(pending)
        if last.tool != tool_name or args_hash(last.tool, last.args) != digest:
            self._diverge(step_key, tool_name, "parked call tool or arguments changed")
        if decision.decision == "rejected":
            return {"status": "rejected", "call_id": last.call_id, "reason": decision.reason}
        handler = self._registry.get_handler(tool_name)
        missing = self._missing_tool(
            step_key, tool_name, digest, self._registry.get_tool(tool_name), handler
        )
        if missing is not None:
            return missing
        self._start(step_key, tool_name, digest, 1)
        return self._dispatch(step_key, tool_name, tool_args, digest, 1, handler=handler)

    def _decision_for(self, call_id: str) -> ApprovalDecided | None:
        """Latest approval decision for a parked call id (indexed lookup)."""
        return self._log.approval_decisions.get(call_id)

    # ------------------------------------------------------------------ dispatch

    def _dispatch(  # noqa: PLR0913  # step identity + args + digest + attempt
        self,
        step_key: str,
        tool_name: str,
        tool_args: dict[str, object],
        digest: str,
        attempt: int,
        *,
        handler: Callable[..., object] | None = None,
    ) -> object:
        """Call the tool handler, journaling its outcome (or failing closed).

        SPEC §5.4.
        """
        resolved = handler or self._registry.get_handler(tool_name)
        spec = self._registry.get_tool(tool_name)
        policy = spec.policy if spec else ToolPolicy()
        if resolved is None:
            return {"status": "error", "code": "tool_unavailable", "tool": tool_name}
        self._crash_point("after_step.started", step_key)
        try:
            result = resolved(
                tool_args,
                ToolContext(
                    principal=self._ctx.principal,
                    correlation_id=step_key,
                    session_id=self._ctx.session_id,
                    deadline_at=self._ctx.deadline_at,
                ),
            )
        except (AbortPassError, ParkExecutionError):
            raise
        except Exception as exc:  # noqa: BLE001  # tool failures are data: retry or unconfirm
            return self._handle_tool_exception(
                step_key, tool_name, tool_args, digest, attempt, policy=policy, exc=exc
            )
        self._crash_point("before_step.completed", step_key)
        return self._record_result(
            step_key, tool_name, digest, attempt, policy=policy, result=result
        )

    def _handle_tool_exception(  # noqa: PLR0913  # step identity + attempt + policy + error
        self,
        step_key: str,
        tool_name: str,
        tool_args: dict[str, object],
        digest: str,
        attempt: int,
        *,
        policy: ToolPolicy,
        exc: Exception,
    ) -> object:
        """Unsafe exception -> unconfirmed abort; safe -> bounded retry."""
        if policy.replay == "unsafe":
            unconfirmed = unconfirmed_for(self._registry, step_key, tool_name)
            self._unconfirm(step_key, tool_name, digest, unconfirmed, reason="tool_exception")
            raise AbortPassError(ABORT_UNCONFIRMED, payload=unconfirmed) from exc
        if attempt < self._ctx.budget.restart_limit:
            return self._retry(step_key, tool_name, tool_args, digest, attempt + 1)
        return self._finish_with_error(
            step_key, tool_name, "restart_limit_exceeded", detail=str(exc)
        )

    def _record_result(  # noqa: PLR0913  # step identity + attempt + policy + result
        self,
        step_key: str,
        tool_name: str,
        digest: str,
        attempt: int,
        *,
        policy: ToolPolicy,
        result: object,
    ) -> object:
        """Journal a handler return: Pending, ArtifactRef or a plain JSON value.

        SPEC §5.4.
        """
        if isinstance(result, Pending):
            wake_at = _utc_timestamp(result.wake_at)
            if wake_at is None:
                return self._finish_with_error(step_key, tool_name, "invalid_wake_at")
            pending = result.model_copy(update={"wake_at": wake_at})
            return self._record_pending(step_key, tool_name, attempt, pending)
        if isinstance(result, ArtifactRef):
            self._log.append(
                [StepCompleted(step_key=step_key, artifact=result, pass_id=self._ctx.pass_id)],
                [ToolCompletedEvent(step_key=step_key, tool=tool_name, status="ok")],
                key=f"step.completed:{step_key}",
            )
            return result.model_dump(mode="json")
        try:
            value = json_value(result)
        except ValueError as exc:
            return self._reject_result(step_key, tool_name, digest, policy, str(exc))
        mark = sanitize_mark(result.model_dump() if isinstance(result, BaseModel) else result)
        record, seen = self._completed(step_key, value, mark)
        self._log.append(
            [record],
            [ToolCompletedEvent(step_key=step_key, tool=tool_name, status="ok")],
            key=f"step.completed:{step_key}",
        )
        return seen

    def _reject_result(
        self, step_key: str, tool_name: str, digest: str, policy: ToolPolicy, problem: str
    ) -> object:
        """The handler ran but returned no JSON value: error if safe, else unconfirmed."""
        if policy.replay == "safe":
            return self._finish_with_error(step_key, tool_name, "invalid_result", detail=problem)
        unconfirmed = unconfirmed_for(self._registry, step_key, tool_name)
        reason = f"invalid_result: {problem}"
        self._unconfirm(step_key, tool_name, digest, unconfirmed, reason=reason)
        raise AbortPassError(ABORT_UNCONFIRMED, payload=unconfirmed)

    def _record_pending(
        self, step_key: str, tool_name: str, attempt: int, pending: Pending
    ) -> object:
        """Park on Pending unless max_wakeups is exhausted (then return WaitLimitExceeded).

        SPEC §5.4, §5.7.
        """
        delay_parks = self._ctx.delay_parks + self._parks_this_pass
        if delay_parks >= self._ctx.budget.max_wakeups:
            limited = WaitLimitExceeded(note=pending.note)
            record, seen = self._completed(step_key, limited.model_dump(mode="json"))
            self._log.append(
                [record],
                [ToolCompletedEvent(step_key=step_key, tool=tool_name, status="ok")],
                key=f"step.completed:{step_key}",
            )
            return seen
        self._log.append(
            [
                StepPending(
                    sanitized=pending.sanitized,
                    raw_sha256=pending.raw_sha256,
                    step_key=step_key,
                    tool=tool_name,
                    wake_at=pending.wake_at,
                    note=pending.note,
                    attempt=attempt,
                    pass_id=self._ctx.pass_id,
                )
            ],
            key=f"step.pending:{step_key}",
        )
        self._parks_this_pass += 1
        payload = {"step_key": step_key, "wake_at": pending.wake_at, "note": pending.note}
        raise AbortPassError(ABORT_DELAY_PARK, payload=payload)

    # ------------------------------------------------------------------ helpers

    def _start(self, step_key: str, tool_name: str, digest: str, attempt: int) -> None:
        """Journal step.started and stream tool.started BEFORE dispatch.

        The append is fenced: if it is answered as an idempotent replay, another
        worker already committed this step under a newer lease, so this pass aborts
        without dispatching the tool (never execute one step_key twice).
        """
        self._log.append(
            [
                StepStarted(
                    step_key=step_key,
                    tool=tool_name,
                    args_hash=digest,
                    attempt=attempt,
                    pass_id=self._ctx.pass_id,
                )
            ],
            [ToolStartedEvent(step_key=step_key, tool=tool_name)],
            key=f"step.started:{step_key}:{attempt}",
            fence=True,
        )

    def _unconfirm(
        self,
        step_key: str,
        tool_name: str,
        digest: str,
        unconfirmed: Unconfirmed,
        *,
        reason: str,
    ) -> None:
        """Journal step.unconfirmed and stream tool.completed(unconfirmed).

        SPEC §5.5.
        """
        self._log.append(
            [
                StepUnconfirmed(
                    step_key=step_key,
                    tool=tool_name,
                    args_hash=digest,
                    unconfirmed=unconfirmed,
                    reason=reason,
                    pass_id=self._ctx.pass_id,
                )
            ],
            [ToolCompletedEvent(step_key=step_key, tool=tool_name, status="unconfirmed")],
            key=f"step.unconfirmed:{step_key}",
        )

    def _finish_with_error(
        self, step_key: str, tool_name: str, code: str, detail: str | None = None
    ) -> object:
        """Journal a terminal error result and return its JSON."""
        result: dict[str, object] = {"status": "error", "code": code, "step_key": step_key}
        if detail is not None:
            result["detail"] = sanitize_text(detail)
        return self._complete_with_error(step_key, tool_name, result, sanitize_mark(detail))

    def _complete_with_error(
        self,
        step_key: str,
        tool_name: str,
        result: dict[str, object],
        mark: SanitizeMark | None = None,
    ) -> object:
        """Journal an error as a started step's completion and stream it."""
        record, seen = self._completed(step_key, result, mark)
        self._log.append(
            [record],
            [ToolCompletedEvent(step_key=step_key, tool=tool_name, status="error")],
            key=f"step.completed:{step_key}:error",
        )
        return seen

    def _completed(
        self,
        step_key: str,
        value: object,
        mark: SanitizeMark | None = None,
        *,
        tool: str | None = None,
        args_hash: str | None = None,
    ) -> tuple[StepCompleted, object]:
        """`step.completed` for a JSON value, and the value as the script gets it.

        Past the inline limit the value is stored as an artifact, and the script gets it
        parsed from the stored canonical JSON, as every replay does.

        SPEC §5.10.
        """
        data = canonical_json(value).encode("utf-8")
        ref, seen = None, value
        if len(data) > self._ctx.inline_limit_bytes:
            ref = self._artifact_io(lambda: self._artifacts.put(data, "application/json"))
            seen = json.loads(data)
        record = StepCompleted(
            step_key=step_key,
            result=value if ref is None else None,
            result_artifact=ref,
            pass_id=self._ctx.pass_id,
            tool=tool,
            args_hash=args_hash,
            sanitized=mark is not None and mark.sanitized,
            raw_sha256=None if mark is None else mark.raw_sha256,
        )
        return record, seen

    def _artifact_io[T](self, work: Callable[[], T]) -> T:
        """Run ArtifactStore work so its failure fails the drive, not the script."""
        try:
            return work()
        except Exception as exc:
            self.failure = exc
            raise AbortPassError(ABORT_ARTIFACT) from exc

    def _check_cancelled(self) -> None:
        """Abort the pass when the run's cancel flag is set."""
        if self._ctx.cancel_requested is not None and self._ctx.cancel_requested():
            raise AbortPassError(ABORT_CANCELLED)

    def _diverge(self, step_key: str, tool_name: str, detail: str) -> None:
        """Fail closed: abort the pass with a ReplayDiverged payload."""
        payload = ReplayDiverged(step_key=step_key, tool=tool_name, detail=detail)
        raise AbortPassError(ABORT_REPLAY_DIVERGED, payload=payload)

    def _crash_point(self, point: str, step_key: str) -> None:
        """Invoke the injected crash hook (tests simulate the worker dying here)."""
        if self._crash is not None:
            self._crash(point, step_key)


def _utc_timestamp(value: str) -> str | None:
    """A tool's `wake_at` in UTC (no timezone means UTC), or None when unreadable."""
    try:
        moment = datetime.fromisoformat(value)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=UTC)
        return format_timestamp(moment)
    except (ValueError, OverflowError):
        return None


def _spec_json(spec: object) -> object:
    """Dump a spec to JSON, or return an unknown-tool error when absent."""
    if spec is None:
        return {"status": "error", "code": "unknown_tool"}
    if isinstance(spec, BaseModel):
        return spec.model_dump(mode="json")
    return spec


def _mapping(value: object) -> dict[str, object]:
    """Coerce a host-call argument to a string-keyed mapping."""
    if isinstance(value, dict):
        return {str(key): item for key, item in value.items()}
    return {}


__all__ = [
    "ABORT_DELAY_PARK",
    "ABORT_MAX_TOOL_CALLS",
    "ABORT_REPLAY_DIVERGED",
    "ABORT_UNCONFIRMED",
    "BridgeContext",
    "CrashHook",
    "JournalBridge",
    "SessionLog",
]
