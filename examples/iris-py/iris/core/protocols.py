"""Protocol traits (ports) that adapters implement and iris.core depends on.

iris.core imports only the standard library and Pydantic. Adapters provide storage,
sandbox execution, model calls and host integrations behind these Protocols. Unless
stated otherwise, methods are synchronous; a host may run drive() in a worker thread
if it needs async ingress.

Ports:
  - Journal: durable append-only session log with fenced lease + CAS + outbox stream.
  - StreamSink: one-shot catch-up reader for the client-safe outbox stream.
  - Sandbox / HostBridge / SandboxSession: disposable CodeMode execution.
  - ModelClient: raw-wire chat completion boundary.
  - ToolRegistry / ToolHandler: dynamic tools and skills exposed via host functions.
  - ArtifactStore: content-addressed blobs for ArtifactRef spill.
  - Clock / IdGen / Scheduler / Summarizer: injectable side-effect seams.
"""

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

from iris.core.types import (
    AppendResult,
    ArtifactRef,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ClientStreamEvent,
    JournalRead,
    JournalRecord,
    LeaseToken,
    Manifest,
    ModelEvent,
    Principal,
    Rehydration,
    SandboxContext,
    SandboxResult,
    SkillSpec,
    StreamPage,
    ToolSpec,
)


@dataclass(frozen=True, slots=True)
class ToolContext:
    """Per-call context passed to a ToolHandler.

    Attributes:
        principal: Authenticated caller identity; tools forward credentials/scopes.
        correlation_id: Deterministic id equal to the host call's step_key. Tools with
            external side effects should stamp it (plus run_id if composed) into any
            reference or idempotency field so reconciliation reads can trace the call.
        session_id: Session being driven, when available.
        deadline_at: The invocation's deadline, when it has one. A handler MUST bound any
            blocking call by the time left before it (SPEC §3.1).

    SPEC §3.5.
    """

    principal: Principal
    correlation_id: str
    session_id: str | None = None
    deadline_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class ModelResult:
    """Result of a successful ModelClient.complete() call.

    Attributes:
        raw_request: Exact JSON body sent upstream (raw wire audit; kept in journal).
        raw_response: Exact JSON body received upstream (raw wire audit).
        response: Parsed ChatResponse.
        events: Text deltas or abort notices produced while generating; the loop
            stamps them with its generation_id and turns them into stream events.
        cost_usd: Cost computed by the adapter, or None to fall back to
            response.usage.cost (or 0.0).

    SPEC §3.4.
    """

    raw_request: dict[str, Any]
    raw_response: dict[str, Any]
    response: ChatResponse
    events: list[ModelEvent]
    cost_usd: float | None = None


class Journal(Protocol):
    """Durable, append-only, per-session journal with fenced leases and a stream outbox.

    Records are stored in one linear order per session starting at offset 0. A session
    is created implicitly by acquire_lease() on an unknown session_id. read() on an
    unknown session returns JournalRead(records=[], tail_offset=0).

    SPEC §3.1, §5.13.
    """

    def read(self, session_id: str, from_offset: int = 0) -> JournalRead:
        """Return records with offset >= from_offset in order, plus the session tail.

        Args:
            session_id: Session to read.
            from_offset: First 0-based offset to include.

        Returns:
            JournalRead with offset-stamped records and tail_offset (next free offset).
        """

    def append(  # noqa: PLR0913, PLR0917  # signature fixed by the Journal spec
        self,
        session_id: str,
        expected_offset: int,
        lease_token: LeaseToken,
        idempotency_key: str,
        records: list[JournalRecord],
        stream_events: list[ClientStreamEvent] | None = None,
    ) -> AppendResult:
        """Atomically append records and outbox stream events (CAS + lease + idempotency).

        In one transaction the adapter MUST:
          1. Verify lease_token is the session's current unexpired lease; else raise
             LeaseError.
          2. Look up idempotency_key for this session. If it was already committed with
             the same request payload, return the stored AppendResult with
             replayed=True and append nothing. If the payload differs, raise
             IdempotentReplayError.
          3. Verify tail_offset == expected_offset; else raise ConflictError without
             writing anything.
          4. Assign consecutive offsets expected_offset..expected_offset+n-1 to
             records, insert them, and insert stream_events into the outbox with
             consecutive per-stream offsets (0-based) in the same transaction.
          5. Advance tail_offset and commit.

        Args:
            session_id: Session being appended to.
            expected_offset: Tail offset observed by the caller (CAS guard).
            lease_token: Token from acquire_lease(); fences stale workers.
            idempotency_key: Caller-generated unique key for this logical append.
            records: Journal records to append (offsets/ts are assigned/stamped here or
                by the caller; returned offsets always reflect storage).
            stream_events: Client-safe events committed atomically with the records.

        Returns:
            AppendResult with next_offset, assigned record offsets and replayed flag.

        Raises:
            ConflictError: expected_offset does not match the current tail.
            LeaseError: lease_token is missing, stale or expired.
            IdempotentReplayError: idempotency_key was reused with a different payload.
        """

    def acquire_lease(self, session_id: str, ttl_s: float, now: datetime) -> LeaseToken:
        """Acquire the single-writer lease for a session (row-level, not advisory).

        Creates the session row if absent. Fails fast with LeaseError if another
        non-expired lease is held. The lease expires at now + ttl_s (adapter clock is
        authoritative for expiry checks on append).

        Args:
            session_id: Session to lock.
            ttl_s: Lease lifetime in seconds (set >= remaining invocation time + skew).
            now: Timezone-aware UTC time supplied by the caller.

        Returns:
            A fresh opaque LeaseToken.
        """

    def release_lease(self, session_id: str, lease_token: LeaseToken) -> None:
        """Release the lease if lease_token is still current; stale tokens raise LeaseError.

        Callers should treat LeaseError on release as benign (the lease already expired
        or was fenced by a newer invocation).
        """

    def fork(self, source_session_id: str, at_offset: int, new_session_id: str) -> None:
        """Create new_session_id inheriting source history with offset < at_offset.

        Prior rows are NOT copied: the new session stores only a pointer (source id +
        at_offset) and its own new records starting at offset at_offset. Reading the
        forked session merges the inherited prefix with its own suffix. Compaction
        records in the inherited prefix remain visible to read_from_latest_compaction.

        Args:
            source_session_id: Session to branch from.
            at_offset: Exclusive prefix length; new session tail_offset starts here.
            new_session_id: Fresh session id to create.

        Raises:
            ConflictError: new_session_id already exists, or at_offset is out of range.
        """

    def read_from_latest_compaction(self, session_id: str) -> Rehydration:
        """Return the latest compaction anchor and only the records after it.

        Scans for the highest-offset CompactionRecord with offset < tail_offset.
        Returns Rehydration(compaction=anchor, records=records with offset >
        anchor.offset, tail_offset=tail), or compaction=None with all records if none
        exists. This keeps per-turn rehydration O(tail), never O(history).
        """

    def read_stream(self, session_id: str, offset: int, limit: int = 100) -> StreamPage:
        """Read outbox stream events for the session stream from `offset`.

        Args:
            session_id: Stream id (one client stream per session).
            offset: First stream offset to return (the previous page's next_offset).
            limit: Maximum events to return in one page.

        Returns:
            StreamPage with offset-stamped events, next_offset cursor, up_to_date flag
            (True when no further events are currently available) and closed flag
            (False in this version; True only if the adapter finalized/closed the stream).

        Raises:
            StreamPositionGoneError: `offset` is before the earliest event still kept.
        """

    def request_cancel(self, session_id: str, run_id: str) -> None:
        """Durably set the cancel flag of one run (SPEC §3.1).

        One small write that needs no lease and never waits for its holder: it touches
        no record, offset, stream event or lease. Idempotent. A session that does not
        exist is left alone (nothing is created), and a flag for a run that is over has
        no effect; either may be discarded once the run has ended. A fork does not
        inherit flags.
        """

    def cancel_requested(self, session_id: str, run_id: str) -> bool:
        """Read the cancel flag of one run. Needs no lease."""


class StreamSink(Protocol):
    """Read side of the durable client stream. Writes go through Journal.append outbox.

    In this design there is no publish() on StreamSink: client-safe events are
    committed transactionally with journal records via Journal.append(stream_events)
    so a journal commit can never diverge from the client stream.

    SPEC §3.2.
    """

    def read(self, stream_id: str, offset: int) -> StreamPage:
        """One-shot catch-up read of client-safe events starting at `offset`.

        Args:
            stream_id: Stream id (session_id in this version).
            offset: First stream offset to return; 0 starts from the beginning.

        Returns:
            StreamPage(events, next_offset, up_to_date, closed). Events are ordered by
            offset and carry offset >= the requested offset.

        Raises:
            StreamPositionGoneError: `offset` is before the earliest event still kept.
        """


class HostBridge(Protocol):
    """Callback boundary every sandbox host call crosses back into the core.

    Core behavior per call:
      - Cached completed step_key: return cached result after verifying tool and
        args_hash (mismatch aborts with replay_diverged).
      - Interrupted in-flight unsafe step: record unconfirmed and raise AbortPassError.
      - Approval required and not yet approved: raise ParkExecutionError(pending_call)
        so the sandbox snapshots (if supported) and returns Parked.
      - Otherwise: append step.started before dispatch, execute the tool, then append
        step.completed / step.pending / step.unconfirmed.

    Calls are strictly sequential (never concurrent) in this version so step_key ordering is
    deterministic during replay-from-line-1.

    SPEC §3.3.
    """

    def call(self, fn_name: str, args: dict[str, Any]) -> object:
        """Handle one host call (`tools.call`, `tools.search`, `skills.load`, ...).

        Args:
            fn_name: Logical host function name (see DEFAULT_HOST_FUNCTIONS).
            args: JSON-native argument mapping.

        Returns:
            A JSON-native value, Pending, ArtifactRef, Unconfirmed or ReplayDiverged.

        Raises:
            ParkExecutionError: Pause the pass for approval parking.
            AbortPassError: Stop the pass immediately (unconfirmed, replay_diverged,
                wait budget exhausted).
        """


class SandboxSession(Protocol):
    """One disposable execution session opened for a single execute pass.

    SPEC §3.3.
    """

    def execute(
        self,
        code: str,
        bridge: HostBridge,
        state_blob: bytes | None = None,
    ) -> SandboxResult:
        """Execute CodeMode source code in a fresh context.

        Args:
            code: Python source produced by the model's execute tool call.
            bridge: Host call handler; every host call must go through bridge.call().
            state_blob: Snapshot bytes from a previous Parked result when resuming on a
                snapshot-capable sandbox, or None to start from line 1.

        Returns:
            Completed (normal finish), Parked (paused at a host call for approval) or
            Failed (script error / timeout). Must not let script catch
            ParkExecutionError or AbortPassError raised by bridge.call().
        """

    def close(self) -> None:
        """Release all underlying resources (workers, memory, connections)."""


class Sandbox(Protocol):
    """Factory for disposable CodeMode execution sessions.

    `supports_snapshot` is True when execute() can pause at a host call and return
    Parked with a resumable state_blob (pydantic-monty); False means approval resume
    replays the script from line 1 with cached step results.

    SPEC §3.3.
    """

    supports_snapshot: bool

    def open(self, context: SandboxContext) -> AbstractContextManager[SandboxSession]:
        """Open a disposable session; use as a context manager so close() always runs.

        open() injects host function names (context.host_functions), limits and session
        identity. No script state may leak across sessions or into future sessions.
        """


class ModelClient(Protocol):
    """Vendored wire boundary for chat completion (OpenRouter/OpenAI chat format).

    SPEC §3.4.
    """

    def complete(self, request: ChatRequest) -> ModelResult:
        """Send one chat completion request and return raw wire data plus parsed reply.

        Must never stream deltas directly to clients; return them in ModelResult.events
        so the loop commits them transactionally with the journal.

        Args:
            request: Wire-level chat request.

        Returns:
            ModelResult with raw request/response JSON, parsed response and events.

        Raises:
            ModelCallError: On HTTP, transport, parse or aborted-generation failures.
        """


class DeadlineAwareModelClient(Protocol):
    """A ModelClient that bounds its own wall time by the invocation deadline.

    `drive()` passes `deadline_at` to a client whose `complete` declares that parameter
    and calls any other client with the request alone.

    SPEC §3.4.
    """

    def complete(self, request: ChatRequest, deadline_at: datetime | None = None) -> ModelResult:
        """Send one chat completion request, finishing (or failing) before `deadline_at`.

        Raises:
            ModelCallError: On failure, including a deadline that has passed or would pass
                before the request can finish (retryable).
        """


ToolHandler = Callable[[dict[str, Any], ToolContext], object]
"""Handler signature: handler(args, ctx) -> JSON value | Pending | ArtifactRef.

Handlers may raise exceptions; the core treats an exception after dispatch as an
unknown outcome (safe tools may retry up to restart_limit, unsafe tools become
Unconfirmed and abort the pass).
"""


class ToolRegistry(Protocol):
    """Dynamic registry of tools and skills for a session/principal.

    The registry may change between turns; drive() diffs manifest() against the last
    announced manifest and emits an append-only runtime.update record when it changes.

    SPEC §3.5.
    """

    def manifest(self) -> Manifest:
        """Return the current manifest snapshot (tools and skills)."""

    def get_tool(self, name: str) -> ToolSpec | None:
        """Return the ToolSpec for `name`, or None when unknown."""

    def get_handler(self, name: str) -> ToolHandler | None:
        """Return the callable handler for `name`, or None when unknown."""

    def search_tools(self, query: str) -> list[ToolSpec]:
        """Return tools matching `query` (backing the tools.search host function)."""

    def list_skills(self) -> list[SkillSpec]:
        """Return all skills available for progressive discovery."""

    def get_skill(self, name: str) -> SkillSpec | None:
        """Return the SkillSpec for `name`, or None when unknown."""


class ArtifactStore(Protocol):
    """Content-addressed blob storage backing ArtifactRef spill and artifacts.read.

    SPEC §3.5.
    """

    def put(self, data: bytes, mime_type: str) -> ArtifactRef:
        """Store bytes and return an ArtifactRef (sha256/size computed by adapter)."""

    def get(self, artifact_id: str) -> bytes:
        """Fetch bytes by artifact id; raises ArtifactNotFoundError when missing."""


class Clock(Protocol):
    """Injectable UTC clock so drive() and tests are deterministic.

    SPEC §3.6.
    """

    def now(self) -> datetime:
        """Return the current timezone-aware UTC timestamp."""


class IdGen(Protocol):
    """Injectable deterministic id generator.

    Kinds used by the core: "session", "run", "wake", "call", "generation". Tests
    inject a counter-based generator; production may use UUIDs.

    SPEC §3.6.
    """

    def new_id(self, kind: str) -> str:
        """Return a fresh unique id for the given kind."""


class Scheduler(Protocol):
    """Host port for arming a persistent wakeup when a turn parks with reason delay.

    Core never sleeps and never schedules: when TurnParked(reason="delay", wake_id,
    wake_at) is returned, the host adapter calls schedule_wake(session_id, wake_id,
    wake_at). When the timer fires, the host calls drive() with ResumeDelay(wake_id).
    Stale wakeups are harmless: drive() returns NoOp if wake_id is not the active park.

    SPEC §3.6.
    """

    def schedule_wake(self, session_id: str, wake_id: str, wake_at: str) -> None:
        """Schedule a ResumeDelay(wake_id) invocation at RFC 3339 UTC time `wake_at`."""


class Summarizer(Protocol):
    """Produces wire-valid summary messages for a compaction record.

    The summarizer must return ChatMessages that are safe to prepend to future
    requests: role system/user/assistant only, no tool_calls, no tool messages and no
    empty content. The loop stores them in CompactionRecord.summary_messages.

    SPEC §3.6.
    """

    def summarize(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        """Summarize projected history into wire-valid summary messages."""
