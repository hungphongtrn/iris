"""Errors and control-flow signals shared by iris.core protocols."""

from typing import Any

from iris.core.types import ModelEvent, PendingHostCall


class IrisError(Exception):
    """Base class for all iris errors."""


class ConflictError(IrisError):
    """Journal append failed CAS: `expected_offset` did not match the current tail.

    Also raised when fork() targets an existing session or an offset beyond the tail.

    SPEC §3.1, §5.11.
    """

    def __init__(self, session_id: str, expected_offset: int, actual_offset: int) -> None:
        """Store the session id and the expected/actual offsets."""
        self.session_id = session_id
        self.expected_offset = expected_offset
        self.actual_offset = actual_offset
        super().__init__(
            f"session {session_id}: expected offset {expected_offset}, actual {actual_offset}"
        )


class LeaseError(IrisError):
    """Session lease missing, expired, not owned by the caller, or already held.

    SPEC §5.11.
    """


class IdempotentReplayError(IrisError):
    """An idempotency_key was reused with a different payload.

    Reusing a key with the identical payload is not an error: append() returns the
    original AppendResult with replayed=True.

    SPEC §3.1, §5.11.
    """

    def __init__(self, session_id: str, idempotency_key: str) -> None:
        """Store the session id and conflicting idempotency key."""
        self.session_id = session_id
        self.idempotency_key = idempotency_key
        super().__init__(f"session {session_id}: idempotency key reused with different payload")


IdempotentReplay = IdempotentReplayError
"""Alias kept for callers that catch IdempotentReplay by name."""


class StreamPositionGoneError(IrisError):
    """A stream read started before the earliest event still kept.

    The host deleted older events. `earliest_offset` is the lowest offset still kept, or
    the stream's tail (the next offset to be assigned) when none is kept.

    SPEC §3.1, §5.13.
    """

    code = "stream_position_gone"

    def __init__(self, session_id: str, offset: int, earliest_offset: int) -> None:
        """Store the session id, the requested offset and the earliest readable one."""
        self.session_id = session_id
        self.offset = offset
        self.earliest_offset = earliest_offset
        super().__init__(
            f"session {session_id}: stream offset {offset} is gone, "
            f"earliest offset is {earliest_offset}"
        )


class JournalIntegrityError(IrisError):
    """drive() found the journal and the core disagreeing about one commit.

    An append whose idempotency key was already used with a different payload means a
    nondeterministic core step or a journal defect, never a lost lease (a fenced worker's
    key carries its own lease token). It is not retryable: the same input fails again.

    SPEC §5.1 step 4, §5.13.
    """

    code = "journal_integrity"

    def __init__(self, session_id: str, detail: str) -> None:
        """Store the session id and what disagreed."""
        self.session_id = session_id
        self.detail = detail
        super().__init__(f"session {session_id}: journal integrity violation: {detail}")


class UnsupportedAnchorError(IrisError):
    """The latest compaction anchor has a missing or unknown `anchor_version`."""

    def __init__(self, session_id: str, version: int | None) -> None:
        """Store the session id and the version found on the anchor."""
        self.session_id = session_id
        self.version = version
        super().__init__(
            f"session {session_id}: unsupported compaction anchor version {version!r}; "
            "the session cannot be rehydrated by this reader"
        )


class ArtifactNotFoundError(IrisError):
    """ArtifactStore.get() was called with an unknown artifact id."""


class ParkExecutionError(Exception):
    """Control-flow exception raised by HostBridge.call() to pause the sandbox pass.

    Sandbox adapters MUST catch it at the host-call boundary (never let script code
    catch it), take a snapshot if supported, and return SandboxResult Parked(
    pending_call=exc.pending_call, state_blob=snapshot_or_none).

    SPEC §2.7.
    """

    def __init__(self, pending_call: PendingHostCall) -> None:
        """Store the host call the sandbox paused on."""
        self.pending_call = pending_call
        super().__init__(f"park execution at {pending_call.step_key} ({pending_call.fn})")


class AbortPassError(Exception):
    """Control-flow exception raised by HostBridge.call() to stop the sandbox pass now.

    Used on unconfirmed unsafe tool outcomes, replay_diverged and wait-budget aborts.
    Sandbox adapters MUST NOT deliver it to script code and should let it propagate out
    of execute() (or, if impossible, return Failed(error="abort:<reason>")).

    SPEC §2.7, §5.6.
    """

    def __init__(self, reason: str, payload: object = None) -> None:
        """Store the machine-readable reason and optional JSON payload."""
        self.reason = reason
        self.payload = payload
        super().__init__(f"abort pass: {reason}")


class ModelCallError(IrisError):
    """ModelClient.complete() failed (HTTP error, timeout, aborted stream, bad JSON).

    Carries whatever raw wire data and partial events were observed so the loop can
    emit generation.aborted and keep its raw-wire audit trail.

    SPEC §3.4.
    """

    def __init__(
        self,
        message: str,
        *,
        raw_request: dict[str, Any] | None = None,
        raw_response: dict[str, Any] | None = None,
        events: list[ModelEvent] | None = None,
        retryable: bool = True,
    ) -> None:
        """Store message, raw wire payloads, partial events and retryability."""
        self.raw_request = raw_request
        self.raw_response = raw_response
        self.events: list[ModelEvent] = list(events or [])
        self.retryable = retryable
        super().__init__(message)
