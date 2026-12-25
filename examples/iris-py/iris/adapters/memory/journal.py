"""In-memory Journal: CAS appends, fenced leases, idempotency, outbox and fork.

Used by the conformance runner and unit tests. It is intentionally strict: every
check the Postgres adapter must perform (lease ownership + expiry, idempotency
payload equality, CAS tail match, atomic record + stream commit) happens here
under one lock, so conformance vectors exercise the same contract.
"""

import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import override

from iris.core.canonical import canonical_json
from iris.core.errors import (
    ConflictError,
    IdempotentReplayError,
    LeaseError,
    StreamPositionGoneError,
)
from iris.core.protocols import Journal
from iris.core.types import (
    AppendResult,
    ClientStreamEvent,
    CompactionRecord,
    JournalRead,
    JournalRecord,
    LeaseToken,
    Rehydration,
    StreamPage,
)


def _utc_now() -> datetime:
    """Default wall clock (tests inject a deterministic one)."""
    return datetime.now(UTC)


class _Session:
    """One session row: a fork pointer plus its own suffix of records and stream."""

    def __init__(self, source: "_Session | None" = None, base_offset: int = 0) -> None:
        self.source = source
        self.base_offset = base_offset
        self.records: list[JournalRecord] = []
        self.tail = base_offset
        self.lease_token: LeaseToken | None = None
        self.lease_expires: datetime | None = None
        self.lease_seq = 0
        self.idempotency: dict[str, tuple[str, AppendResult]] = {}
        self.stream: list[ClientStreamEvent] = []
        """Kept stream events: a suffix of everything committed."""
        self.stream_tail = 0
        """Next stream offset to assign; deleting events never moves it."""
        self.cancels: set[str] = set()
        """Run ids whose cancel flag is set; a fork starts with none."""


class InMemoryJournal(Journal):
    """Thread-safe in-memory implementation of the Journal protocol."""

    def __init__(self, clock: Callable[[], datetime] | None = None) -> None:
        """Create an empty journal; `clock` governs lease expiry for appends."""
        self._lock = threading.RLock()
        self._sessions: dict[str, _Session] = {}
        self._clock = clock or _utc_now

    # ------------------------------------------------------------------ internals

    def _session(self, session_id: str) -> _Session | None:
        return self._sessions.get(session_id)

    def _require(self, session_id: str) -> _Session:
        session = self._sessions.get(session_id)
        if session is None:
            msg = f"unknown session {session_id}"
            raise LeaseError(msg)
        return session

    def _prefix(self, session: _Session) -> list[JournalRecord]:
        """Materialize the visible record list without copying at fork time."""
        if session.source is None:
            return list(session.records)
        inherited = self._prefix(session.source)
        return inherited[: session.base_offset] + list(session.records)

    def _check_lease(self, session: _Session, token: LeaseToken) -> None:
        if session.lease_token is None or token != session.lease_token:
            msg = "lease token is not current"
            raise LeaseError(msg)
        if session.lease_expires is not None and self._clock() >= session.lease_expires:
            msg = "lease expired"
            raise LeaseError(msg)

    # ------------------------------------------------------------------ API

    @override
    def read(self, session_id: str, from_offset: int = 0) -> JournalRead:
        """Return records from `from_offset` plus the session tail."""
        with self._lock:
            session = self._session(session_id)
            if session is None:
                return JournalRead(records=[], tail_offset=0)
            return JournalRead(
                records=self._prefix(session)[from_offset:],
                tail_offset=session.tail,
            )

    @override
    def append(  # signature fixed by the Journal spec
        self,
        session_id: str,
        expected_offset: int,
        lease_token: LeaseToken,
        idempotency_key: str,
        records: list[JournalRecord],
        stream_events: list[ClientStreamEvent] | None = None,
    ) -> AppendResult:
        """Atomically append records + stream events after lease, replay and CAS checks."""
        events = list(stream_events or [])
        if not records and not events:
            msg = "append requires at least one record or stream event"
            raise ValueError(msg)
        with self._lock:
            session = self._require(session_id)
            self._check_lease(session, lease_token)
            payload = canonical_json(
                {
                    "records": [record.model_dump(mode="json") for record in records],
                    "stream_events": [event.model_dump(mode="json") for event in events],
                }
            )
            stored = session.idempotency.get(idempotency_key)
            if stored is not None:
                stored_payload, stored_result = stored
                if stored_payload != payload:
                    raise IdempotentReplayError(session_id, idempotency_key)
                return stored_result.model_copy(update={"replayed": True})
            if session.tail != expected_offset:
                raise ConflictError(session_id, expected_offset, session.tail)
            base = session.tail
            stamped = [
                record.model_copy(update={"offset": base + index})
                for index, record in enumerate(records)
            ]
            stream_base = session.stream_tail
            stream_stamped = [
                event.model_copy(update={"offset": stream_base + index})
                for index, event in enumerate(events)
            ]
            session.records.extend(stamped)
            session.stream.extend(stream_stamped)
            session.stream_tail += len(stream_stamped)
            session.tail = base + len(stamped)
            result = AppendResult(
                next_offset=session.tail,
                offsets=[base + index for index in range(len(stamped))],
            )
            session.idempotency[idempotency_key] = (payload, result)
            return result

    @override
    def acquire_lease(self, session_id: str, ttl_s: float, now: datetime) -> LeaseToken:
        """Acquire the session's single-writer lease, creating the session if absent."""
        if ttl_s < 0:
            msg = "lease ttl must be non-negative"
            raise ValueError(msg)
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                session = _Session()
                self._sessions[session_id] = session
            if (
                session.lease_token is not None
                and session.lease_expires is not None
                and session.lease_expires > now
            ):
                msg = f"session {session_id} is leased"
                raise LeaseError(msg)
            session.lease_seq += 1
            token = LeaseToken(f"{session_id}:lease:{session.lease_seq}")
            session.lease_token = token
            session.lease_expires = now + timedelta(seconds=ttl_s)
            return token

    @override
    def release_lease(self, session_id: str, lease_token: LeaseToken) -> None:
        """Release the lease only when `lease_token` is still current and unexpired."""
        with self._lock:
            session = self._require(session_id)
            self._check_lease(session, lease_token)
            session.lease_token = None
            session.lease_expires = None

    @override
    def request_cancel(self, session_id: str, run_id: str) -> None:
        """Set a run's cancel flag, without a lease; an unknown session is left alone."""
        with self._lock:
            session = self._sessions.get(session_id)
            if session is not None:
                session.cancels.add(run_id)

    @override
    def cancel_requested(self, session_id: str, run_id: str) -> bool:
        """True when the run's cancel flag is set."""
        with self._lock:
            session = self._sessions.get(session_id)
            return session is not None and run_id in session.cancels

    @override
    def fork(self, source_session_id: str, at_offset: int, new_session_id: str) -> None:
        """Create a session inheriting records with offset < at_offset by pointer."""
        with self._lock:
            source = self._sessions.get(source_session_id)
            if source is None:
                raise ConflictError(source_session_id, at_offset, 0)
            if new_session_id in self._sessions:
                raise ConflictError(new_session_id, at_offset, 0)
            if at_offset < 0 or at_offset > source.tail:
                raise ConflictError(new_session_id, at_offset, source.tail)
            self._sessions[new_session_id] = _Session(source=source, base_offset=at_offset)

    @override
    def read_from_latest_compaction(self, session_id: str) -> Rehydration:
        """Return the latest compaction anchor and the records after it."""
        with self._lock:
            session = self._session(session_id)
            if session is None:
                return Rehydration()
            records = self._prefix(session)
            anchor: CompactionRecord | None = None
            for record in records:
                if isinstance(record, CompactionRecord) and (record.offset or 0) < session.tail:
                    anchor = record
            if anchor is None:
                return Rehydration(records=records, tail_offset=session.tail)
            anchor_offset = anchor.offset or 0
            return Rehydration(
                compaction=anchor,
                records=[r for r in records if (r.offset or 0) > anchor_offset],
                tail_offset=session.tail,
            )

    @override
    def read_stream(self, session_id: str, offset: int, limit: int = 100) -> StreamPage:
        """Read one page of the client-safe outbox stream."""
        if offset < 0:
            msg = "stream offset must be non-negative"
            raise ValueError(msg)
        with self._lock:
            session = self._session(session_id)
            events: list[ClientStreamEvent] = [] if session is None else session.stream
            tail = 0 if session is None else session.stream_tail
            earliest = tail - len(events)
            if offset < earliest:
                raise StreamPositionGoneError(session_id, offset, earliest)
            page = events[offset - earliest : offset - earliest + limit]
            next_offset = offset + len(page)
            return StreamPage(
                events=page,
                next_offset=next_offset,
                up_to_date=next_offset >= tail,
                closed=False,
            )

    # ------------------------------------------------------------------ retention

    def delete_stream_events(self, session_id: str, before_offset: int) -> None:
        """Delete the session's stream events with offset < before_offset (retention)."""
        with self._lock:
            session = self._sessions.get(session_id)
            if session is not None:
                session.stream = [e for e in session.stream if (e.offset or 0) >= before_offset]

    # ------------------------------------------------------------------ test helpers

    def tail_offset(self, session_id: str) -> int:
        """Current tail offset (test/inspection helper)."""
        with self._lock:
            session = self._require(session_id)
            return session.tail

    def stream_length(self, session_id: str) -> int:
        """Number of committed stream events (test/inspection helper)."""
        with self._lock:
            session = self._require(session_id)
            return session.stream_tail

    def raw_records(self, session_id: str) -> list[JournalRecord]:
        """Full visible record list (test/inspection helper)."""
        with self._lock:
            return self._prefix(self._require(session_id))
