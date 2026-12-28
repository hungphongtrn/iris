"""Postgres-backed Journal: fenced lease, CAS append, idempotency, outbox and forks.

Concurrency model (serverless-safe, no advisory locks, no lock held across calls):
  * The single-writer lease is a row update on `sessions` with an expiry; a stale
    worker cannot append because its lease token no longer matches.
  * Appends are a conditional UPDATE of `sessions.tail_offset` (CAS) plus inserts,
    all in one transaction. The row lock lives only for that transaction.
  * Forks store a pointer (parent id + fork offset); reads walk the parent chain so
    no rows are ever copied.
"""

import json
import re
import uuid
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Never, cast

from psycopg.types.json import Jsonb

from iris.adapters.postgres import retention
from iris.adapters.postgres.pool import ConnectionPool, shared_pool
from iris.adapters.postgres.stream import (
    DEFAULT_STREAM_PAGE_LIMIT,
    PgConnection,
    read_outbox_page,
)
from iris.core.canonical import sha256_hex
from iris.core.errors import (
    ConflictError,
    IdempotentReplayError,
    IrisError,
    LeaseError,
)
from iris.core.types import (
    AppendResult,
    ClientStreamEvent,
    CompactionRecord,
    JournalRead,
    JournalRecord,
    LeaseToken,
    Rehydration,
    StreamPage,
    format_timestamp,
    parse_record,
)

_MAX_FORK_DEPTH = 1024
"""Guard against a corrupted (cyclic) fork chain."""

_STRING_OR_EXPONENT = re.compile(r'("[^"\\]*(?:\\.[^"\\]*)*")|-?\d+(?:\.\d+)?e\+\d+')
"""A JSON string (kept as it is) or a number written with a positive exponent."""


def _jsonb_text(value: object) -> str:
    """JSON text for a jsonb write that reads back with every double still a double.

    jsonb keeps `1e+21` as an integer numeral, which is read as an int. It keeps the
    fraction of `1000000000000000000000.0`.
    """
    text = json.dumps(value, separators=(",", ":"))
    return _STRING_OR_EXPONENT.sub(lambda m: m[1] or format(float(m[0]), ".1f"), text)


_ACQUIRE_SQL = """
    INSERT INTO sessions
        (session_id, lease_token, lease_expires_at, lease_epoch, created_at)
    VALUES (%s, %s, %s, 1, %s)
    ON CONFLICT (session_id) DO UPDATE
    SET lease_token = EXCLUDED.lease_token,
        lease_expires_at = EXCLUDED.lease_expires_at,
        lease_epoch = sessions.lease_epoch + 1
    WHERE sessions.lease_token IS NULL
       OR sessions.lease_expires_at IS NULL
       OR sessions.lease_expires_at <= %s
    RETURNING lease_epoch
"""

# Claim is gated by the lease predicate so a stale worker never reaches the
# idempotency replay path: if the lease is invalid the INSERT selects zero rows.
_CLAIM_IDEMPOTENT_SQL = """
    INSERT INTO idempotency_keys
        (session_id, idempotency_key, payload_hash, result, created_at)
    SELECT s.session_id, %s, %s, 'null'::jsonb, %s
    FROM sessions s
    WHERE s.session_id = %s
      AND s.lease_token = %s
      AND s.lease_expires_at IS NOT NULL
      AND s.lease_expires_at > %s
    ON CONFLICT (session_id, idempotency_key) DO NOTHING
"""

_REPLAY_OR_LEASE_SQL = """
    SELECT s.lease_token, s.lease_expires_at, k.payload_hash, k.result
    FROM sessions s
    LEFT JOIN idempotency_keys k
      ON k.session_id = s.session_id AND k.idempotency_key = %s
    WHERE s.session_id = %s
"""

# One statement performs CAS, record insert, outbox insert, compaction anchor
# update and idempotency finalize (all data-modifying CTEs are gated by cas).
_APPEND_CAS_INSERT_SQL = """
    WITH cas AS (
        UPDATE sessions
        SET tail_offset = tail_offset + %s,
            stream_offset = stream_offset + %s,
            latest_compaction_offset = CASE
                WHEN %s::bigint IS NULL THEN latest_compaction_offset
                ELSE GREATEST(COALESCE(latest_compaction_offset, -1), %s::bigint)
            END
        WHERE session_id = %s
          AND tail_offset = %s
          AND lease_token = %s
          AND lease_expires_at IS NOT NULL
          AND lease_expires_at > %s
        RETURNING tail_offset, stream_offset
    ),
    inserted_records AS (
        INSERT INTO journal_records (session_id, "offset", type, v, payload, created_at)
        SELECT %s,
               %s + (ordinality - 1),
               r->>'type',
               (r->>'v')::int,
               r,
               %s
        FROM jsonb_array_elements(%s::jsonb) WITH ORDINALITY AS t(r, ordinality)
        WHERE EXISTS (SELECT 1 FROM cas)
        RETURNING 1
    ),
    inserted_stream AS (
        INSERT INTO stream_events (stream_id, "offset", payload, created_at)
        SELECT %s,
               (SELECT stream_offset FROM cas) - %s + (ordinality - 1),
               e,
               %s
        FROM jsonb_array_elements(%s::jsonb) WITH ORDINALITY AS t(e, ordinality)
        WHERE EXISTS (SELECT 1 FROM cas)
        RETURNING 1
    ),
    finalized AS (
        UPDATE idempotency_keys
        SET result = %s
        WHERE session_id = %s
          AND idempotency_key = %s
          AND EXISTS (SELECT 1 FROM cas)
        RETURNING 1
    )
    SELECT (SELECT tail_offset FROM cas), (SELECT stream_offset FROM cas)
"""

# Single-statement visible-range read across the fork chain. When
# use_anchor is true the read starts at the session's latest compaction anchor
# (or 0); otherwise at start_offset. Returns one row per record, or one row
# with NULL offset for an existing session with no matching records.
_VISIBLE_RANGE_SQL = """
    WITH RECURSIVE walk AS (
        SELECT s.session_id AS cur,
               s.parent_session_id,
               s.fork_offset,
               CASE WHEN %s::boolean
                    THEN COALESCE(s.latest_compaction_offset, 0)::bigint
                    ELSE %s::bigint END AS start_off,
               s.tail_offset::bigint AS end_off,
               s.tail_offset::bigint AS tail,
               s.latest_compaction_offset AS anchor,
               0 AS depth
        FROM sessions s
        WHERE s.session_id = %s
        UNION ALL
        SELECT p.session_id,
               p.parent_session_id,
               p.fork_offset,
               w.start_off,
               LEAST(w.end_off, w.fork_offset)::bigint,
               w.tail,
               w.anchor,
               w.depth + 1
        FROM walk w
        JOIN sessions p ON p.session_id = w.parent_session_id
        WHERE w.parent_session_id IS NOT NULL
          AND w.fork_offset IS NOT NULL
          AND w.start_off < w.fork_offset
          AND w.start_off < w.end_off
          AND w.depth < 1024
    ),
    segments AS (
        SELECT w.cur,
               w.depth,
               w.tail,
               w.anchor,
               w.end_off AS high,
               CASE WHEN w.parent_session_id IS NOT NULL
                          AND w.fork_offset IS NOT NULL
                          AND w.start_off < w.fork_offset
                    THEN GREATEST(w.start_off, w.fork_offset)
                    ELSE w.start_off END AS low
        FROM walk w
    )
    SELECT seg.tail, seg.anchor, seg.depth, j."offset", j.payload
    FROM segments seg
    -- LATERAL with its own ORDER BY keeps each segment an index range scan; as a
    -- plain join the planner can scan the whole table for a few tail rows.
    LEFT JOIN LATERAL (
        SELECT r."offset", r.payload
        FROM journal_records r
        WHERE r.session_id = seg.cur
          AND r."offset" >= seg.low
          AND r."offset" < seg.high
        ORDER BY r."offset"
    ) j ON true
    ORDER BY seg.depth DESC, j."offset" ASC
"""


def _as_utc(moment: datetime) -> datetime:
    """Return `moment` as UTC, rejecting naive datetimes.

    Args:
        moment: Timestamp to normalize.

    Returns:
        The same instant in UTC.

    Raises:
        ValueError: If the datetime has no timezone.
    """
    if moment.tzinfo is None or moment.utcoffset() is None:
        msg = "timestamps must be timezone-aware"
        raise ValueError(msg)
    return moment.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class _AppendBatch:
    """Everything one logical append carries, bundled to keep helpers small."""

    session_id: str
    expected_offset: int
    lease_token: LeaseToken
    idempotency_key: str
    payload_hash: str
    records: list[JournalRecord]
    events: list[ClientStreamEvent]
    now: datetime
    stamp: str


class PgJournal:
    """Journal protocol implementation on Postgres 16 (psycopg v3, sync API)."""

    def __init__(
        self,
        connect: Callable[[], PgConnection],
        *,
        clock: Callable[[], datetime] | None = None,
        close_connections: bool = True,
    ) -> None:
        """Store the connection factory and clock.

        Args:
            connect: Factory returning a connection whose search_path points at the
                schema migrated with `migrate()`. Reused per thread through a
                process-local pool shared with PgStreamSink when the same factory
                object is used (see iris.adapters.postgres.pool).
            clock: Injectable UTC clock used for lease expiry checks and record
                timestamps. Defaults to the system clock.
            close_connections: Close pooled connections when the last adapter using
                this factory is released. Set False when `connect` returns a
                long-lived connection owned by the host (one per Lambda container);
                pooled connections then stay open and are left idle between calls.
        """
        self._connect = connect
        self._clock: Callable[[], datetime] = clock or (lambda: datetime.now(UTC))
        self._close_connections = close_connections
        self._pool: ConnectionPool = shared_pool(connect, close_connections=close_connections)

    # ------------------------------------------------------------------ helpers

    def _now(self) -> datetime:
        """Return the current UTC time from the injected clock."""
        return _as_utc(self._clock())

    def _connection(self) -> AbstractContextManager[PgConnection]:
        """Return the pooled per-thread connection context manager."""
        return self._pool.connection()

    def _claim_idempotent(self, conn: PgConnection, batch: _AppendBatch) -> AppendResult | None:
        """Claim the idempotency key when the lease is valid, or replay/raise.

        The claim INSERT is gated by the lease token and expiry in its SELECT, so a
        stale or expired worker never claims a key and never falls into the replay
        path. If the key already exists (conflict), the fallback lookup validates the
        lease again before answering the replay, and raises LeaseError for a stale
        worker instead of returning a replayed success.

        Args:
            conn: Connection in the append transaction.
            batch: The logical append being attempted.

        Returns:
            A stored AppendResult with replayed=True when the key was already used,
            or None when this transaction now owns the key.

        Raises:
            LeaseError: The session is unknown or the lease is stale/expired.
            IdempotentReplayError: The key exists but the payload differs.
            IrisError: The key vanished between the claim and the lookup.
        """
        cursor = conn.execute(
            _CLAIM_IDEMPOTENT_SQL,
            (
                batch.idempotency_key,
                batch.payload_hash,
                batch.now,
                batch.session_id,
                batch.lease_token,
                batch.now,
            ),
        )
        if cursor.rowcount == 1:
            return None
        row = conn.execute(
            _REPLAY_OR_LEASE_SQL,
            (batch.idempotency_key, batch.session_id),
        ).fetchone()
        if row is None:
            msg = f"session {batch.session_id}: lease is missing for append"
            raise LeaseError(msg)
        token, expires_at, stored_hash, stored_result = row
        if token != batch.lease_token or expires_at is None or expires_at <= batch.now:
            msg = f"session {batch.session_id}: lease is stale or expired"
            raise LeaseError(msg)
        if stored_hash is None:
            msg = f"session {batch.session_id}: idempotency key disappeared"
            raise IrisError(msg)
        if stored_hash != batch.payload_hash:
            raise IdempotentReplayError(batch.session_id, batch.idempotency_key)
        result = AppendResult.model_validate(stored_result)
        return result.model_copy(update={"replayed": True})

    def _read_visible(
        self,
        conn: PgConnection,
        session_id: str,
        *,
        use_anchor: bool,
        start_offset: int,
    ) -> tuple[int | None, int | None, list[JournalRecord]]:
        """Read a visible offset range across the fork chain in one SQL statement.

        Args:
            conn: Connection in the current transaction.
            session_id: Session whose visible history to read.
            use_anchor: Start at the session's latest compaction anchor (or 0) when
                true, otherwise at start_offset.
            start_offset: Explicit starting offset when use_anchor is false.

        Returns:
            (tail_offset, anchor, records). tail_offset/anchor are None when the
            session does not exist; otherwise records are ordered outer-prefix
            first and carry storage offsets.
        """
        rows = conn.execute(
            _VISIBLE_RANGE_SQL,
            (use_anchor, start_offset, session_id),
        ).fetchall()
        if not rows:
            return None, None, []
        tail, anchor = rows[0][0], rows[0][1]
        records: list[JournalRecord] = []
        for row in rows:
            row_offset = cast("int | None", row[3])
            payload = row[4]
            if row_offset is None or payload is None:
                continue
            record = parse_record(payload)
            records.append(record.model_copy(update={"offset": row_offset}))
        return int(tail), cast("int | None", anchor), records

    @staticmethod
    def _latest_compaction_before(
        conn: PgConnection,
        session_id: str,
        limit: int,
    ) -> int | None:
        """Return the highest inherited compaction offset strictly below `limit`."""
        current = session_id
        for _ in range(_MAX_FORK_DEPTH):
            if limit <= 0:
                return None
            row = conn.execute(
                "SELECT parent_session_id, fork_offset, latest_compaction_offset"
                " FROM sessions WHERE session_id = %s",
                (current,),
            ).fetchone()
            if row is None:
                return None
            parent = cast("str | None", row[0])
            fork_offset = cast("int | None", row[1])
            latest = cast("int | None", row[2])
            if latest is not None and latest < limit:
                return int(latest)
            found = conn.execute(
                'SELECT max("offset") FROM journal_records'
                " WHERE session_id = %s AND \"offset\" < %s AND type = 'compaction'",
                (current, limit),
            ).fetchone()
            if found is not None and found[0] is not None:
                return int(found[0])
            if parent is None or fork_offset is None:
                return None
            limit = min(limit, fork_offset)
            current = parent
        msg = "fork chain is too deep (cycle?)"
        raise IrisError(msg)

    @staticmethod
    def _append_writer(
        conn: PgConnection,
        batch: _AppendBatch,
        result: AppendResult,
    ) -> bool:
        """Run the merged CAS + inserts + finalize statement for this append.

        Args:
            conn: Connection in the append transaction.
            batch: The logical append being attempted.
            result: The AppendResult to persist on the idempotency key.

        Returns:
            True when the CAS updated the session and all rows were inserted;
            False when the CAS predicate matched no row (caller classifies why).
        """
        offsets = list(range(batch.expected_offset, batch.expected_offset + len(batch.records)))
        stamped_records = [
            record.model_copy(
                update={"offset": offset, "ts": record.ts or batch.stamp},
            ).model_dump(mode="json")
            for offset, record in zip(offsets, batch.records, strict=True)
        ]
        stamped_events = [
            event.model_copy(update={"offset": 0}).model_dump(mode="json") for event in batch.events
        ]
        compactions = [
            offset
            for offset, record in zip(offsets, batch.records, strict=True)
            if isinstance(record, CompactionRecord)
        ]
        compaction_offset = max(compactions) if compactions else None
        row = conn.execute(
            _APPEND_CAS_INSERT_SQL,
            (
                len(batch.records),
                len(batch.events),
                compaction_offset,
                compaction_offset,
                batch.session_id,
                batch.expected_offset,
                batch.lease_token,
                batch.now,
                batch.session_id,
                batch.expected_offset,
                batch.now,
                _jsonb_text(stamped_records),
                batch.session_id,
                len(batch.events),
                batch.now,
                _jsonb_text(stamped_events),
                Jsonb(result.model_dump(mode="json")),
                batch.session_id,
                batch.idempotency_key,
            ),
        ).fetchone()
        return row is not None and row[0] is not None

    def _raise_cas_failure(self, conn: PgConnection, batch: _AppendBatch) -> Never:
        """Classify a failed CAS as a lease error or an offset conflict.

        Args:
            conn: Connection in the append transaction.
            batch: The logical append that lost the CAS.

        Raises:
            LeaseError: The lease is missing, stale or expired.
            ConflictError: The tail moved past expected_offset.
        """
        state = conn.execute(
            "SELECT tail_offset, lease_token, lease_expires_at FROM sessions WHERE session_id = %s",
            (batch.session_id,),
        ).fetchone()
        if state is None:
            msg = f"session {batch.session_id}: unknown session"
            raise LeaseError(msg)
        tail, token, expires_at = state
        if token != batch.lease_token or expires_at is None or expires_at <= batch.now:
            msg = f"session {batch.session_id}: lease is stale or expired"
            raise LeaseError(msg)
        raise ConflictError(batch.session_id, batch.expected_offset, tail)

    # ------------------------------------------------------------ Journal API

    def acquire_lease(self, session_id: str, ttl_s: float, now: datetime) -> LeaseToken:
        """Acquire the single-writer lease, creating the session row if absent.

        Args:
            session_id: Session to lock.
            ttl_s: Lease lifetime in seconds (non-negative; 0 yields an
                already-expired lease, matching the in-memory adapter).
            now: Caller-supplied UTC time used for expiry arithmetic.

        Returns:
            A fresh opaque lease token.

        Raises:
            LeaseError: Another unexpired lease is held for the session.
            ValueError: ttl_s is negative or now is naive.
        """
        if ttl_s < 0:
            msg = "lease ttl must be non-negative"
            raise ValueError(msg)
        current = _as_utc(now)
        expires_at = current + timedelta(seconds=ttl_s)
        token = uuid.uuid4().hex
        with self._connection() as conn, conn.transaction():
            row = conn.execute(
                _ACQUIRE_SQL,
                (session_id, token, expires_at, current, current),
            ).fetchone()
        if row is None:
            msg = f"session {session_id}: lease already held"
            raise LeaseError(msg)
        return LeaseToken(token)

    def release_lease(self, session_id: str, lease_token: LeaseToken) -> None:
        """Release the lease when the token is still current and unexpired.

        Args:
            session_id: Session whose lease to release.
            lease_token: Token returned by acquire_lease().

        Raises:
            LeaseError: The token is stale, fenced, or the lease already expired.
        """
        now = self._now()
        with self._connection() as conn, conn.transaction():
            cursor = conn.execute(
                "UPDATE sessions SET lease_token = NULL, lease_expires_at = NULL"
                " WHERE session_id = %s AND lease_token = %s AND lease_expires_at > %s",
                (session_id, lease_token, now),
            )
            released = cursor.rowcount
        if released == 0:
            msg = f"session {session_id}: lease is not held by this token"
            raise LeaseError(msg)

    def request_cancel(self, session_id: str, run_id: str) -> None:
        """Set a run's cancel flag (see Journal.request_cancel).

        The flag has its own table with no foreign key, so this never waits on the
        session row the lease holder locks.
        """
        with self._connection() as conn, conn.transaction():
            conn.execute(
                "INSERT INTO cancel_requests (session_id, run_id)"
                " SELECT session_id, %s FROM sessions WHERE session_id = %s"
                " ON CONFLICT DO NOTHING",
                (run_id, session_id),
            )

    def cancel_requested(self, session_id: str, run_id: str) -> bool:
        """Read a run's cancel flag (see Journal.cancel_requested)."""
        with self._connection() as conn, conn.transaction():
            row = conn.execute(
                "SELECT 1 FROM cancel_requests WHERE session_id = %s AND run_id = %s",
                (session_id, run_id),
            ).fetchone()
        return row is not None

    def append(  # noqa: PLR0913, PLR0917  # signature fixed by the Journal protocol
        self,
        session_id: str,
        expected_offset: int,
        lease_token: LeaseToken,
        idempotency_key: str,
        records: list[JournalRecord],
        stream_events: list[ClientStreamEvent] | None = None,
    ) -> AppendResult:
        """Atomically append journal records and outbox events (CAS + lease + dedupe).

        Args:
            session_id: Session being appended to.
            expected_offset: Tail offset observed by the caller (CAS guard).
            lease_token: Token from acquire_lease(); fences stale workers.
            idempotency_key: Unique key for this logical append.
            records: Journal records to append (offsets are assigned here).
            stream_events: Client-safe events committed in the same transaction.

        Returns:
            AppendResult with the new tail, assigned record offsets and replayed flag.

        Raises:
            ConflictError: expected_offset does not match the current tail.
            LeaseError: The lease token is missing, stale or expired.
            IdempotentReplayError: The key was reused with a different payload.
            ValueError: No records and no stream events were given.
        """
        events = list(stream_events or [])
        if not records and not events:
            msg = "append requires at least one record or stream event"
            raise ValueError(msg)
        if not idempotency_key:
            msg = "idempotency_key must be non-empty"
            raise ValueError(msg)
        now = self._now()
        batch = _AppendBatch(
            session_id=session_id,
            expected_offset=expected_offset,
            lease_token=lease_token,
            idempotency_key=idempotency_key,
            payload_hash=sha256_hex(
                {
                    "records": [record.model_dump(mode="json") for record in records],
                    "stream_events": [event.model_dump(mode="json") for event in events],
                }
            ),
            records=records,
            events=events,
            now=now,
            stamp=format_timestamp(now),
        )
        with self._connection() as conn, conn.transaction():
            replay = self._claim_idempotent(conn, batch)
            if replay is not None:
                return replay
            offsets = list(range(expected_offset, expected_offset + len(records)))
            result = AppendResult(
                next_offset=expected_offset + len(records),
                offsets=offsets,
                replayed=False,
            )
            if not self._append_writer(conn, batch, result):
                self._raise_cas_failure(conn, batch)
            return result

    def read(self, session_id: str, from_offset: int = 0) -> JournalRead:
        """Read records with offset >= from_offset plus the session tail.

        Args:
            session_id: Session to read.
            from_offset: First 0-based offset to include.

        Returns:
            JournalRead; empty with tail 0 for an unknown session.

        Raises:
            ValueError: from_offset is negative.
        """
        if from_offset < 0:
            msg = "from_offset must be non-negative"
            raise ValueError(msg)
        with self._connection() as conn, conn.transaction():
            tail, _anchor, records = self._read_visible(
                conn,
                session_id,
                use_anchor=False,
                start_offset=from_offset,
            )
        if tail is None:
            return JournalRead()
        return JournalRead(records=records, tail_offset=tail)

    def fork(self, source_session_id: str, at_offset: int, new_session_id: str) -> None:
        """Branch a session at `at_offset` without copying records.

        Args:
            source_session_id: Session to branch from.
            at_offset: Exclusive prefix length; the new tail starts here.
            new_session_id: Fresh session id.

        Raises:
            ConflictError: The target exists, the source is unknown, or at_offset
                is out of range.
        """
        now = self._now()
        with self._connection() as conn, conn.transaction():
            row = conn.execute(
                "SELECT tail_offset FROM sessions WHERE session_id = %s",
                (source_session_id,),
            ).fetchone()
            if row is None:
                raise ConflictError(source_session_id, at_offset, 0)
            source_tail = int(row[0])
            if at_offset < 0 or at_offset > source_tail:
                raise ConflictError(source_session_id, at_offset, source_tail)
            inherited = self._latest_compaction_before(conn, source_session_id, at_offset)
            cursor = conn.execute(
                "INSERT INTO sessions"
                " (session_id, parent_session_id, fork_offset, tail_offset,"
                "  stream_offset, latest_compaction_offset, created_at)"
                " VALUES (%s, %s, %s, %s, 0, %s, %s)"
                " ON CONFLICT (session_id) DO NOTHING",
                (new_session_id, source_session_id, at_offset, at_offset, inherited, now),
            )
            if cursor.rowcount == 0:
                existing = conn.execute(
                    "SELECT tail_offset FROM sessions WHERE session_id = %s",
                    (new_session_id,),
                ).fetchone()
                actual = int(existing[0]) if existing is not None else at_offset
                raise ConflictError(new_session_id, at_offset, actual)

    def read_from_latest_compaction(self, session_id: str) -> Rehydration:
        """Return the latest compaction anchor and only the records after it.

        Args:
            session_id: Session to rehydrate.

        Returns:
            Rehydration(compaction, records, tail_offset); compaction is None when
            the session has no compaction anchor.
        """
        with self._connection() as conn, conn.transaction():
            tail, anchor, records = self._read_visible(
                conn,
                session_id,
                use_anchor=True,
                start_offset=0,
            )
        if tail is None:
            return Rehydration()
        if anchor is None:
            return Rehydration(records=records, tail_offset=tail)
        anchor_record = records[0] if records else None
        if not isinstance(anchor_record, CompactionRecord):
            msg = f"session {session_id}: compaction anchor {anchor} is not a compaction"
            raise IrisError(msg)
        return Rehydration(
            compaction=anchor_record,
            records=records[1:],
            tail_offset=tail,
        )

    def read_stream(
        self,
        session_id: str,
        offset: int,
        limit: int = DEFAULT_STREAM_PAGE_LIMIT,
    ) -> StreamPage:
        """Read one page of outbox stream events (see Journal.read_stream).

        Args:
            session_id: Stream id (session id in this version).
            offset: First stream offset to return.
            limit: Maximum events in the page.

        Returns:
            StreamPage with offset-stamped events and the resume cursor.

        Raises:
            StreamPositionGoneError: offset is before the earliest event still kept.
        """
        with self._connection() as conn, conn.transaction():
            return read_outbox_page(conn, session_id, offset, limit)

    def prune_outbox(self, before: datetime) -> int:
        """Delete outbox stream events created before the retention cutoff.

        Call this from a periodic host job (the journal itself is append-only and
        never prunes history). See iris.adapters.postgres.retention.

        Args:
            before: Timezone-aware UTC cutoff (exclusive).

        Returns:
            Number of stream_events rows deleted.
        """
        with self._connection() as conn:
            return retention.prune_outbox(conn, before)

    def prune_idempotency_keys(self, before: datetime) -> int:
        """Delete idempotency keys created before the retention cutoff.

        Only prune keys older than the caller's maximum retry window.

        Args:
            before: Timezone-aware UTC cutoff (exclusive).

        Returns:
            Number of idempotency_keys rows deleted.
        """
        with self._connection() as conn:
            return retention.prune_idempotency_keys(conn, before)

    def prune_expired(self, before: datetime) -> retention.RetentionCounts:
        """Delete old outbox events and idempotency keys in one transaction.

        Args:
            before: Timezone-aware UTC cutoff (exclusive).

        Returns:
            RetentionCounts with rows deleted from both derived tables.
        """
        with self._connection() as conn:
            return retention.prune_expired(conn, before)
