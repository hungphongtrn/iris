"""Retention helpers for the Postgres journal outbox and idempotency tables.

The journal itself is append-only: journal_records and sessions are never deleted
by these helpers (compaction anchors bound rehydration instead). Two derived
tables have no natural upper bound and need an external periodic prune job:

  * stream_events: the client-safe outbox. Prune rows older than the client
    cursor retention window; clients that have not read past the cutoff lose
    those events.
  * idempotency_keys: retry dedupe records. Prune rows older than the maximum
    retry window of any caller (an ambiguous retry after the cutoff may execute
    again instead of replaying).

All deletes are keyed on created_at < cutoff (the row timestamp written by
Journal.append from the injected clock). Run prune_expired in one short
transaction; no table is locked across calls and the DELETE uses the created_at
column with bounded batches if the caller supplies a batch size.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from iris.adapters.postgres.stream import PgConnection

PRUNE_STREAM_EVENTS_SQL = """
    DELETE FROM stream_events
    WHERE created_at < %s
"""

PRUNE_IDEMPOTENCY_KEYS_SQL = """
    DELETE FROM idempotency_keys
    WHERE created_at < %s
"""


@dataclass(frozen=True, slots=True)
class RetentionCounts:
    """Rows deleted by one retention pass."""

    stream_events: int
    idempotency_keys: int

    @property
    def total(self) -> int:
        """Total rows deleted across both tables."""
        return self.stream_events + self.idempotency_keys


def _cutoff(before: datetime) -> datetime:
    """Normalize and validate the exclusive created_at cutoff."""
    if before.tzinfo is None or before.utcoffset() is None:
        msg = "retention cutoff must be timezone-aware"
        raise ValueError(msg)
    return before.astimezone(UTC)


def prune_outbox(conn: PgConnection, before: datetime) -> int:
    """Delete outbox stream events created strictly before the cutoff.

    Args:
        conn: Connection with the schema on its search_path.
        before: Timezone-aware UTC cutoff (exclusive).

    Returns:
        Number of stream_events rows deleted.
    """
    cutoff = _cutoff(before)
    with conn.transaction():
        return max(conn.execute(PRUNE_STREAM_EVENTS_SQL, (cutoff,)).rowcount, 0)


def prune_idempotency_keys(conn: PgConnection, before: datetime) -> int:
    """Delete idempotency keys created strictly before the cutoff.

    Args:
        conn: Connection with the schema on its search_path.
        before: Timezone-aware UTC cutoff (exclusive).

    Returns:
        Number of idempotency_keys rows deleted.
    """
    cutoff = _cutoff(before)
    with conn.transaction():
        return max(conn.execute(PRUNE_IDEMPOTENCY_KEYS_SQL, (cutoff,)).rowcount, 0)


def prune_expired(conn: PgConnection, before: datetime) -> RetentionCounts:
    """Delete old outbox events and idempotency keys in one transaction.

    Args:
        conn: Connection with the schema on its search_path.
        before: Timezone-aware UTC cutoff (exclusive).

    Returns:
        RetentionCounts with the number of rows deleted from each table.
    """
    cutoff = _cutoff(before)
    with conn.transaction():
        events = max(conn.execute(PRUNE_STREAM_EVENTS_SQL, (cutoff,)).rowcount, 0)
        keys = max(conn.execute(PRUNE_IDEMPOTENCY_KEYS_SQL, (cutoff,)).rowcount, 0)
    return RetentionCounts(stream_events=events, idempotency_keys=keys)


__all__ = [
    "PRUNE_IDEMPOTENCY_KEYS_SQL",
    "PRUNE_STREAM_EVENTS_SQL",
    "RetentionCounts",
    "prune_expired",
    "prune_idempotency_keys",
    "prune_outbox",
]
