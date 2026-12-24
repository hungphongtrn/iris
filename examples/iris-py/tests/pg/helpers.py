"""Shared helpers for the Postgres adapter tests."""

from contextlib import AbstractContextManager
from datetime import UTC, datetime, timedelta
from typing import Any, cast

from psycopg import Connection, Cursor, Transaction
from psycopg.abc import Params, Query, QueryNoTemplate

from iris.core.types import (
    CompactionRecord,
    JournalRecord,
    Manifest,
    Principal,
    TextDelta,
    UserMessageRecord,
)

type PgConnection = Connection[tuple[Any, ...]]
"""Connection over positional rows, matching the adapter's type alias."""

DEFAULT_TEST_NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
"""Deterministic start time for lease tests."""


class FakeClock:
    """Controllable UTC clock used to move lease expiry deterministically."""

    def __init__(self, moment: datetime = DEFAULT_TEST_NOW) -> None:
        """Start the clock at `moment` (defaults to a fixed test instant)."""
        self._moment = moment

    def now(self) -> datetime:
        """Return the current fake time."""
        return self._moment

    def advance(self, seconds: float) -> None:
        """Move the clock forward by `seconds`."""
        self._moment += timedelta(seconds=seconds)


PRINCIPAL = Principal(tenant_id="tenant-1", actor_id="actor-1")
"""Principal used for journaled user messages."""


def user_message(text: str) -> JournalRecord:
    """Build one journaled user message record."""
    return UserMessageRecord(principal=PRINCIPAL, text=text)


def user_messages(count: int, prefix: str = "m") -> list[JournalRecord]:
    """Build `count` distinct user message records."""
    return [user_message(f"{prefix}{index}") for index in range(count)]


def compaction(up_to: int) -> CompactionRecord:
    """Build a compaction anchor that summarizes offsets up to `up_to`."""
    return CompactionRecord(
        compacted_up_to_offset=up_to,
        summary_messages=[],
        manifest_snapshot=Manifest(),
    )


def text_delta(text: str) -> TextDelta:
    """Build one client-safe text delta stream event."""
    return TextDelta(generation_id="gen-1", delta=text)


class RecordingConnection:
    """Connection proxy that records every execute() for read-path assertions.

    Only the statements the read path uses are delegated explicitly; it is cast to
    PgConnection where the adapter expects one.
    """

    def __init__(self, conn: PgConnection) -> None:
        """Wrap a real connection."""
        self._conn = conn
        self.statements: list[tuple[Query, Params | None]] = []

    def execute(self, query: Query, params: Params | None = None) -> Cursor[tuple[Any, ...]]:
        """Record the statement and forward it."""
        self.statements.append((query, params))
        return self._conn.execute(cast("QueryNoTemplate", query), params)

    def transaction(
        self,
        savepoint_name: str | None = None,
        *,
        force_rollback: bool = False,
    ) -> AbstractContextManager[Transaction]:
        """Forward the transaction context manager."""
        return self._conn.transaction(savepoint_name, force_rollback)

    def close(self) -> None:
        """Close the wrapped connection."""
        self._conn.close()
