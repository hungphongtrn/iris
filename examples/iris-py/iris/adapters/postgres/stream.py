"""Outbox-backed client stream reader for Postgres.

Stream events are never published directly: the core writes them through
Journal.append(stream_events=...) in the same transaction as journal records
(transactional outbox). This module only reads that outbox by offset.
"""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any

from psycopg import Connection

from iris.adapters.postgres.pool import ConnectionPool, shared_pool
from iris.core.types import STREAM_EVENT_ADAPTER, StreamPage

type PgConnection = Connection[tuple[Any, ...]]
"""Postgres connection over rows of positional values."""

DEFAULT_STREAM_PAGE_LIMIT = 100
"""Default outbox page size for StreamSink.read()."""

_READ_SQL = """
    SELECT "offset", payload
    FROM stream_events
    WHERE stream_id = %s AND "offset" >= %s
    ORDER BY "offset"
    LIMIT %s
"""


@contextmanager
def open_connection(
    connect: Callable[[], PgConnection],
    *,
    close_connections: bool = True,
) -> Generator[PgConnection]:
    """Open (or borrow) one connection and optionally close it afterwards.

    Kept for callers that want a one-shot connection directly. PgJournal and
    PgStreamSink reuse connections through ConnectionPool instead.

    Args:
        connect: Factory returning a usable connection.
        close_connections: Close the connection on exit.

    Yields:
        The connection.
    """
    conn = connect()
    try:
        yield conn
    finally:
        if close_connections:
            conn.close()


def read_outbox_page(
    conn: PgConnection,
    stream_id: str,
    offset: int,
    limit: int = DEFAULT_STREAM_PAGE_LIMIT,
) -> StreamPage:
    """Read one page of client-safe events from the outbox.

    Args:
        conn: Connection with the schema on its search_path.
        stream_id: Stream identifier (session id in this version).
        offset: First stream offset to return.
        limit: Maximum number of events in the page (must be positive).

    Returns:
        StreamPage with offset-stamped events and the resume cursor. up_to_date
        is True when the outbox has no more events past this page; closed is
        always False in this version (the reference adapters never finalize a stream).

    Raises:
        ValueError: If offset or limit is negative.
    """
    if offset < 0:
        msg = "stream offset must be non-negative"
        raise ValueError(msg)
    if limit <= 0:
        msg = "stream page limit must be positive"
        raise ValueError(msg)
    rows = conn.execute(_READ_SQL, (stream_id, offset, limit + 1)).fetchall()
    has_more = len(rows) > limit
    events = []
    next_offset = offset
    for row_offset, payload in rows[:limit]:
        event = STREAM_EVENT_ADAPTER.validate_python(payload)
        events.append(event.model_copy(update={"offset": row_offset}))
        next_offset = row_offset + 1
    return StreamPage(
        events=events,
        next_offset=next_offset,
        up_to_date=not has_more,
        closed=False,
    )


class PgStreamSink:
    """Read-only StreamSink over the Postgres outbox table.

    Writes go through PgJournal.append(stream_events=...); this class only reads.
    Read operations reuse a per-thread pooled connection (shared with PgJournal
    when both are built with the same connect factory); each read runs in its
    own short transaction.
    """

    def __init__(
        self,
        connect: Callable[[], PgConnection],
        *,
        limit: int = DEFAULT_STREAM_PAGE_LIMIT,
        close_connections: bool = True,
    ) -> None:
        """Store the connection factory, pipeline limit and pooling options.

        Args:
            connect: Factory returning a connection (search_path already set);
                reused per thread through the process-local pool shared with
                PgJournal when the same factory object is used.
            limit: Maximum events per read() page.
            close_connections: Close pooled connections when the pool is released;
                False when the host owns the connection lifetime.
        """
        self._connect = connect
        self._limit = limit
        self._close_connections = close_connections
        self._pool: ConnectionPool = shared_pool(connect, close_connections=close_connections)

    def read(self, stream_id: str, offset: int) -> StreamPage:
        """Read client-safe events from offset (see StreamSink protocol).

        Args:
            stream_id: Stream identifier (session id in this version).
            offset: First stream offset to return.

        Returns:
            One StreamPage; next_offset is the resume cursor.
        """
        with self._pool.connection() as conn, conn.transaction():
            return read_outbox_page(conn, stream_id, offset, self._limit)
