"""Measurement proxies for the round-1 scale attacker.

These wrappers sit outside ``iris`` and count SQL statements, connection opens and
record-slice copies so the perf regression tests can assert on deterministic
workloads instead of noisy wall-clock thresholds. No network calls are made.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self, cast, override

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from contextlib import AbstractContextManager
    from types import TracebackType

    from psycopg import Cursor, Transaction
    from psycopg.abc import Params, Query, QueryNoTemplate

    from iris.adapters.postgres.stream import PgConnection


class StatementLog:
    """Ordered list of SQL statements (execute + executemany) sent by one factory."""

    def __init__(self) -> None:
        """Create an empty statement log."""
        self.statements: list[str] = []

    def add(self, query: object) -> None:
        """Record one statement."""
        self.statements.append(str(query))

    def clear(self) -> None:
        """Forget all recorded statements."""
        self.statements.clear()


class CountingCursor:
    """Cursor proxy that records executemany() calls as one wire statement each."""

    def __init__(self, cursor: Cursor[tuple[Any, ...]], log: StatementLog) -> None:
        """Wrap one real psycopg cursor."""
        self._cursor = cursor
        self._log = log

    def __enter__(self) -> Self:
        """Enter the underlying cursor context manager."""
        self._cursor.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool | None:
        """Exit the underlying cursor context manager."""
        return self._cursor.__exit__(exc_type, exc, tb)

    def executemany(self, query: Query, params_seq: Iterable[Params]) -> None:
        """Record and forward one executemany statement."""
        self._log.add(query)
        self._cursor.executemany(query, params_seq)


class CountingConnection:
    """Connection proxy recording every execute() and executemany() round trip."""

    def __init__(self, connection: PgConnection, log: StatementLog) -> None:
        """Wrap one real connection and append statements to `log`."""
        self._connection = connection
        self._log = log

    def execute(
        self, query: QueryNoTemplate, params: Params | None = None
    ) -> Cursor[tuple[Any, ...]]:
        """Record and forward one execute statement."""
        self._log.add(query)
        return self._connection.execute(query, params)

    def cursor(self) -> CountingCursor:
        """Return a cursor proxy for executemany."""
        return CountingCursor(self._connection.cursor(), self._log)

    def transaction(
        self,
        savepoint_name: str | None = None,
        *,
        force_rollback: bool = False,
    ) -> AbstractContextManager[Transaction]:
        """Forward the transaction context manager unchanged."""
        return self._connection.transaction(savepoint_name, force_rollback=force_rollback)

    def close(self) -> None:
        """Forward close()."""
        self._connection.close()


class CountingConnect:
    """Connection factory that counts opens and wraps each connection in a proxy."""

    def __init__(self, connect: Callable[[], PgConnection]) -> None:
        """Wrap a real connection factory."""
        self._connect = connect
        self.log = StatementLog()
        self.opens = 0
        self.closes = 0

    def __call__(self) -> PgConnection:
        """Open one wrapped connection and increment the open counter."""
        self.opens += 1
        real = self._connect()
        wrapped = _CountedConnection(real, self.log, self)
        return cast("PgConnection", wrapped)

    def note_close(self) -> None:
        """Record one close() forwarded by a wrapped connection."""
        self.closes += 1


class _CountedConnection(CountingConnection):
    """CountingConnection that reports close() back to its factory."""

    def __init__(self, connection: PgConnection, log: StatementLog, owner: CountingConnect) -> None:
        """Bind the owning factory for close counting."""
        super().__init__(connection, log)
        self._owner = owner

    @override
    def close(self) -> None:
        """Forward close and count it."""
        self._owner.note_close()
        super().close()
