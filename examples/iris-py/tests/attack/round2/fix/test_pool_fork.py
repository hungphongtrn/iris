"""R2-FIX: the process-local connection pool is not reset across fork().

The pool shares one connection per thread inside a process. After os.fork() the
child inherits the parent's idle/live connection objects, so parent and child can
use the same Postgres socket concurrently (interleaved wire protocol -> corrupted
results / cross-session data). bench/harness.py forks workers for the Postgres
backend, so this is a reachable deployment shape (SPEC 5.11 durability under
serverless concurrency; pool module invariant "a connection is never used by two
threads at once").
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, cast

from iris.adapters.postgres.pool import ConnectionPool

if TYPE_CHECKING:
    from collections.abc import Callable

    from iris.adapters.postgres.stream import PgConnection


class _FakeConnection:
    """Minimal stand-in for a psycopg connection (no database is contacted)."""

    def __init__(self) -> None:
        self.closed = False
        self.broken = False

    def close(self) -> None:
        """Mark the fake connection closed."""
        self.closed = True


def _factory(opened: list[_FakeConnection]) -> Callable[[], PgConnection]:
    """Connection factory recording every connection it opens."""

    def connect() -> PgConnection:
        conn = _FakeConnection()
        opened.append(conn)
        return cast("PgConnection", conn)

    return connect


def test_forked_child_does_not_reuse_the_parent_connection() -> None:
    """A child process must open its own connection, never inherit the parent's."""
    opened: list[_FakeConnection] = []
    connect = _factory(opened)
    pool = ConnectionPool(connect, max_size=2)
    parent_conn = pool.acquire()
    pool.release(parent_conn)
    pid = os.fork()
    if pid == 0:  # pragma: no cover - child process branch
        status = 1
        try:
            child_conn = pool.acquire()
            status = 0 if child_conn is not parent_conn else 3
            pool.release(child_conn)
        except BaseException:  # noqa: BLE001  # the child must always exit
            status = 4
        os._exit(status)
    _pid, raw_status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(raw_status) == 0
