"""Connection reuse, reconnect and transient-error mapping for the Postgres pool."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, cast

import psycopg
import pytest

from iris.adapters.postgres.errors import TransientStoreError
from iris.adapters.postgres.journal import PgJournal
from iris.adapters.postgres.pool import (
    DEFAULT_CONNECT_ATTEMPTS,
    ConnectionPool,
    shared_pool,
)
from tests.pg.helpers import FakeClock

if TYPE_CHECKING:
    from collections.abc import Callable

    from iris.adapters.postgres.stream import PgConnection


class _FakeConn:
    """Minimal connection stand-in for pool lifecycle tests."""

    def __init__(self, *, broken: bool = False) -> None:
        self.closed = False
        self.broken = broken
        self.close_calls = 0

    def close(self) -> None:
        self.closed = True
        self.close_calls += 1


def _fake_connection(conn: _FakeConn) -> PgConnection:
    return cast("PgConnection", conn)


def test_pool_reuses_per_thread_and_reconnects_when_closed() -> None:
    created: list[_FakeConn] = []
    lock = threading.Lock()

    def connect() -> PgConnection:
        with lock:
            conn = _FakeConn()
            created.append(conn)
            return _fake_connection(conn)

    pool = ConnectionPool(connect, sleep=lambda _delay: None, retry_base_s=0.0)
    first = pool.acquire()
    assert pool.acquire() is first
    assert len(created) == 1
    cast("_FakeConn", first).closed = True
    reconnected = pool.acquire()
    assert reconnected is not first
    assert len(created) == 2
    pool.close()
    assert cast("_FakeConn", reconnected).close_calls == 1


def test_pool_gives_each_thread_its_own_connection() -> None:
    created: list[_FakeConn] = []
    lock = threading.Lock()

    def connect() -> PgConnection:
        with lock:
            conn = _FakeConn()
            created.append(conn)
            return _fake_connection(conn)

    pool = ConnectionPool(connect, sleep=lambda _delay: None, retry_base_s=0.0)
    seen: list[PgConnection] = []
    barrier = threading.Barrier(2)

    def worker() -> None:
        conn = pool.acquire()
        barrier.wait()
        seen.append(conn)
        barrier.wait()

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(created) == 2
    assert seen[0] is not seen[1]
    pool.close()


def test_pool_retries_transient_open_failures_with_a_bound() -> None:
    attempts = 0
    sleeps: list[float] = []

    def connect() -> PgConnection:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            msg = "too many connections"
            raise psycopg.OperationalError(msg)
        return _fake_connection(_FakeConn())

    pool = ConnectionPool(
        connect,
        max_attempts=3,
        retry_base_s=0.1,
        retry_cap_s=0.5,
        sleep=sleeps.append,
    )
    conn = pool.acquire()
    assert isinstance(conn, _FakeConn)
    assert attempts == 3
    assert len(sleeps) == 2
    assert all(0.0 <= delay <= 0.1 * (2**index) + 0.5 for index, delay in enumerate(sleeps))
    pool.close()

    failing = ConnectionPool(
        lambda: (_ for _ in ()).throw(psycopg.OperationalError("connection reset")),
        max_attempts=2,
        retry_base_s=0.0,
        sleep=sleeps.append,
    )
    with pytest.raises(TransientStoreError) as caught:
        failing.acquire()
    assert caught.value.retryable is True


def test_pool_translates_operational_error_and_discards_connection() -> None:
    created: list[_FakeConn] = []

    def connect() -> PgConnection:
        conn = _FakeConn()
        created.append(conn)
        return _fake_connection(conn)

    pool = ConnectionPool(connect, sleep=lambda _delay: None, retry_base_s=0.0)

    def fail_during_use() -> None:
        with pool.connection():
            msg = "server closed the connection unexpectedly"
            raise psycopg.OperationalError(msg)

    with pytest.raises(TransientStoreError):
        fail_during_use()
    assert created[0].closed
    with pool.connection() as conn:
        assert conn is not created[0]
    assert len(created) == 2
    pool.close()


def test_pg_journal_maps_connect_exhaustion_to_transient_error() -> None:
    attempts = 0

    def connect() -> PgConnection:
        nonlocal attempts
        attempts += 1
        msg = "FATAL: too many connections for role"
        raise psycopg.OperationalError(msg)

    clock = FakeClock()
    journal = PgJournal(connect, clock=clock.now)
    with pytest.raises(TransientStoreError) as caught:
        journal.acquire_lease("s1", 60.0, clock.now())
    assert caught.value.retryable is True
    assert attempts == DEFAULT_CONNECT_ATTEMPTS
    with pytest.raises(TransientStoreError):
        journal.read("s1")
    assert attempts == 2 * DEFAULT_CONNECT_ATTEMPTS


def test_shared_pool_is_shared_by_factory() -> None:
    def connect() -> PgConnection:
        return _fake_connection(_FakeConn())

    assert shared_pool(connect) is shared_pool(connect)


def test_shared_pool_works_with_real_connections(
    connect: Callable[[], PgConnection],
) -> None:
    pool = shared_pool(connect)
    try:
        first = pool.acquire()
        assert pool.acquire() is first
        first.close()
        second = pool.acquire()
        assert second is not first
        assert second.execute("SELECT 1").fetchone() == (1,)
    finally:
        pool.close()
