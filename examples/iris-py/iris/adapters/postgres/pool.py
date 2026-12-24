"""Process-local Postgres connection reuse for the journal and stream adapters.

psycopg_pool is not a project dependency (checked with uv pip list; the project
does not add dependencies for P5), so this module implements the small pool we need:

  * A bounded checkout pool of connections, shared by all adapters constructed
    with the same connect factory within a process/container (e.g. PgJournal +
    PgStreamSink in the Lambda composition root). At most max_size connections are
    open per pool no matter how many threads are active; extra threads wait for a
    free connection instead of exhausting the database.
  * Checkouts are re-entrant per thread (a nested adapter call on the same thread
    reuses its connection instead of deadlocking), and a connection is never used
    by two threads at once.
  * Each adapter operation still opens its own short transaction; no database lock
    or transaction is held across adapter calls. Connections are left idle between
    calls with no session state and no adapter-created prepared statements, so the
    pool is compatible with RDS Proxy transaction pooling.
  * Closed or broken connections are discarded and re-opened lazily. Connection
    failures (exhaustion, server shutdown, reset, serialization failure) are
    retried a bounded number of times with jittered backoff when opening a
    connection, then surfaced as TransientStoreError.
"""

from __future__ import annotations

import contextlib
import os
import secrets
import threading
import time
import weakref
from typing import TYPE_CHECKING, cast

import psycopg

from iris.adapters.postgres.errors import TransientStoreError

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from iris.adapters.postgres.stream import PgConnection

DEFAULT_CONNECT_ATTEMPTS = 3
"""Total attempts for opening a connection before raising TransientStoreError."""

DEFAULT_RETRY_BASE_S = 0.05
"""Base delay for bounded jittered connect retry backoff (seconds)."""

DEFAULT_RETRY_CAP_S = 0.5
"""Upper bound on one connect retry delay (seconds)."""

DEFAULT_POOL_SIZE = 16
"""Maximum simultaneous connections held by one shared pool."""


def _close_quietly(conn: object) -> None:
    """Close a connection, ignoring errors from an already-broken socket."""
    close = getattr(conn, "close", None)
    if callable(close):
        with contextlib.suppress(Exception):
            close()


class ConnectionPool:
    """Bounded, thread-safe connection pool with reconnect, retry and reentrancy."""

    def __init__(  # noqa: PLR0913  # tuning knobs are keyword-only with defaults
        self,
        connect: Callable[[], PgConnection],
        *,
        close_on_release: bool = True,
        max_size: int = DEFAULT_POOL_SIZE,
        max_attempts: int = DEFAULT_CONNECT_ATTEMPTS,
        retry_base_s: float = DEFAULT_RETRY_BASE_S,
        retry_cap_s: float = DEFAULT_RETRY_CAP_S,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Create a pool over a connection factory.

        Args:
            connect: Factory opening a connection (search_path already configured).
            close_on_release: Close idle connections when the pool is collected.
            max_size: Maximum simultaneous connections (must be positive).
            max_attempts: Total connect attempts before raising TransientStoreError.
            retry_base_s: Base delay for exponential jittered backoff.
            retry_cap_s: Cap for a single retry delay.
            sleep: Injectable sleep function (tests use a no-op).

        Raises:
            ValueError: max_size or max_attempts is not positive.
        """
        if max_size < 1:
            msg = "max_size must be at least 1"
            raise ValueError(msg)
        if max_attempts < 1:
            msg = "max_attempts must be at least 1"
            raise ValueError(msg)
        self._connect_ref: weakref.ReferenceType[Callable[[], PgConnection]] | None
        self._connect_strong: Callable[[], PgConnection] | None
        try:
            self._connect_ref = weakref.ref(connect)
            self._connect_strong = None
        except TypeError:
            self._connect_ref = None
            self._connect_strong = connect
        self._close_on_release = close_on_release
        self._max_size = max_size
        self._max_attempts = max_attempts
        self._retry_base_s = retry_base_s
        self._retry_cap_s = retry_cap_s
        self._sleep = sleep
        self._local = threading.local()
        self._cond = threading.Condition()
        self._idle: list[PgConnection] = []
        self._live: dict[int, PgConnection] = {}
        self._slots = 0
        self._closed = False
        finalizer = self._finalize_close if close_on_release else self._finalize_forget
        self._finalizer = weakref.finalize(self, finalizer, self._live, self._idle, self._cond)
        self._finalizer.atexit = False
        _register_pool(self)

    def _reset_after_fork(self) -> None:
        """Drop inherited process-local state in a forked child.

        The child must never use (or close) the parent's sockets: it simply forgets
        them and opens its own connections lazily. Thread-local checkouts, the idle
        and live sets, the slot count and the condition are all replaced, because
        only the forking thread survives and a lock may have been held at fork time.
        """
        if self._finalizer.alive:
            self._finalizer.detach()
        self._local = threading.local()
        self._cond = threading.Condition()
        self._idle = []
        self._live = {}
        self._slots = 0
        self._closed = False
        finalizer = self._finalize_close if self._close_on_release else self._finalize_forget
        self._finalizer = weakref.finalize(self, finalizer, self._live, self._idle, self._cond)
        self._finalizer.atexit = False

    @staticmethod
    def _finalize_close(
        live: dict[int, PgConnection],
        idle: list[PgConnection],
        cond: threading.Condition,
    ) -> None:
        """Close every connection still referenced when a pool is collected."""
        with cond:
            pending = [*live.values(), *idle]
            live.clear()
            idle.clear()
        for conn in pending:
            _close_quietly(conn)

    @staticmethod
    def _finalize_forget(
        live: dict[int, PgConnection],
        idle: list[PgConnection],
        cond: threading.Condition,
    ) -> None:
        """Drop references without closing when the host owns connection lifetime."""
        with cond:
            live.clear()
            idle.clear()

    @staticmethod
    def _usable(conn: PgConnection) -> bool:
        """Return False when the connection reports closed or broken."""
        return not (bool(getattr(conn, "closed", False)) or bool(getattr(conn, "broken", False)))

    def _factory(self) -> Callable[[], PgConnection]:
        """Return the live connect factory or fail with a typed error."""
        factory = self._connect_ref() if self._connect_ref is not None else self._connect_strong
        if factory is None:
            msg = "postgres connection factory is no longer available"
            raise TransientStoreError(msg)
        return factory

    def _open(self) -> PgConnection:
        """Open one connection, retrying transient failures with jittered backoff."""
        factory = self._factory()
        last_error: BaseException | None = None
        for attempt in range(self._max_attempts):
            try:
                return factory()
            except (psycopg.OperationalError, OSError) as exc:
                last_error = exc
                if attempt + 1 >= self._max_attempts:
                    break
                backoff = min(self._retry_cap_s, self._retry_base_s * (2**attempt))
                if backoff > 0:
                    self._sleep(secrets.SystemRandom().uniform(0.0, backoff))
        msg = f"postgres connection failed after {self._max_attempts} attempt(s): {last_error}"
        raise TransientStoreError(msg) from last_error

    def _checkout(self) -> PgConnection:
        """Take an idle connection or reserve a slot, then open one if needed."""
        with self._cond:
            while True:
                if self._closed:
                    msg = "postgres connection pool is closed"
                    raise TransientStoreError(msg)
                while self._idle:
                    conn = self._idle.pop()
                    if self._usable(conn):
                        return conn
                    self._live.pop(id(conn), None)
                    self._slots -= 1
                    _close_quietly(conn)
                if self._slots < self._max_size:
                    self._slots += 1
                    break
                self._cond.wait()
        try:
            conn = self._open()
        except BaseException:
            with self._cond:
                self._slots -= 1
                self._cond.notify()
            raise
        with self._cond:
            self._live[id(conn)] = conn
        return conn

    def _checkin(self, conn: PgConnection) -> None:
        """Return a healthy connection to the idle list (or close it)."""
        with self._cond:
            if self._closed or not self._usable(conn):
                self._live.pop(id(conn), None)
                self._slots -= 1
                self._cond.notify()
                _close_quietly(conn)
                return
            self._idle.append(conn)
            self._cond.notify()

    def discard(self, conn: PgConnection) -> None:
        """Forget and close a connection (safe if already discarded)."""
        with self._cond:
            tracked = self._live.pop(id(conn), None) is not None
            if any(idle is conn for idle in self._idle):
                self._idle = [idle for idle in self._idle if idle is not conn]
            if tracked:
                self._slots -= 1
                self._cond.notify()
        _close_quietly(conn)

    def acquire(self) -> PgConnection:
        """Return a connection for the calling thread (re-entrant).

        Returns:
            A usable connection; release it with release() or the connection()
            context manager.

        Raises:
            TransientStoreError: The factory failed after bounded retries or the
                pool is closed.
        """
        current = cast("PgConnection | None", getattr(self._local, "conn", None))
        if current is not None:
            if self._usable(current):
                self._local.depth = int(getattr(self._local, "depth", 0)) + 1
                return current
            self._local.conn = None
            self._local.depth = 0
            self.discard(current)
        conn = self._checkout()
        self._local.conn = conn
        self._local.depth = 1
        return conn

    def release(self, conn: PgConnection) -> None:
        """Release one checkout (the connection returns to the pool at depth 0)."""
        if getattr(self._local, "conn", None) is not conn:
            return
        depth = int(getattr(self._local, "depth", 1)) - 1
        if depth > 0:
            self._local.depth = depth
            return
        self._local.conn = None
        self._local.depth = 0
        self._checkin(conn)

    @contextlib.contextmanager
    def connection(self) -> Generator[PgConnection]:
        """Yield a pooled connection and return it afterwards.

        Yields:
            A usable connection. The caller opens its own short transaction.

        Raises:
            TransientStoreError: Opening or using the connection failed transiently.
        """
        conn = self.acquire()
        try:
            yield conn
        except psycopg.OperationalError as exc:
            self.discard(conn)
            self._local.conn = None
            self._local.depth = 0
            msg = f"transient postgres failure: {exc}"
            raise TransientStoreError(msg) from exc
        except BaseException:
            if self._usable(conn):
                self.release(conn)
            else:
                self.discard(conn)
                self._local.conn = None
                self._local.depth = 0
            raise
        else:
            self.release(conn)

    def close(self) -> None:
        """Close every pooled connection and refuse further checkouts."""
        with self._cond:
            self._closed = True
            pending = [*self._live.values(), *self._idle]
            self._live.clear()
            self._idle.clear()
            self._cond.notify_all()
        for conn in pending:
            _close_quietly(conn)


_shared_lock = threading.Lock()
_shared_pools: weakref.WeakKeyDictionary[object, ConnectionPool] = weakref.WeakKeyDictionary()

_pools_lock = threading.Lock()
_pools: weakref.WeakSet[ConnectionPool] = weakref.WeakSet()
_fork_handler_registered = False


def _reset_pools_after_fork() -> None:
    """Reset every live pool in a forked child (one inherited at-fork handler)."""
    for pool in list(_pools):
        pool._reset_after_fork()  # noqa: SLF001  # the hook is the pool's own child reset


def _register_pool(pool: ConnectionPool) -> None:
    """Track a pool weakly and install the process-wide at-fork reset once."""
    global _fork_handler_registered  # noqa: PLW0603  # one process-wide registration flag
    if not hasattr(os, "register_at_fork"):
        return
    with _pools_lock:
        _pools.add(pool)
        if _fork_handler_registered:
            return
        os.register_at_fork(after_in_child=_reset_pools_after_fork)
        _fork_handler_registered = True


def shared_pool(
    connect: Callable[[], PgConnection],
    *,
    close_connections: bool = True,
    max_size: int = DEFAULT_POOL_SIZE,
) -> ConnectionPool:
    """Return the process-local pool shared by adapters using connect.

    Args:
        connect: Connection factory (hashable and weak-referenceable for sharing;
            unhashable or unweakrefable callables get an unshared pool).
        close_connections: Close idle connections when the pool is collected. False
            means a host owns the connection lifetime (e.g. the Lambda runtime's
            WarmConnection).
        max_size: Maximum simultaneous connections for a newly created pool.

    Returns:
        The shared ConnectionPool for the factory.
    """
    try:
        with _shared_lock:
            existing = _shared_pools.get(connect)
            if existing is not None:
                return existing
            pool = ConnectionPool(connect, close_on_release=close_connections, max_size=max_size)
            _shared_pools[connect] = pool
            return pool
    except TypeError:
        return ConnectionPool(connect, close_on_release=close_connections, max_size=max_size)


__all__ = [
    "DEFAULT_CONNECT_ATTEMPTS",
    "DEFAULT_POOL_SIZE",
    "DEFAULT_RETRY_BASE_S",
    "DEFAULT_RETRY_CAP_S",
    "ConnectionPool",
    "TransientStoreError",
    "shared_pool",
]
