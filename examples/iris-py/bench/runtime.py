"""Benchmark instrumentation: timing, DB counting proxies and latency models.

Everything here is measurement-only: it wraps the real adapters (Postgres journal,
Monty sandbox, scripted model) without changing their behaviour. No real network
calls are ever made.
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Self, cast, override

import psycopg

from iris.core.errors import ModelCallError

if TYPE_CHECKING:
    import random
    from collections.abc import Iterable
    from types import TracebackType

    from psycopg import Cursor, Transaction
    from psycopg.abc import Params, Query, QueryNoTemplate

    from iris.adapters.postgres.stream import PgConnection
    from iris.core.protocols import (
        HostBridge,
        ModelClient,
        ModelResult,
        Sandbox,
        SandboxSession,
    )
    from iris.core.types import ChatRequest, SandboxContext, SandboxResult


MILLISECONDS_PER_SECOND = 1000.0
"""Unit conversion constant."""

P95_Z_SCORE = 1.6448536269514722
"""Standard normal quantile for the 95th percentile (used to fit the latency curve)."""


def percentile(values: list[float], quantile: float) -> float:
    """Linear-interpolated percentile of `values` (empty list -> 0.0).

    Args:
        values: Samples, unsorted.
        quantile: Fraction in [0, 1].

    Returns:
        Interpolated quantile.
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * quantile
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def summarize(values: list[float]) -> dict[str, float]:
    """Return count/mean/p50/p95/p99/max for one metric.

    Args:
        values: Samples.

    Returns:
        Summary mapping.
    """
    if not values:
        return {"count": 0.0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    return {
        "count": float(len(values)),
        "mean": sum(values) / len(values),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "max": max(values),
    }


@dataclass(slots=True)
class DriveSample:
    """Metrics collected for a single drive() invocation."""

    session_id: str
    turn: int
    wall_ms: float
    thread_cpu_ms: float
    process_cpu_ms: float
    db_queries: int
    db_rows: int
    db_txn_ms: float
    sandbox_ms: float
    outcome: str
    parked_call_id: str | None = None
    busy_reason: str | None = None
    error: str | None = None


@dataclass(slots=True)
class PeakTracker:
    """Process-wide open/peak connection counter shared by all worker threads."""

    _open: int = field(default=0, repr=False)
    _peak: int = field(default=0, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def opened(self) -> None:
        """Record one newly opened connection."""
        with self._lock:
            self._open += 1
            self._peak = max(self._peak, self._open)

    def closed(self) -> None:
        """Record one closed connection."""
        with self._lock:
            self._open = max(0, self._open - 1)

    @property
    def peak(self) -> int:
        """High-water mark of simultaneous connections.

        Returns:
            Peak open connection count.
        """
        with self._lock:
            return self._peak


@dataclass(slots=True)
class ConnectionStats:
    """Per-thread DB counters (queries, rows, transaction time)."""

    queries: int = 0
    rows: int = 0
    txn_ms: float = 0.0
    peak: PeakTracker | None = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record_query(self, row_count: int) -> None:
        """Count one executed statement and its affected/returned rows.

        Args:
            row_count: Cursor rowcount (negative means "not applicable").
        """
        with self._lock:
            self.queries += 1
            if row_count > 0:
                self.rows += row_count

    def record_rows(self, row_count: int) -> None:
        """Count rows written by executemany.

        Args:
            row_count: Cursor rowcount after executemany.
        """
        if row_count <= 0:
            return
        with self._lock:
            self.rows += row_count

    def record_txn(self, elapsed_ms: float) -> None:
        """Accumulate transaction wall time.

        Args:
            elapsed_ms: Milliseconds spent inside one transaction block.
        """
        with self._lock:
            self.txn_ms += elapsed_ms

    def opened(self) -> None:
        """Track one newly opened connection (peak lives in the shared tracker)."""
        if self.peak is not None:
            self.peak.opened()

    def closed(self) -> None:
        """Track one closed connection."""
        if self.peak is not None:
            self.peak.closed()

    def snapshot(self) -> tuple[int, int, float]:
        """Return (queries, rows, txn_ms) atomically.

        Returns:
            Snapshot tuple.
        """
        with self._lock:
            return self.queries, self.rows, self.txn_ms


class CountingTransaction:
    """Context manager proxy that times one psycopg transaction."""

    def __init__(
        self, transaction: AbstractContextManager[Transaction], stats: ThreadStats
    ) -> None:
        """Wrap `transaction` and report elapsed time to the calling thread's stats."""
        self._transaction = transaction
        self._stats = stats
        self._started = 0.0

    def __enter__(self) -> Transaction:
        """Enter the wrapped transaction and start the timer."""
        self._started = time.perf_counter()
        return self._transaction.__enter__()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool | None:
        """Exit the transaction, record elapsed time and propagate the result."""
        elapsed_ms = (time.perf_counter() - self._started) * MILLISECONDS_PER_SECOND
        self._stats.current().record_txn(elapsed_ms)
        return self._transaction.__exit__(exc_type, exc, tb)


class CountingCursor:
    """Cursor proxy that counts rows written by executemany()."""

    def __init__(self, cursor: Cursor[tuple[object, ...]], stats: ThreadStats) -> None:
        """Wrap one real cursor."""
        self._cursor = cursor
        self._stats = stats

    def __enter__(self) -> Self:
        """Enter the underlying cursor context."""
        self._cursor.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool | None:
        """Exit the underlying cursor context."""
        return self._cursor.__exit__(exc_type, exc, tb)

    def executemany(self, query: Query, params_seq: Iterable[Params]) -> None:
        """Run executemany and count the written rows.

        Args:
            query: SQL statement.
            params_seq: Sequence of parameter tuples.
        """
        self._cursor.executemany(query, params_seq)
        self._stats.current().record_rows(self._cursor.rowcount)


class CountingConnection:
    """Connection proxy: counts statements/rows and times transactions.

    Only the surface used by the journal adapter is delegated explicitly
    (execute, cursor, transaction, close); anything else would be a programming
    error routed through the journal's typed connection alias.
    """

    def __init__(self, connection: PgConnection, stats: ThreadStats) -> None:
        """Wrap a real connection.

        Counters are attributed to the thread that is *using* the connection at
        call time, not the thread that happened to open it: the pool hands one
        physical connection to different worker threads over its lifetime.
        """
        self._connection = connection
        self._stats = stats
        self._closed = False

    def execute(
        self, query: QueryNoTemplate, params: Params | None = None
    ) -> Cursor[tuple[object, ...]]:
        """Execute one statement and count it.

        Args:
            query: SQL statement.
            params: Optional parameters.

        Returns:
            The real cursor.
        """
        cursor = self._connection.execute(query, params)
        self._stats.current().record_query(cursor.rowcount)
        return cursor

    def cursor(self) -> CountingCursor:
        """Return an instrumented cursor context manager.

        Returns:
            CountingCursor over a fresh real cursor.
        """
        return CountingCursor(self._connection.cursor(), self._stats)

    def transaction(
        self,
        savepoint_name: str | None = None,
        *,
        force_rollback: bool = False,
    ) -> AbstractContextManager[Transaction]:
        """Return a timed transaction context manager.

        Args:
            savepoint_name: Optional savepoint name.
            force_rollback: Roll back instead of commit on exit.

        Returns:
            Timed transaction context manager.
        """
        transaction = self._connection.transaction(savepoint_name, force_rollback=force_rollback)
        return CountingTransaction(transaction, self._stats)

    def close(self) -> None:
        """Close the wrapped connection once and update the open counter."""
        if self._closed:
            return
        self._closed = True
        self._connection.close()
        self._stats.current().closed()


@dataclass(slots=True)
class ThreadStats:
    """Per-thread connection counters plus a process-wide peak tracker."""

    peak: PeakTracker = field(default_factory=PeakTracker)
    _local: threading.local = field(default_factory=threading.local, repr=False)

    def current(self) -> ConnectionStats:
        """Return this thread's counters, creating them on first use.

        Returns:
            Per-thread ConnectionStats.
        """
        stats = getattr(self._local, "stats", None)
        if not isinstance(stats, ConnectionStats):
            stats = ConnectionStats(peak=self.peak)
            self._local.stats = stats
        return stats

    @property
    def peak_connections(self) -> int:
        """Process-wide peak simultaneous connections.

        Returns:
            Peak connection count.
        """
        return self.peak.peak


class CountingConnectionFactory:
    """Connection factory for PgJournal that instruments every connection."""

    def __init__(self, dsn: str, schema: str, stats: ThreadStats) -> None:
        """Bind the DSN, search_path schema and shared counters."""
        self._dsn = dsn
        self._schema = schema
        self._stats = stats

    def __call__(self) -> PgConnection:
        """Open one connection scoped to the benchmark schema.

        Returns:
            Instrumented connection (typed as the journal's connection alias).
        """
        connection = psycopg.connect(self._dsn, options=f"-c search_path={self._schema}")
        self._stats.current().opened()
        return cast("PgConnection", CountingConnection(connection, self._stats))


class TimingSandboxSession:
    """Sandbox session proxy that records execute() wall time."""

    def __init__(self, session: SandboxSession, sink: list[float]) -> None:
        """Wrap one session and append elapsed milliseconds to `sink`."""
        self._session = session
        self._sink = sink

    def execute(
        self,
        code: str,
        bridge: HostBridge,
        state_blob: bytes | None = None,
    ) -> SandboxResult:
        """Measure one sandbox execution.

        Args:
            code: Sandbox source.
            bridge: Host bridge.
            state_blob: Optional snapshot.

        Returns:
            The real sandbox result.
        """
        started = time.perf_counter()
        try:
            return self._session.execute(code, bridge, state_blob)
        finally:
            self._sink.append((time.perf_counter() - started) * MILLISECONDS_PER_SECOND)

    def close(self) -> None:
        """Close the wrapped session."""
        self._session.close()


class TimingSandboxManager(AbstractContextManager[TimingSandboxSession]):
    """Context manager returned by TimingSandbox.open()."""

    def __init__(
        self,
        manager: AbstractContextManager[SandboxSession],
        sink: list[float],
    ) -> None:
        """Wrap a real session manager."""
        self._manager = manager
        self._sink = sink
        self._session: TimingSandboxSession | None = None

    @override
    def __enter__(self) -> TimingSandboxSession:
        """Open the real session and wrap it."""
        self._session = TimingSandboxSession(self._manager.__enter__(), self._sink)
        return self._session

    @override
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool | None:
        """Close the real session."""
        return self._manager.__exit__(exc_type, exc, tb)


class TimingSandbox:
    """Sandbox proxy recording per-pass execute() latency into a shared list."""

    def __init__(self, inner: Sandbox, sink: list[float]) -> None:
        """Wrap `inner`, appending latencies (ms) to `sink`."""
        self._inner = inner
        self._sink = sink
        self.supports_snapshot = inner.supports_snapshot

    def open(self, context: SandboxContext) -> AbstractContextManager[TimingSandboxSession]:
        """Open a timed session.

        Args:
            context: Sandbox context.

        Returns:
            Timed session context manager.
        """
        return TimingSandboxManager(self._inner.open(context), self._sink)


def _latency_parameters(p50_ms: float, p95_ms: float) -> tuple[float, float] | None:
    """Fit a lognormal (mu, sigma) from a median and 95th percentile.

    Args:
        p50_ms: Median latency in milliseconds.
        p95_ms: 95th percentile latency in milliseconds.

    Returns:
        (mu, sigma) in log-space, or None when latency is disabled.
    """
    if p50_ms <= 0:
        return None
    mu = math.log(p50_ms)
    if p95_ms <= p50_ms:
        return mu, 0.0
    sigma = max((math.log(p95_ms) - mu) / P95_Z_SCORE, 0.0)
    return mu, sigma


@dataclass(frozen=True, slots=True)
class LatencyProfile:
    """Injected model latency distribution and failure rate."""

    p50_ms: float = 0.0
    p95_ms: float = 0.0
    failure_rate: float = 0.0
    seed: int = 0

    def sample_ms(self, rng: random.Random) -> float:
        """Draw one latency sample in milliseconds.

        Args:
            rng: Seeded generator.

        Returns:
            Sampled latency (0.0 when disabled).
        """
        params = _latency_parameters(self.p50_ms, self.p95_ms)
        if params is None:
            return 0.0
        mu, sigma = params
        if sigma == 0.0:
            return self.p50_ms
        return math.exp(mu + sigma * rng.gauss(0.0, 1.0))


class LatencyModelClient:
    """ModelClient wrapper injecting sleep latency and optional failures."""

    def __init__(
        self,
        inner: ModelClient,
        profile: LatencyProfile,
        rng: random.Random,
    ) -> None:
        """Wrap `inner` with `profile` and a per-call generator `rng`."""
        self._inner = inner
        self._profile = profile
        self._rng = rng

    def complete(self, request: ChatRequest) -> ModelResult:
        """Sleep for a sampled latency, maybe fail, then delegate.

        Args:
            request: Wire request.

        Returns:
            The inner result.

        Raises:
            ModelCallError: When the injected failure fires (non-retryable).
        """
        latency_ms = self._profile.sample_ms(self._rng)
        if latency_ms > 0:
            time.sleep(latency_ms / MILLISECONDS_PER_SECOND)
        if self._profile.failure_rate > 0 and self._rng.random() < self._profile.failure_rate:
            msg = "injected model failure"
            raise ModelCallError(msg, retryable=False)
        return self._inner.complete(request)


class RealClock:
    """Wall clock returning timezone-aware UTC timestamps."""

    def now(self) -> datetime:
        """Return the current UTC time.

        Returns:
            Aware datetime.
        """
        return datetime.now(UTC)


class ThreadSafeIdGen:
    """Process-unique id generator safe under worker threads."""

    def __init__(self, prefix: str = "") -> None:
        """Create a generator whose ids carry an optional `prefix`."""
        self._prefix = prefix

    def new_id(self, kind: str) -> str:
        """Return a fresh id for `kind`.

        Args:
            kind: Logical id kind (run, wake, call, generation).

        Returns:
            Unique string.
        """
        return f"{self._prefix}{kind}-{uuid.uuid4().hex[:16]}"
