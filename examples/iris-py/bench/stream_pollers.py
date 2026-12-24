"""Stream-poller load test: 1k concurrent outbox reads through the shared pool.

Usage::

    uv run python -m bench.stream_pollers --events 10000 --polls 1000

Seeds a throwaway schema with one stream of `events` outbox rows, then reads it
1000 times at concurrency 1/8/32/64/128 through PgStreamSink. Connections are
counted at the factory, so the result shows how many physical connections the
process-local pool actually opens under 128-way poller contention (it is capped
by the pool size, default 16). No model/network calls are made.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import cast

import psycopg
from psycopg import sql

from iris.adapters.postgres.schema import migrate
from iris.adapters.postgres.stream import PgConnection, PgStreamSink

DEFAULT_DSN = "postgresql://iris:iris@localhost:55432/iris"
"""Postgres DSN (same default as the bench harness)."""

DEFAULT_EVENTS = 10_000
"""Outbox rows seeded for the poller test."""

DEFAULT_POLLS = 1_000
"""Number of reads per concurrency level."""

CONCURRENCY_LEVELS = (1, 8, 32, 64, 128)
"""Poller concurrency levels measured."""


class OpenCounter:
    """Thread-safe count of physical connections opened by the factory."""

    def __init__(self) -> None:
        """Start at zero."""
        self._lock = threading.Lock()
        self.count = 0

    def bump(self) -> None:
        """Record one open."""
        with self._lock:
            self.count += 1

    def reset(self) -> None:
        """Reset before one concurrency level."""
        with self._lock:
            self.count = 0


def _percentile(values: list[float], quantile: float) -> float:
    """Linear-interpolated percentile of a list of samples."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * quantile
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def _seed(dsn: str, schema: str, events: int) -> None:
    """Create the bench schema and one stream with `events` outbox rows."""
    with psycopg.connect(dsn, options=f"-c search_path={schema}") as conn:
        migrate(conn)
        payload = json.dumps({"type": "text.delta", "v": 1, "generation_id": "gen", "delta": "x"})
        conn.execute(
            'INSERT INTO stream_events (stream_id, "offset", payload, created_at)'
            " SELECT %s, n, %s::jsonb, now() FROM generate_series(0, %s) AS n",
            ("poll-stream", payload, events - 1),
        )


def _read(
    sink: PgStreamSink,
    index: int,
    latencies: list[float],
    latency_lock: threading.Lock,
    errors: list[str],
) -> None:
    """Run one timed read and record its latency or error."""
    started = time.perf_counter()
    try:
        sink.read("poll-stream", index % 1000)
    except Exception as exc:  # noqa: BLE001  # classify every poller failure
        with latency_lock:
            errors.append(type(exc).__name__)
    finally:
        elapsed = (time.perf_counter() - started) * 1000.0
        with latency_lock:
            latencies.append(elapsed)


def _measure(
    dsn: str, schema: str, polls: int, concurrency: int, opens: OpenCounter
) -> dict[str, object]:
    """Measure `polls` reads at one concurrency level."""
    counter = [0]
    lock = threading.Lock()

    def connect() -> PgConnection:
        opens.bump()
        return psycopg.connect(dsn, options=f"-c search_path={schema}")

    sink = PgStreamSink(connect)
    latencies: list[float] = []
    latency_lock = threading.Lock()
    errors: list[str] = []

    def poll() -> None:
        while True:
            with lock:
                index = counter[0]
                counter[0] += 1
            if index >= polls:
                return
            _read(sink, index, latencies, latency_lock, errors)

    opens.reset()
    started = time.perf_counter()
    threads = [threading.Thread(target=poll) for _ in range(concurrency)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    elapsed = time.perf_counter() - started
    return {
        "concurrency": concurrency,
        "polls": polls,
        "throughput_per_s": round(polls / elapsed, 1),
        "p50_ms": round(statistics.median(latencies), 2),
        "p95_ms": round(_percentile(latencies, 0.95), 2),
        "p99_ms": round(_percentile(latencies, 0.99), 2),
        "opens": opens.count,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(prog="bench.stream_pollers", description=__doc__)
    parser.add_argument("--dsn", default=DEFAULT_DSN)
    parser.add_argument("--events", type=int, default=DEFAULT_EVENTS)
    parser.add_argument("--polls", type=int, default=DEFAULT_POLLS)
    parser.add_argument("--out", default="bench/results/round1/stream-pollers.json")
    args = parser.parse_args(argv)
    dsn = cast("str", args.dsn)
    schema = f"iris_poll_{uuid.uuid4().hex[:10]}"
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    opens = OpenCounter()
    try:
        _seed(dsn, schema, cast("int", args.events))
        rows = [
            _measure(dsn, schema, cast("int", args.polls), level, opens)
            for level in CONCURRENCY_LEVELS
        ]
    finally:
        with psycopg.connect(dsn, autocommit=True) as admin:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
    document = {
        "meta": {"scenario": "stream_pollers", "events": args.events, "polls": args.polls},
        "levels": rows,
    }
    out = Path(cast("str", args.out))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(document, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
