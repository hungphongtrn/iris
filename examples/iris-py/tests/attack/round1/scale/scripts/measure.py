"""Standalone reproduction scripts for the R1-SCALE findings (no network calls).

Run as a module, e.g.::

    uv run python -m tests.attack.round1.scale.scripts.measure history
    IRIS_PG_DSN=... uv run python -m tests.attack.round1.scale.scripts.measure sql-census

The Postgres commands (sql-census, scale-explain, maxconn) use a throwaway schema
that is dropped at the end. scale-explain seeds ~1M journal + 1M outbox rows
(a few hundred MB, ~15 s). maxconn refuses to run unless max_connections <= 30 so
it never exhausts a shared database.
"""

from __future__ import annotations

import argparse
import base64
import collections
import cProfile
import hashlib
import io
import os
import pstats
import statistics
import threading
import time
import tracemalloc
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, cast

import psycopg
from psycopg import sql

from bench.runtime import RealClock, ThreadSafeIdGen
from bench.scenarios import (
    SYSTEM_PROMPT,
    build_registry,
    model_client,
    model_script,
    principal_for,
    seed_history,
)
from iris.adapters.memory import (
    FakeSandbox,
    InMemoryArtifactStore,
    InMemoryJournal,
    InMemoryToolRegistry,
    MockModelClient,
)
from iris.adapters.monty import MontySandbox
from iris.adapters.postgres.journal import PgJournal
from iris.adapters.postgres.schema import migrate
from iris.adapters.postgres.stream import PgStreamSink
from iris.core.loop import DriveDeps, ModelConfig, drive
from iris.core.types import ExecBudget, UserMessage
from tests.attack.round1.scale.scripts.instrument import CountingConnect

if TYPE_CHECKING:
    from collections.abc import Callable

    from psycopg.abc import QueryNoTemplate

    from iris.adapters.postgres.stream import PgConnection

DEFAULT_DSN = "postgresql://iris:iris@localhost:55432/iris"


def _emit(text: str) -> None:
    """Write one measurement line to stdout."""
    print(text)  # noqa: T201  # measurement script CLI output


def default_dsn() -> str:
    """Return the configured Postgres DSN."""
    return os.environ.get("IRIS_PG_DSN", DEFAULT_DSN)


def _memory_deps(  # noqa: PLR0913  # explicit test seams for one drive
    journal: InMemoryJournal,
    *,
    sandbox: FakeSandbox,
    model: MockModelClient,
    clock: RealClock,
    ids: ThreadSafeIdGen,
    registry: InMemoryToolRegistry,
) -> DriveDeps:
    """Build DriveDeps for a memory-journal drive."""
    return DriveDeps(
        journal=journal,
        sandbox=sandbox,
        registry=registry,
        model=model,
        artifacts=InMemoryArtifactStore(),
        clock=clock,
        ids=ids,
        system_prompt=SYSTEM_PROMPT,
        model_config=ModelConfig(model="mock/model"),
    )


def history_scaling_profile() -> list[dict[str, object]]:
    """Profile memory-journal drives at 100/1k/10k history units."""
    clock = RealClock()
    ids = ThreadSafeIdGen()
    registry = build_registry()
    rows: list[dict[str, object]] = []
    for units in (100, 1000, 10_000):
        journal = InMemoryJournal(clock=clock.now)
        seed_history(
            journal,
            "s",
            units,
            clock=clock,
            registry=registry,
            ids=ids,
            principal=principal_for(0),
            system_prompt=SYSTEM_PROMPT,
            compaction=False,
        )
        model = model_client(model_script("chat", turn=0, resumed=False, fake_sandbox=True))
        deps = _memory_deps(
            journal,
            sandbox=FakeSandbox(),
            model=model,
            clock=clock,
            ids=ids,
            registry=registry,
        )
        profile = cProfile.Profile()
        tracemalloc.start()
        started = time.perf_counter()
        profile.enable()
        outcome = drive(
            "s",
            UserMessage(principal=principal_for(0), text="turn 0"),
            deps,
            ExecBudget(),
        )
        profile.disable()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        row: dict[str, object] = {
            "units": units,
            "records": len(journal.read("s").records),
            "drive_ms": round(elapsed_ms, 1),
            "tracemalloc_peak_mb": round(peak / 1e6, 2),
            "outcome": outcome.type,
        }
        if units == 10_000:
            stream = io.StringIO()
            pstats.Stats(profile, stream=stream).sort_stats("cumulative").print_stats(12)
            row["cprofile_top"] = stream.getvalue()
        rows.append(row)
        _emit(str(row))
    return rows


def storage_growth_profile(turns: int = 100) -> list[dict[str, object]]:
    """Measure serialized journal bytes and request duplication per turn."""
    clock = RealClock()
    ids = ThreadSafeIdGen()
    registry = build_registry()
    journal = InMemoryJournal(clock=clock.now)
    rows: list[dict[str, object]] = []
    for turn in range(turns):
        digest = hashlib.sha256(f"msg-{turn}".encode()).digest() * 4
        text = f"turn {turn} " + base64.b64encode(digest).decode()[:200]
        model = model_client(model_script("chat", turn=turn, resumed=False, fake_sandbox=True))
        deps = _memory_deps(
            journal,
            sandbox=FakeSandbox(),
            model=model,
            clock=clock,
            ids=ids,
            registry=registry,
        )
        drive("s", UserMessage(principal=principal_for(0), text=text), deps, ExecBudget())
        if turn + 1 in {1, 10, 20, 50, 100}:
            records = journal.read("s").records
            total_bytes = sum(len(record.model_dump_json().encode()) for record in records)
            request_bytes = sum(
                len(str(record.request)) for record in records if record.type == "llm.request"
            )
            row: dict[str, object] = {
                "turns": turn + 1,
                "total_bytes": total_bytes,
                "request_bytes": request_bytes,
            }
            rows.append(row)
            _emit(str(row))
    return rows


def _normalize(statement: str) -> str:
    """Group SQL statements into short labels for the census."""
    compact = " ".join(statement.split())
    prefixes = (
        ("INSERT INTO sessions", "INSERT sessions ON CONFLICT"),
        ("UPDATE sessions SET lease_token = %s", "ACQUIRE lease UPDATE"),
        ("UPDATE sessions SET lease_token = NULL", "RELEASE lease UPDATE"),
        ("INSERT INTO idempotency_keys", "CLAIM idempotency INSERT"),
        ("UPDATE idempotency_keys", "FINALIZE idempotency UPDATE"),
        ("UPDATE sessions SET tail_offset", "CAS UPDATE sessions"),
        ("INSERT INTO journal_records", "INSERT journal_records"),
        ("INSERT INTO stream_events", "INSERT stream_events"),
        ("SELECT tail_offset, latest_compaction_offset", "READ sessions anchor"),
        ("SELECT tail_offset FROM sessions", "READ sessions tail"),
        ("SELECT parent_session_id, fork_offset", "READ fork pointer"),
        ('SELECT "offset", payload FROM journal_records', "READ journal range"),
        ("UPDATE sessions SET latest_compaction_offset", "UPDATE compaction anchor"),
    )
    for prefix, label in prefixes:
        if compact.startswith(prefix):
            return label
    return "OTHER " + compact[:60]


def sql_census(dsn: str) -> dict[str, list[str]]:
    """Run one chat and one tool drive and census every SQL wire statement."""
    schema = f"iris_attack_census_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    try:
        with psycopg.connect(dsn, options=f"-c search_path={schema}") as conn:
            migrate(conn)
        clock = RealClock()
        ids = ThreadSafeIdGen()
        registry = build_registry()
        out: dict[str, list[str]] = {}
        for scenario, sandbox in (("chat", FakeSandbox()), ("tool", MontySandbox())):
            counter = CountingConnect(
                lambda: psycopg.connect(dsn, options=f"-c search_path={schema}")
            )
            journal = PgJournal(counter, clock=clock.now)
            model = model_client(model_script(scenario, turn=0, resumed=False, fake_sandbox=False))
            deps = DriveDeps(
                journal=journal,
                sandbox=sandbox,
                registry=registry,
                model=model,
                artifacts=InMemoryArtifactStore(),
                clock=clock,
                ids=ids,
                system_prompt=SYSTEM_PROMPT,
                model_config=ModelConfig(model="mock/model"),
            )
            started = time.perf_counter()
            outcome = drive(
                f"census-{scenario}",
                UserMessage(principal=principal_for(0), text="census"),
                deps,
                ExecBudget(),
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            grouped = collections.Counter(
                _normalize(statement) for statement in counter.log.statements
            )
            out[scenario] = [f"{count:3d} {name}" for name, count in grouped.items()]
            _emit(
                f"{scenario}: drive_ms={elapsed_ms:.1f}"
                f" statements={len(counter.log.statements)}"
                f" opens={counter.opens} closes={counter.closes} outcome={outcome.type}"
            )
            for line in out[scenario]:
                _emit("  " + line)
        return out
    finally:
        with psycopg.connect(dsn, autocommit=True) as admin:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def _seed_scale_dataset(dsn: str, schema: str) -> None:
    """Fill a throwaway schema with 100k sessions and 1M journal/outbox rows."""
    with psycopg.connect(dsn, options=f"-c search_path={schema}", autocommit=True) as conn:
        migrate(conn)
        started = time.perf_counter()
        conn.execute(
            "INSERT INTO sessions (session_id, tail_offset, stream_offset, created_at)"
            " SELECT 'sess-' || i, 10, 20, now() FROM generate_series(1, 100000) i"
        )
        conn.execute(
            "INSERT INTO sessions (session_id, tail_offset, stream_offset,"
            " latest_compaction_offset, created_at)"
            " VALUES ('big', 1000000, 1000000, 999000, now())"
        )
        usermsg = (
            '{"v":1,"type":"user.message","principal":{"tenant_id":"t","actor_id":"a",'
            '"scopes":[]},"text":"hello world history row %s","attachments":[],'
            '"offset":%s,"ts":"2026-01-01T00:00:00Z"}'
        )
        comp = (
            '{"v":1,"type":"compaction","compacted_up_to_offset":998999,'
            '"summary_messages":[],"manifest_snapshot":{"tools":[],"skills":[]},'
            '"offset":999000,"ts":"2026-01-01T00:00:00Z"}'
        )
        conn.execute(
            'INSERT INTO journal_records (session_id, "offset", type, v, payload, created_at)'
            " SELECT 'big', i, CASE WHEN i=999000 THEN 'compaction' ELSE 'user.message' END,"
            " 1, CASE WHEN i=999000 THEN %s::jsonb ELSE format(%s, i, i)::jsonb END, now()"
            " FROM generate_series(0, 999999) i",
            (comp, usermsg),
        )
        delta = (
            '{"v":1,"type":"text.delta","generation_id":"gen","delta":"history reply %s",'
            '"offset":%s,"ts":"2026-01-01T00:00:00Z"}'
        )
        conn.execute(
            'INSERT INTO stream_events (stream_id, "offset", payload, created_at)'
            " SELECT 'big', i, format(%s, i, i)::jsonb, now()"
            " FROM generate_series(0, 999999) i",
            (delta,),
        )
        conn.execute("ANALYZE sessions")
        conn.execute("ANALYZE journal_records")
        conn.execute("ANALYZE stream_events")
        _emit(f"seed_s={time.perf_counter() - started:.2f}")
        sizes = conn.execute(
            "SELECT (SELECT count(*) FROM sessions),"
            " (SELECT count(*) FROM journal_records),"
            " (SELECT count(*) FROM stream_events),"
            " pg_size_pretty(pg_total_relation_size('sessions')),"
            " pg_size_pretty(pg_total_relation_size('journal_records')),"
            " pg_size_pretty(pg_total_relation_size('stream_events'))"
        ).fetchone()
        _emit(f"sizes: {sizes}")


def _explain_hot_queries(dsn: str, schema: str) -> None:
    """EXPLAIN ANALYZE the hot queries against the seeded scale dataset."""
    cases: list[tuple[str, str, tuple[object, ...]]] = [
        (
            "rehydrate_sessions",
            "SELECT tail_offset, latest_compaction_offset FROM sessions WHERE session_id=%s",
            ("big",),
        ),
        (
            "fork_pointer",
            ("SELECT parent_session_id, fork_offset FROM sessions WHERE session_id=%s"),
            ("big",),
        ),
        (
            "journal_range_tail",
            (
                'SELECT "offset", payload FROM journal_records'
                ' WHERE session_id=%s AND "offset">=%s AND "offset"<%s ORDER BY "offset"'
            ),
            ("big", 999000, 1000000),
        ),
        (
            "outbox_page_tail",
            (
                'SELECT "offset", payload FROM stream_events'
                ' WHERE stream_id=%s AND "offset">=%s ORDER BY "offset" LIMIT %s'
            ),
            ("big", 999900, 101),
        ),
    ]
    with psycopg.connect(dsn, options=f"-c search_path={schema}") as conn:
        for label, query, params in cases:
            explain = cast("QueryNoTemplate", "EXPLAIN (ANALYZE, BUFFERS) " + query)
            rows = conn.execute(explain, params).fetchall()
            _emit(f"--- {label}")
            for row in rows:
                _emit("  " + str(row[0]))


def _poll_read_stream(dsn: str, schema: str) -> None:
    """Measure read_stream latency and connection opens across 1k polls."""
    opens = {"count": 0}

    def connect() -> PgConnection:
        opens["count"] += 1
        return psycopg.connect(dsn, options=f"-c search_path={schema}")

    sink = PgStreamSink(cast("Callable[[], PgConnection]", connect))
    for offset in (0, 500_000, 999_900):
        timings: list[float] = []
        for _ in range(10):
            t0 = time.perf_counter()
            page = sink.read("big", offset)
            timings.append((time.perf_counter() - t0) * 1000.0)
        _emit(
            f"read_stream offset={offset} p50_ms={statistics.median(timings):.2f}"
            f" events={len(page.events)} up_to_date={page.up_to_date}"
        )

    def poll(offset: int) -> tuple[float, str | None]:
        t0 = time.perf_counter()
        try:
            sink.read("big", offset)
        except Exception as exc:  # noqa: BLE001  # classify poller failures in output
            return (time.perf_counter() - t0) * 1000.0, type(exc).__name__
        return (time.perf_counter() - t0) * 1000.0, None

    for concurrency in (1, 8, 32, 64):
        opens["count"] = 0
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            results = list(pool.map(poll, [999_900 + (i % 100) for i in range(1000)]))
        elapsed = time.perf_counter() - t0
        latencies = sorted(item[0] for item in results)
        errors = collections.Counter(item[1] for item in results if item[1] is not None)
        _emit(
            f"pollers conc={concurrency} n=1000 throughput={1000 / elapsed:.0f}/s"
            f" p50={statistics.median(latencies):.2f}ms"
            f" p95={latencies[int(len(latencies) * 0.95)]:.2f}ms"
            f" opens={opens['count']} errors={dict(errors)}"
        )


def scale_explain(dsn: str) -> None:
    """Seed 100k sessions + 1M journal/outbox rows, EXPLAIN hot queries, poll 1k times."""
    schema = f"iris_attack_scale_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    try:
        _seed_scale_dataset(dsn, schema)
        _explain_hot_queries(dsn, schema)
        _poll_read_stream(dsn, schema)
    finally:
        with psycopg.connect(dsn, autocommit=True) as admin:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def maxconn_probe(dsn: str) -> None:
    """Race 40 synchronized drives against a low-max_connections Postgres cluster."""
    schema = f"iris_attack_maxconn_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    try:
        with psycopg.connect(dsn, options=f"-c search_path={schema}") as conn:
            migrate(conn)
        with psycopg.connect(dsn) as conn:
            limit = conn.execute("SHOW max_connections").fetchone()
        max_conn = int(cast("tuple[int]", limit)[0]) if limit is not None else 0
        if max_conn > 30:
            message = (
                f"refusing maxconn probe: max_connections={max_conn} (>30);"
                " point IRIS_PG_DSN at a throwaway cluster"
            )
            raise RuntimeError(message)
        clock = RealClock()
        ids = ThreadSafeIdGen()
        registry = build_registry()
        barrier = threading.Barrier(40)
        errors: collections.Counter[str] = collections.Counter()
        okay = [0]
        lock = threading.Lock()

        def worker(index: int) -> None:
            def connect() -> PgConnection:
                conn = psycopg.connect(dsn, options=f"-c search_path={schema}", connect_timeout=5)
                time.sleep(0.05)
                return conn

            journal = PgJournal(connect, clock=clock.now)
            model = model_client(model_script("chat", turn=0, resumed=False, fake_sandbox=True))
            deps = DriveDeps(
                journal=journal,
                sandbox=FakeSandbox(),
                registry=registry,
                model=model,
                artifacts=InMemoryArtifactStore(),
                clock=clock,
                ids=ids,
                system_prompt=SYSTEM_PROMPT,
                model_config=ModelConfig(model="mock/model"),
            )
            barrier.wait()
            try:
                outcome = drive(
                    f"mc-{index}",
                    UserMessage(principal=principal_for(index), text="t0"),
                    deps,
                    ExecBudget(),
                )
                with lock:
                    if outcome.type == "turn.done":
                        okay[0] += 1
                    else:
                        errors["outcome:" + outcome.type] += 1
            except Exception as exc:  # noqa: BLE001  # classify every failure type
                with lock:
                    errors[type(exc).__name__] += 1

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(40)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        _emit(f"max_connections={max_conn} ok={okay[0]} errors={dict(errors)}")
    finally:
        with psycopg.connect(dsn, autocommit=True) as admin:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def main() -> None:
    """CLI entrypoint for the measurement scripts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=["history", "storage", "sql-census", "scale-explain", "maxconn"],
    )
    parser.add_argument("--turns", type=int, default=100)
    args = parser.parse_args()
    if args.command == "history":
        history_scaling_profile()
    elif args.command == "storage":
        storage_growth_profile(turns=cast("int", args.turns))
    else:
        dsn = default_dsn()
        if args.command == "sql-census":
            sql_census(dsn)
        elif args.command == "scale-explain":
            scale_explain(dsn)
        else:
            maxconn_probe(dsn)


if __name__ == "__main__":
    main()
