"""Extra measurements: hot session, pollers, processes, growth, long session.

Usage (against a throwaway Postgres, never the shared one for heavy runs)::

    uv run python -m bench.extra hot --dsn DSN --out FILE

Modes: hot, pollers, procs, growth, long. The model is always scripted.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import random
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, cast

import psycopg
from psycopg import sql

from bench import harness
from bench.invariants import check_run
from bench.runtime import LatencyModelClient, LatencyProfile, percentile
from bench.scenarios import SYSTEM_PROMPT, model_client, model_script, principal_for
from iris.adapters.lambda_.summarizer import DeterministicSummarizer
from iris.adapters.memory import InMemoryArtifactStore
from iris.adapters.postgres.stream import PgStreamSink
from iris.core.loop import DriveDeps, ModelConfig, TokenThresholdPolicy, drive
from iris.core.types import ExecBudget, SessionBusy, TurnDone, UserMessage

if TYPE_CHECKING:
    from collections.abc import Callable
    from multiprocessing.queues import Queue
    from multiprocessing.synchronize import Event

    from iris.adapters.postgres.stream import PgConnection
    from iris.core.loop import CompactionPolicy

_POLL_EVENTS = 10_000


def _config(dsn: str, schema: str, scenario: str, sandbox: str) -> harness.RunConfig:
    return harness.RunConfig(
        scenario=scenario,
        sessions=1,
        turns=1,
        concurrency=1,
        backend="pg",
        sandbox=sandbox,
        latency_p50_ms=0,
        latency_p95_ms=0,
        failure_rate=0,
        history=0,
        compaction=False,
        workers="threads",
        processes=1,
        seed=7,
        dsn=dsn,
        schema=schema,
        keep_schema=False,
        skip_invariants=False,
    )


def _rows(dsn: str, schema: str) -> dict[str, int]:
    with psycopg.connect(dsn, options=f"-c search_path={schema}") as conn:
        found: dict[str, int] = {}
        for table in ("journal_records", "stream_events", "idempotency_keys"):
            row = conn.execute(
                sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(table))
            ).fetchone()
            found[table] = cast("int", row[0]) if row is not None else 0
        return found


def _hot_level(dsn: str, callers: int, turns: int, llm_ms: float) -> dict[str, object]:
    """One session, `callers` clients that retry busy with jittered backoff until done."""
    schema = harness._create_schema(dsn)  # noqa: SLF001  # bench-internal helper
    try:
        env = harness.build_env(_config(dsn, schema, "chat", "fake"))
        waits: list[float] = []
        outcomes: list[str] = []
        attempts = [0]
        lock = threading.Lock()

        def caller(index: int) -> None:
            rng = random.Random(index)  # noqa: S311  # jitter only
            for turn in range(turns):
                message = UserMessage(
                    message_id=f"m-{index}-{turn}", text="hello", principal=principal_for(0)
                )
                started = time.perf_counter()
                delay = 0.01
                while True:
                    deps = _deps(env, turn, llm_ms=llm_ms, rng=rng)
                    outcome = drive("hot", message, deps, ExecBudget())
                    with lock:
                        attempts[0] += 1
                    if not isinstance(outcome, SessionBusy):
                        break
                    time.sleep(rng.uniform(0, delay))
                    delay = min(delay * 2, 0.5)
                with lock:
                    waits.append((time.perf_counter() - started) * 1000)
                    outcomes.append(outcome.type)

        threads = [threading.Thread(target=caller, args=(i,)) for i in range(callers)]
        wall = time.perf_counter()
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        wall = time.perf_counter() - wall
        violations = check_run(env.journal, ["hot"], unsafe_tools=frozenset())
        return {
            "callers": callers,
            "wanted_turns": callers * turns,
            "done": outcomes.count("turn.done"),
            "turns_per_s": round(len(outcomes) / wall, 1),
            "attempts_per_turn": round(attempts[0] / len(outcomes), 2),
            "wait_p50_ms": round(statistics.median(waits), 1),
            "wait_p99_ms": round(percentile(waits, 0.99), 1),
            "wait_max_ms": round(max(waits), 1),
            "rows": _rows(dsn, schema),
            "violations": [v.render() for v in violations],
        }
    finally:
        harness._drop_schema(dsn, schema)  # noqa: SLF001  # bench-internal helper


def _deps(  # noqa: PLR0913  # explicit bench knobs
    env: harness.BenchEnv,
    turn: int,
    *,
    rng: random.Random,
    llm_ms: float = 0,
    scenario: str = "chat",
    compact: bool = False,
) -> DriveDeps:
    model = LatencyModelClient(
        model_client(model_script(scenario, turn=turn)),
        LatencyProfile(p50_ms=llm_ms, p95_ms=llm_ms),
        rng,
    )
    return DriveDeps(
        journal=env.journal,
        sandbox=env.sandbox,
        registry=env.registry,
        model=model,
        artifacts=InMemoryArtifactStore(),
        clock=env.clock,
        ids=env.ids,
        system_prompt=SYSTEM_PROMPT,
        model_config=ModelConfig(model="mock/model"),
        compaction_policy=cast("CompactionPolicy", TokenThresholdPolicy(threshold=2000))
        if compact
        else None,
        summarizer=DeterministicSummarizer() if compact else None,
    )


def hot(dsn: str) -> object:
    """Hot session with retrying callers, at two model latencies."""
    return [
        {"llm_ms": llm_ms, **_hot_level(dsn, callers, 64 // callers, llm_ms)}
        for llm_ms in (0.0, 50.0)
        for callers in (1, 8, 16)
    ]


def _poll_worker(
    dsn: str, schema: str, seconds: float, start: Event, results: Queue[tuple[int, int, float]]
) -> None:
    def connect() -> PgConnection:
        return psycopg.connect(dsn, options=f"-c search_path={schema}")

    sink = PgStreamSink(connect)
    sink.read("poll", 0)
    totals = [0, 0]
    lock = threading.Lock()
    start.wait()
    cpu = time.process_time()
    deadline = time.perf_counter() + seconds

    def poll() -> None:
        rng = random.Random()  # noqa: S311  # read offsets only
        while time.perf_counter() < deadline:
            page = sink.read("poll", rng.randrange(1000))
            with lock:
                totals[0] += 1
                totals[1] += len(page.events)

    threads = [threading.Thread(target=poll) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    results.put((totals[0], totals[1], time.process_time() - cpu))


def _cpu_meter(container: str) -> Callable[[], dict[str, float]]:
    """Sample host and Postgres-container CPU; the returned call gives busy cores."""

    def read() -> tuple[float, float, float]:
        stat = Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0].split()[1:]
        ticks = [float(v) for v in stat]
        output = subprocess.run(  # noqa: S603  # fixed argv
            ["docker", "exec", container, "cat", "/sys/fs/cgroup/cpu.stat"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout
        usage = float(output.split()[1]) / 1e6
        return sum(ticks[:8]) - ticks[3] - ticks[4], usage, time.perf_counter()

    busy, usage, wall = read()

    def stop() -> dict[str, float]:
        busy2, usage2, wall2 = read()
        return {
            "host_busy_cores": round((busy2 - busy) / 100 / (wall2 - wall), 1),
            "pg_cores": round((usage2 - usage) / (wall2 - wall), 1),
        }

    return stop


def pollers(dsn: str, container: str) -> object:
    """Aggregate outbox reads/s for 1..16 reader processes of 8 threads each."""
    schema = harness._create_schema(dsn)  # noqa: SLF001  # bench-internal helper
    try:
        with psycopg.connect(dsn, options=f"-c search_path={schema}") as conn:
            payload = json.dumps({"type": "text.delta", "v": 1, "generation_id": "g", "delta": "x"})
            conn.execute(
                'INSERT INTO stream_events (stream_id, "offset", payload, created_at)'
                " SELECT 'poll', n, %s::jsonb, now() FROM generate_series(0, %s) AS n",
                (payload, _POLL_EVENTS - 1),
            )
        context = multiprocessing.get_context("spawn")
        levels: list[dict[str, object]] = []
        for processes in (1, 2, 4, 8, 16):
            start = context.Event()
            results = cast("Queue[tuple[int, int, float]]", context.Queue())
            children = [
                context.Process(target=_poll_worker, args=(dsn, schema, 8.0, start, results))
                for _ in range(processes)
            ]
            for child in children:
                child.start()
            time.sleep(3)
            stop = _cpu_meter(container)
            start.set()
            done = [results.get(timeout=120) for _ in children]
            cpu = stop()
            for child in children:
                child.join(30)
            reads = sum(item[0] for item in done)
            levels.append(
                {
                    "processes": processes,
                    "reads_per_s": round(reads / 8.0, 1),
                    "events_per_read": round(sum(item[1] for item in done) / reads, 1),
                    "client_cores": round(sum(item[2] for item in done) / 8.0, 1),
                    **cpu,
                }
            )
        return levels
    finally:
        harness._drop_schema(dsn, schema)  # noqa: SLF001  # bench-internal helper


def procs(dsn: str, container: str) -> object:
    """Chat turns across process counts: find the first saturating resource."""
    levels: list[dict[str, object]] = []
    for processes, threads in (
        *((p, 1) for p in (8, 16, 32, 64, 128)),
        *((p, 8) for p in (1, 2, 4, 8, 16)),
    ):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run.json"
            stop = _cpu_meter(container)
            run = subprocess.run(  # noqa: S603  # fixed argv
                [
                    sys.executable,
                    "-m",
                    "bench.harness",
                    *("--scenario", "chat", "--sessions", str(max(800, processes * 40))),
                    *("--turns", "2", "--concurrency", str(threads), "--workers", "processes"),
                    *("--processes", str(processes), "--dsn", dsn, "--out", str(out)),
                    "--skip-invariants",
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=600,
            )
            cpu = stop()
            level: dict[str, object] = {"processes": processes, "threads": threads, **cpu}
            if out.exists():
                document = json.loads(out.read_text(encoding="utf-8"))
                level |= {
                    "turns_per_s": document["throughput"]["turns_per_s"],
                    "p50_ms": round(document["latency_ms"]["p50"], 1),
                    "p99_ms": round(document["latency_ms"]["p99"], 1),
                    "peak_connections": document["db"]["peak_connections"],
                    "outcomes": document["outcomes"],
                    "errors": document["errors"],
                }
            else:
                level["failed"] = run.stderr.strip().splitlines()[-1][:300]
            levels.append(level)
    return levels


def growth(dsn: str) -> object:
    """On-disk size (heap, TOAST and indexes) after 1,000 turns of each kind."""
    found: list[dict[str, object]] = []
    for scenario, sessions, turns in (("chat", 100, 10), ("tool", 100, 10), ("approval", 100, 10)):
        schema = harness._create_schema(dsn)  # noqa: SLF001  # bench-internal helper
        try:
            config = harness.RunConfig(
                **{
                    name: getattr(_config(dsn, schema, scenario, "monty"), name)
                    for name in harness.RunConfig.__slots__
                    if name not in {"sessions", "turns", "concurrency"}
                },
                sessions=sessions,
                turns=turns,
                concurrency=8,
            )
            result = harness.run_benchmark(config)
            tables: dict[str, int] = {}
            with psycopg.connect(dsn) as conn:
                for table, size in conn.execute(
                    "SELECT c.relname, pg_total_relation_size(c.oid) FROM pg_class c"
                    " JOIN pg_namespace n ON n.oid = c.relnamespace"
                    " WHERE n.nspname = %s AND c.relkind = 'r'",
                    (schema,),
                ).fetchall():
                    tables[cast("str", table)] = cast("int", size)
            found.append(
                {
                    "scenario": scenario,
                    "turns": sessions * turns,
                    "total_bytes": sum(tables.values()),
                    "tables": tables,
                    "rows": _rows(dsn, schema),
                    "payload_bytes_per_turn": cast("dict[str, object]", result["db"])[
                        "bytes_per_completed_turn"
                    ],
                    "invariants": result["invariants"],
                }
            )
        finally:
            harness._drop_schema(dsn, schema)  # noqa: SLF001  # bench-internal helper
    return found


def long(dsn: str) -> object:
    """One session grown turn by turn under the Lambda default compaction."""
    found: list[dict[str, object]] = []
    for scenario, total in (("chat", 2000), ("tool", 600)):
        schema = harness._create_schema(dsn)  # noqa: SLF001  # bench-internal helper
        try:
            env = harness.build_env(_config(dsn, schema, scenario, "monty"))
            rng = random.Random(7)  # noqa: S311  # deterministic latency seam
            window = total // 5
            windows: list[dict[str, object]] = []
            walls: list[float] = []
            previous = 0
            with psycopg.connect(dsn, options=f"-c search_path={schema}") as conn:
                conn.autocommit = True
                for turn in range(total):
                    message = UserMessage(
                        message_id=str(uuid.uuid4()),
                        text=f"turn {turn}: " + "please check the order status. " * 6,
                        principal=principal_for(0),
                    )
                    deps = _deps(env, turn, rng=rng, scenario=scenario, compact=True)
                    started = time.perf_counter()
                    outcome = drive("long", message, deps, ExecBudget())
                    walls.append((time.perf_counter() - started) * 1000)
                    if not isinstance(outcome, TurnDone):
                        msg = f"turn {turn}: {outcome}"
                        raise TypeError(msg)
                    if (turn + 1) % window:
                        continue
                    row = conn.execute(
                        "SELECT (SELECT sum(pg_column_size(payload)) FROM journal_records)"
                        " + (SELECT sum(pg_column_size(payload)) FROM stream_events),"
                        " count(*), max(pg_column_size(payload)),"
                        " max(octet_length(payload::text))"
                        " FROM journal_records WHERE payload->>'type' = 'compaction'"
                    ).fetchone()
                    if row is None:
                        msg = "size query returned nothing"
                        raise TypeError(msg)
                    stored = int(cast("int", row[0]))
                    windows.append(
                        {
                            "turns": turn + 1,
                            "p50_ms": round(statistics.median(walls[-window:]), 1),
                            "p95_ms": round(percentile(walls[-window:], 0.95), 1),
                            "bytes_per_turn": round((stored - previous) / window),
                            "compactions": row[1],
                            "anchor_stored_bytes_max": row[2],
                            "anchor_json_bytes_max": row[3],
                        }
                    )
                    previous = stored
            found.append(
                {
                    "scenario": scenario,
                    "windows": windows,
                    "violations": [
                        v.render()
                        for v in check_run(env.journal, ["long"], unsafe_tools=frozenset())
                    ],
                }
            )
        finally:
            harness._drop_schema(dsn, schema)  # noqa: SLF001  # bench-internal helper
    return found


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(prog="bench.extra", description=__doc__)
    parser.add_argument("mode", choices=["hot", "pollers", "procs", "growth", "long"])
    parser.add_argument("--dsn", required=True)
    parser.add_argument("--container", default="iris-scale3")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    mode, dsn, container = (cast("str", v) for v in (args.mode, args.dsn, args.container))
    simple = {"hot": hot, "growth": growth, "long": long}
    with_container = {"pollers": pollers, "procs": procs}
    result = simple[mode](dsn) if mode in simple else with_container[mode](dsn, container)
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    Path(cast("str", args.out)).write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
