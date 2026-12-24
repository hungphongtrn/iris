"""Benchmark harness: drive() at scale against Postgres/Monty with metrics.

Usage::

    uv run python -m bench.harness --scenario chat --sessions 100 --turns 3 \
        --concurrency 8 --backend pg --sandbox monty --llm-latency-ms 0,0 \
        --out bench/results/chat.json

Runs N sessions x M turns through drive() on C worker threads (or processes),
collects per-drive latency/CPU/DB/sandbox metrics, checks post-run invariants and
writes one JSON result file. No network access to any model provider is made:
the model is always a scripted MockModelClient.
"""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing
import os
import platform
import random
import resource
import sys
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

import psycopg
from psycopg import sql

from bench.invariants import check_run
from bench.runtime import (
    CountingConnectionFactory,
    DriveSample,
    LatencyModelClient,
    LatencyProfile,
    RealClock,
    ThreadSafeIdGen,
    ThreadStats,
    TimingSandbox,
    summarize,
)
from bench.scenarios import (
    SCENARIOS,
    SYSTEM_PROMPT,
    build_registry,
    model_client,
    model_script,
    principal_for,
    seed_history,
)
from iris.adapters.memory import FakeSandbox, InMemoryArtifactStore, InMemoryJournal
from iris.adapters.monty.sandbox import MontySandbox
from iris.adapters.postgres.journal import PgJournal
from iris.adapters.postgres.schema import migrate
from iris.core.loop import DriveDeps, ModelConfig, drive
from iris.core.types import (
    ApprovalDecision,
    ExecBudget,
    Input,
    Outcome,
    Principal,
    SessionBusy,
    TurnParked,
    UserMessage,
)

if TYPE_CHECKING:
    from iris.adapters.memory.registry import InMemoryToolRegistry
    from iris.core.protocols import Journal, Sandbox

DEFAULT_DSN = os.environ.get("IRIS_PG_DSN", "postgresql://iris:iris@localhost:55432/iris")
"""Postgres DSN (same default as the test suite)."""

DEFAULT_LATENCY = "0,0"
"""Default injected LLM latency (p50,p95 milliseconds)."""

MB_PER_KB = 1.0 / 1024.0
"""ru_maxrss is KiB on Linux; convert to MiB."""

QUEUE_TIMEOUT_S = 120.0
"""How long the parent waits for a worker process result."""

PROCESS_JOIN_TIMEOUT_S = 600.0
"""How long the parent waits for a worker process to exit."""


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Everything one benchmark run needs (picklable for process workers)."""

    scenario: str
    sessions: int
    turns: int
    concurrency: int
    backend: str
    sandbox: str
    latency_p50_ms: float
    latency_p95_ms: float
    failure_rate: float
    history: int
    compaction: bool
    workers: str
    processes: int
    seed: int
    dsn: str
    schema: str
    keep_schema: bool
    skip_invariants: bool

    def latency(self) -> LatencyProfile:
        """Return the injected latency profile.

        Returns:
            LatencyProfile for this run.
        """
        return LatencyProfile(
            p50_ms=self.latency_p50_ms,
            p95_ms=self.latency_p95_ms,
            failure_rate=self.failure_rate,
            seed=self.seed,
        )


@dataclass(slots=True)
class BenchEnv:
    """Shared, thread-safe adapters for one benchmark run."""

    config: RunConfig
    journal: Journal
    sandbox: Sandbox
    registry: InMemoryToolRegistry
    clock: RealClock
    ids: ThreadSafeIdGen
    stats: ThreadStats


class ResultQueue(Protocol):
    """Minimal typed view of the multiprocessing queue used by process workers."""

    def put(self, item: dict[str, object]) -> None:
        """Enqueue one worker payload."""
        ...

    def get(self, timeout: float | None = None) -> dict[str, object]:
        """Dequeue one worker payload."""
        ...


# --------------------------------------------------------------------------- CLI


def _parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(prog="bench.harness", description=__doc__)
    parser.add_argument("--scenario", required=True, choices=sorted(SCENARIOS))
    parser.add_argument("--sessions", type=int, default=10)
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--backend", choices=["pg", "memory"], default="pg")
    parser.add_argument("--sandbox", choices=["monty", "fake"], default="monty")
    parser.add_argument("--llm-latency-ms", default=DEFAULT_LATENCY)
    parser.add_argument("--llm-failure-rate", type=float, default=0.0)
    parser.add_argument("--history", type=int, default=1000)
    parser.add_argument("--compaction", action="store_true")
    parser.add_argument("--workers", choices=["threads", "processes"], default="threads")
    parser.add_argument("--processes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--dsn", default=DEFAULT_DSN)
    parser.add_argument("--out", default="")
    parser.add_argument("--keep-schema", action="store_true")
    parser.add_argument("--skip-invariants", action="store_true")
    return parser


def _parse_latency(raw: str) -> tuple[float, float]:
    """Parse a "p50,p95" millisecond pair.

    Args:
        raw: CLI value.

    Returns:
        (p50, p95) floats.

    Raises:
        ValueError: Malformed or negative values.
    """
    parts = raw.split(",")
    if len(parts) != 2:  # noqa: PLR2004  # exactly two percentiles
        msg = f"expected P50,P95, got {raw!r}"
        raise ValueError(msg)
    try:
        p50, p95 = (float(part) for part in parts)
    except ValueError as exc:
        msg = f"expected numeric P50,P95, got {raw!r}"
        raise ValueError(msg) from exc
    if min(p50, p95) < 0:
        msg = "latencies must be non-negative"
        raise ValueError(msg)
    return p50, p95


def _config_from_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> RunConfig:
    """Validate CLI arguments into a RunConfig."""
    try:
        p50, p95 = _parse_latency(cast("str", args.llm_latency_ms))
    except ValueError as exc:
        parser.error(str(exc))
    sessions = cast("int", args.sessions)
    turns = cast("int", args.turns)
    concurrency = cast("int", args.concurrency)
    if sessions < 1 or turns < 1 or concurrency < 1:
        parser.error("--sessions, --turns and --concurrency must be positive")
    return RunConfig(
        scenario=cast("str", args.scenario),
        sessions=sessions,
        turns=turns,
        concurrency=concurrency,
        backend=cast("str", args.backend),
        sandbox=cast("str", args.sandbox),
        latency_p50_ms=p50,
        latency_p95_ms=p95,
        failure_rate=cast("float", args.llm_failure_rate),
        history=cast("int", args.history),
        compaction=cast("bool", args.compaction),
        workers=cast("str", args.workers),
        processes=cast("int", args.processes),
        seed=cast("int", args.seed),
        dsn=cast("str", args.dsn),
        schema="",
        keep_schema=cast("bool", args.keep_schema),
        skip_invariants=cast("bool", args.skip_invariants),
    )


# --------------------------------------------------------------------------- setup


def _create_schema(dsn: str) -> str:
    """Create and migrate a throwaway schema for one run.

    Args:
        dsn: Postgres DSN.

    Returns:
        Schema name.
    """
    schema = f"iris_bench_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(dsn) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    with psycopg.connect(dsn, options=f"-c search_path={schema}") as conn:
        migrate(conn)
    return schema


def _drop_schema(dsn: str, schema: str) -> None:
    """Drop a run's schema (best effort).

    Args:
        dsn: Postgres DSN.
        schema: Schema to drop.
    """
    with psycopg.connect(dsn) as admin:
        admin.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))


def build_env(config: RunConfig) -> BenchEnv:
    """Build the shared adapters for one run.

    Args:
        config: Run configuration.

    Returns:
        BenchEnv with a real Postgres or in-memory journal.
    """
    registry = build_registry()
    sandbox: Sandbox = MontySandbox() if config.sandbox == "monty" else FakeSandbox()
    clock = RealClock()
    ids = ThreadSafeIdGen()
    stats = ThreadStats()
    journal: Journal
    if config.backend == "pg":
        factory = CountingConnectionFactory(config.dsn, config.schema, stats)
        journal = PgJournal(factory, clock=clock.now)
    else:
        journal = InMemoryJournal(clock=clock.now)
    return BenchEnv(
        config=config,
        journal=journal,
        sandbox=sandbox,
        registry=registry,
        clock=clock,
        ids=ids,
        stats=stats,
    )


# --------------------------------------------------------------------------- one drive


def run_drive(
    env: BenchEnv,
    *,
    session_id: str,
    turn: int,
    input_value: Input,
    resumed: bool = False,
) -> DriveSample:
    """Invoke drive() once with instrumented adapters and collect a sample.

    Args:
        env: Shared adapters.
        session_id: Session to drive.
        turn: Logical turn index (for distinct model scripts/seeds).
        input_value: Tagged Input union member.
        resumed: True when resuming an approval park.

    Returns:
        Per-drive metrics.
    """
    sandbox_times: list[float] = []
    stats = env.stats.current()
    queries_before, rows_before, txn_before = stats.snapshot()
    script = model_script(
        env.config.scenario,
        turn=turn,
        resumed=resumed,
        fake_sandbox=env.config.sandbox == "fake",
    )
    rng_seed = f"{env.config.seed}:{session_id}:{turn}:{resumed}"
    model = LatencyModelClient(
        model_client(script),
        env.config.latency(),
        random.Random(rng_seed),  # noqa: S311  # deterministic latency jitter, not security
    )
    deps = DriveDeps(
        journal=env.journal,
        sandbox=TimingSandbox(env.sandbox, sandbox_times),
        registry=env.registry,
        model=model,
        artifacts=InMemoryArtifactStore(),
        clock=env.clock,
        ids=env.ids,
        system_prompt=SYSTEM_PROMPT,
        model_config=ModelConfig(model="mock/model"),
        approval_ttl_s=3600.0,
    )
    wall_start = time.perf_counter()
    thread_start = time.thread_time()
    process_start = time.process_time()
    outcome: Outcome | None = None
    error: str | None = None
    try:
        outcome = drive(session_id, input_value, deps, ExecBudget())
    except Exception as exc:  # noqa: BLE001  # a crashed drive is a measured failure, not a bench crash
        error = type(exc).__name__
    wall_ms = (time.perf_counter() - wall_start) * 1000.0
    thread_ms = (time.thread_time() - thread_start) * 1000.0
    process_ms = (time.process_time() - process_start) * 1000.0
    queries_after, rows_after, txn_after = stats.snapshot()
    parked_call_id = None
    busy_reason = None
    if isinstance(outcome, TurnParked):
        parked_call_id = outcome.call_id
    if isinstance(outcome, SessionBusy):
        busy_reason = outcome.reason
    return DriveSample(
        session_id=session_id,
        turn=turn,
        wall_ms=wall_ms,
        thread_cpu_ms=thread_ms,
        process_cpu_ms=process_ms,
        db_queries=queries_after - queries_before,
        db_rows=rows_after - rows_before,
        db_txn_ms=txn_after - txn_before,
        sandbox_ms=sum(sandbox_times),
        outcome=outcome.type if outcome is not None else "exception",
        parked_call_id=parked_call_id,
        busy_reason=busy_reason,
        error=error,
    )


# --------------------------------------------------------------------------- workers


@dataclass(slots=True)
class Collector:
    """Thread-safe accumulator of drive samples."""

    samples: list[DriveSample] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, sample: DriveSample) -> None:
        """Append one sample under the lock.

        Args:
            sample: Per-drive metrics.
        """
        with self.lock:
            self.samples.append(sample)


def _drive_turn(
    env: BenchEnv,
    session_id: str,
    principal: Principal,
    turn: int,
    collector: Collector,
) -> None:
    """Drive one logical turn, including the approval round-trip when it parks."""
    message = UserMessage(principal=principal, text=f"turn {turn}")
    sample = run_drive(env, session_id=session_id, turn=turn, input_value=message)
    collector.add(sample)
    if env.config.scenario != "approval" or sample.parked_call_id is None:
        return
    decision = ApprovalDecision(
        call_id=sample.parked_call_id,
        approved=True,
        approver=principal,
        reason="bench approval",
    )
    resumed = run_drive(env, session_id=session_id, turn=turn, input_value=decision, resumed=True)
    collector.add(resumed)


def _session_task(env: BenchEnv, index: int, collector: Collector) -> None:
    """Run all turns of one session sequentially."""
    session_id = f"bench-{index}"
    principal = principal_for(index)
    for turn in range(env.config.turns):
        _drive_turn(env, session_id, principal, turn, collector)


def _run_hot(env: BenchEnv, collector: Collector) -> None:
    """Hammer ONE session with concurrency workers (sessions*turns attempts total)."""
    attempts = env.config.sessions * env.config.turns
    counter = itertools.count()
    counter_lock = threading.Lock()

    def hammer() -> None:
        while True:
            with counter_lock:
                index = next(counter)
            if index >= attempts:
                return
            _drive_turn(env, "hot-session", principal_for(0), index, collector)

    threads = [threading.Thread(target=hammer) for _ in range(env.config.concurrency)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def _run_workers(env: BenchEnv, session_indices: list[int]) -> list[DriveSample]:
    """Run a set of sessions on a worker pool and return every drive sample."""
    collector = Collector()
    if env.config.scenario == "hot_session":
        _run_hot(env, collector)
        return collector.samples
    with ThreadPoolExecutor(max_workers=env.config.concurrency) as pool:
        futures = [pool.submit(_session_task, env, index, collector) for index in session_indices]
        for future in futures:
            future.result()
    return collector.samples


def _process_entry(
    config: RunConfig,
    worker_index: int,
    workers: int,
    result_queue: ResultQueue,
) -> None:
    """Child-process entry point: run this worker's slice and report metrics."""
    try:
        env = build_env(config)
        indices = list(range(worker_index, config.sessions, workers))
        samples = _run_workers(env, indices)
        payload: dict[str, object] = {
            "samples": samples,
            "peak_connections": env.stats.peak_connections,
            "rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "children_rss_kb": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        }
        result_queue.put(payload)
    except Exception as exc:  # noqa: BLE001  # report any child failure to the parent
        result_queue.put({"error": f"{type(exc).__name__}: {exc}"})


def _run_processes(config: RunConfig) -> tuple[list[DriveSample], int, float]:
    """Run the benchmark in forked worker processes.

    Args:
        config: Run configuration (Postgres backend only).

    Returns:
        (samples, summed peak connections, max child RSS MiB).

    Raises:
        RuntimeError: A child reported an error.
    """
    context = multiprocessing.get_context("fork")
    result_queue = cast("ResultQueue", context.Queue())
    processes = [
        context.Process(
            target=_process_entry,
            args=(config, index, config.processes, result_queue),
        )
        for index in range(config.processes)
    ]
    for process in processes:
        process.start()
    payloads = [result_queue.get(timeout=QUEUE_TIMEOUT_S) for _ in processes]
    for process in processes:
        process.join(PROCESS_JOIN_TIMEOUT_S)
    samples: list[DriveSample] = []
    peak = 0
    child_rss_mb = 0.0
    for payload in payloads:
        error = payload.get("error")
        if error is not None:
            raise RuntimeError(cast("str", error))
        samples.extend(cast("list[DriveSample]", payload["samples"]))
        peak += cast("int", payload["peak_connections"])
        child_rss_mb = max(child_rss_mb, cast("int", payload["rss_kb"]) * MB_PER_KB)
    return samples, peak, child_rss_mb


# --------------------------------------------------------------------------- DB stats


def _pg_snapshot(dsn: str) -> dict[str, int]:
    """Read cumulative DB counters used for before/after deltas."""
    with psycopg.connect(dsn) as conn:
        database = conn.execute(
            "SELECT xact_commit, xact_rollback, tup_inserted, blks_read, temp_bytes,"
            " deadlocks, conflicts FROM pg_stat_database WHERE datname = current_database()"
        ).fetchone()
        wal = conn.execute("SELECT wal_records, wal_bytes FROM pg_stat_wal").fetchone()
        activity = conn.execute(
            "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database()"
        ).fetchone()
    names = (
        "xact_commit",
        "xact_rollback",
        "tup_inserted",
        "blks_read",
        "temp_bytes",
        "deadlocks",
        "conflicts",
    )
    snapshot: dict[str, int] = dict(zip(names, cast("tuple[int, ...]", database), strict=False))
    if wal is not None:
        snapshot["wal_records"] = int(cast("tuple[int, int]", wal)[0])
        snapshot["wal_bytes"] = int(cast("tuple[int, int]", wal)[1])
    if activity is not None:
        snapshot["connections"] = int(cast("tuple[int]", activity)[0])
    return snapshot


def _delta(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    """Return after-before for every key of `after`."""
    return {key: after[key] - before.get(key, 0) for key in after}


def _pg_metadata(dsn: str) -> dict[str, object]:
    """Collect Postgres version and relevant settings."""
    settings = (
        "max_connections",
        "shared_buffers",
        "work_mem",
        "effective_cache_size",
        "wal_level",
        "synchronous_commit",
        "max_wal_size",
        "random_page_cost",
        "fsync",
        "max_worker_processes",
    )
    with psycopg.connect(dsn) as conn:
        version = conn.execute("SHOW server_version").fetchone()
        values: dict[str, object] = {}
        for name in settings:
            row = conn.execute(
                "SELECT setting, unit FROM pg_settings WHERE name = %s", (name,)
            ).fetchone()
            if row is not None:
                setting, unit = cast("tuple[str, str | None]", row)
                values[name] = setting if unit is None else f"{setting}{unit}"
    return {
        "version": cast("tuple[str]", version)[0] if version is not None else "unknown",
        "settings": values,
    }


def _pg_stored_bytes(dsn: str, schema: str, session_ids: list[str]) -> int:
    """Sum stored journal + outbox payload bytes for the run's sessions."""
    with psycopg.connect(dsn, options=f"-c search_path={schema}") as conn:
        journal = conn.execute(
            "SELECT coalesce(sum(pg_column_size(payload)), 0) FROM journal_records"
            " WHERE session_id = ANY(%s)",
            (session_ids,),
        ).fetchone()
        stream = conn.execute(
            "SELECT coalesce(sum(pg_column_size(payload)), 0) FROM stream_events"
            " WHERE stream_id = ANY(%s)",
            (session_ids,),
        ).fetchone()
    return int(cast("tuple[int]", journal)[0]) + int(cast("tuple[int]", stream)[0])


def _stored_bytes(journal: Journal, session_ids: list[str]) -> int:
    """Estimate stored bytes from record/event JSON when no SQL accessor is available."""
    total = 0
    for session_id in session_ids:
        for record in journal.read(session_id).records:
            total += len(record.model_dump_json().encode("utf-8"))
        offset = 0
        for _ in range(10_000):
            page = journal.read_stream(session_id, offset, 1_000_000)
            for event in page.events:
                total += len(event.model_dump_json().encode("utf-8"))
            if page.up_to_date or page.next_offset <= offset:
                break
            offset = page.next_offset
    return total


# --------------------------------------------------------------------------- metadata


def _git_sha() -> str:
    """Read HEAD from .git without spawning a subprocess."""
    root = Path.cwd()
    for directory in (root, *root.parents):
        git = directory / ".git"
        if not git.exists():
            continue
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref: "):
            ref = head.removeprefix("ref: ")
            ref_file = git / ref
            if ref_file.exists():
                return ref_file.read_text(encoding="utf-8").strip()
            packed = git / "packed-refs"
            if packed.exists():
                for line in packed.read_text(encoding="utf-8").splitlines():
                    if line.endswith(f" {ref}"):
                        return line.split()[0]
            return head
        return head
    return "unknown"


def _cpu_model() -> str:
    """Read the CPU model name from /proc/cpuinfo."""
    path = Path("/proc/cpuinfo")
    if not path.exists():
        return platform.processor() or "unknown"
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return "unknown"


def _ram_gb() -> float:
    """Read total RAM from /proc/meminfo."""
    path = Path("/proc/meminfo")
    if not path.exists():
        return 0.0
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) / (1024 * 1024)
    return 0.0


def _hardware_meta() -> dict[str, object]:
    """Collect machine metadata for the result file."""
    return {
        "cpu_model": _cpu_model(),
        "cores": os.cpu_count() or 0,
        "ram_gb": round(_ram_gb(), 1),
        "platform": platform.platform(),
        "python": platform.python_version(),
    }


# --------------------------------------------------------------------------- run


def _seed_long_history(env: BenchEnv, session_ids: list[str]) -> None:
    """Seed every session with configured history for the long_history scenario."""
    for index, session_id in enumerate(session_ids):
        seed_history(
            env.journal,
            session_id,
            env.config.history,
            clock=env.clock,
            registry=env.registry,
            ids=env.ids,
            principal=principal_for(index),
            compaction=env.config.compaction,
        )


def _measure_stored_bytes(config: RunConfig, env: BenchEnv, session_ids: list[str]) -> int:
    """Stored journal + outbox payload bytes for the run's sessions."""
    if config.backend == "pg":
        return _pg_stored_bytes(config.dsn, config.schema, session_ids)
    return _stored_bytes(env.journal, session_ids)


def _measure_rehydration(env: BenchEnv, session_ids: list[str]) -> list[float]:
    """Time read_from_latest_compaction for every seeded session."""
    samples: list[float] = []
    for session_id in session_ids:
        started = time.perf_counter()
        env.journal.read_from_latest_compaction(session_id)
        samples.append((time.perf_counter() - started) * 1000.0)
    return samples


def run_benchmark(config: RunConfig) -> dict[str, object]:
    """Execute one benchmark run and return its result document.

    Args:
        config: Fully validated run configuration (schema created by the caller).

    Returns:
        JSON-serialisable result with metrics, metadata and invariant results.
    """
    env = build_env(config)
    session_ids = (
        ["hot-session"]
        if config.scenario == "hot_session"
        else [f"bench-{index}" for index in range(config.sessions)]
    )
    if config.scenario == "long_history":
        _seed_long_history(env, session_ids)
    rehydrate_ms = (
        _measure_rehydration(env, session_ids) if config.scenario == "long_history" else []
    )
    bytes_before = _measure_stored_bytes(config, env, session_ids)
    pg_before = _pg_snapshot(config.dsn) if config.backend == "pg" else {}
    started_at = datetime.now(UTC)
    wall_start = time.perf_counter()
    child_rss_mb = 0.0
    child_peak = 0
    if config.workers == "processes":
        samples, child_peak, child_rss_mb = _run_processes(config)
    else:
        samples = _run_workers(env, list(range(config.sessions)))
    wall_s = time.perf_counter() - wall_start
    pg_after = _pg_snapshot(config.dsn) if config.backend == "pg" else {}
    peak_connections = env.stats.peak_connections + child_peak
    stored_bytes = max(0, _measure_stored_bytes(config, env, session_ids) - bytes_before)
    violations = (
        []
        if config.skip_invariants
        else check_run(
            env.journal,
            session_ids,
            unsafe_tools=SCENARIOS[config.scenario].unsafe_tools,
        )
    )
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * MB_PER_KB
    return _build_result(
        config=config,
        samples=samples,
        wall_s=wall_s,
        peak_connections=peak_connections,
        rss_mb=max(rss_mb, child_rss_mb),
        child_rss_mb=child_rss_mb,
        rehydrate_ms=rehydrate_ms,
        stored_bytes=stored_bytes,
        violations=[violation.render() for violation in violations],
        pg_before=pg_before,
        pg_after=pg_after,
        started_at=started_at,
    )


def _build_result(  # noqa: PLR0913  # one result document aggregates every measured dimension
    *,
    config: RunConfig,
    samples: list[DriveSample],
    wall_s: float,
    peak_connections: int,
    rss_mb: float,
    child_rss_mb: float,
    rehydrate_ms: list[float],
    stored_bytes: int,
    violations: list[str],
    pg_before: dict[str, int],
    pg_after: dict[str, int],
    started_at: datetime,
) -> dict[str, object]:
    """Aggregate raw drive samples into the result document."""
    drives = len(samples)
    outcomes = Counter(sample.outcome for sample in samples)
    busy = [sample for sample in samples if sample.outcome == "session.busy"]
    busy_reasons = Counter(sample.busy_reason or "" for sample in busy)
    conflicts = sum(
        count for reason, count in busy_reasons.items() if reason.startswith("conflict:")
    )
    errors = Counter(sample.error for sample in samples if sample.error is not None)
    done = outcomes.get("turn.done", 0)
    total_rows = sum(sample.db_rows for sample in samples)
    meta = {
        "scenario": config.scenario,
        "sessions": config.sessions,
        "turns": config.turns,
        "concurrency": config.concurrency,
        "backend": config.backend,
        "sandbox": config.sandbox,
        "llm_latency_ms": [config.latency_p50_ms, config.latency_p95_ms],
        "llm_failure_rate": config.failure_rate,
        "history": config.history if config.scenario == "long_history" else None,
        "compaction": config.compaction if config.scenario == "long_history" else None,
        "workers": config.workers,
        "processes": config.processes if config.workers == "processes" else None,
        "seed": config.seed,
        "started_at": started_at.isoformat(),
        "duration_s": round(wall_s, 3),
        "drives": drives,
        "git_sha": _git_sha(),
        **_hardware_meta(),
    }
    if config.backend == "pg":
        meta["postgres"] = _pg_metadata(config.dsn)
    return {
        "meta": meta,
        "latency_ms": summarize([sample.wall_ms for sample in samples]),
        "thread_cpu_ms": summarize([sample.thread_cpu_ms for sample in samples]),
        "process_cpu_ms": summarize([sample.process_cpu_ms for sample in samples]),
        "sandbox_ms": summarize([sample.sandbox_ms for sample in samples if sample.sandbox_ms > 0]),
        "db": {
            "queries": summarize([float(sample.db_queries) for sample in samples]),
            "rows": summarize([float(sample.db_rows) for sample in samples]),
            "txn_ms": summarize([sample.db_txn_ms for sample in samples]),
            "rows_per_drive": round(total_rows / drives, 2) if drives else 0.0,
            "bytes_per_drive": round(stored_bytes / drives, 2) if drives else 0.0,
            "bytes_per_completed_turn": round(stored_bytes / done, 2) if done else 0.0,
            "stored_bytes": stored_bytes,
            "peak_connections": peak_connections,
            "delta": _delta(pg_before, pg_after) if pg_before else {},
        },
        "throughput": {
            "drives_per_s": round(drives / wall_s, 2) if wall_s > 0 else 0.0,
            "turns_per_s": round(done / wall_s, 2) if wall_s > 0 else 0.0,
        },
        "outcomes": dict(outcomes),
        "session_busy": {
            "count": len(busy),
            "rate": round(len(busy) / drives, 4) if drives else 0.0,
            "conflict_rate": round(conflicts / drives, 4) if drives else 0.0,
            "reasons": dict(busy_reasons),
        },
        "errors": dict(errors),
        "rehydrate_ms": summarize(rehydrate_ms),
        "rss_peak_mb": round(rss_mb, 1),
        "child_rss_peak_mb": round(child_rss_mb, 1),
        "invariants": {"ok": not violations, "violations": violations},
    }


def _default_out(config: RunConfig) -> Path:
    """Default result path for a run."""
    name = (
        f"{config.scenario}-s{config.sessions}-t{config.turns}-c{config.concurrency}"
        f"-{config.backend}-{config.sandbox}-llm{int(config.latency_p50_ms)}.json"
    )
    return Path("bench/results") / name


def _write_result(path: Path, result: dict[str, object]) -> None:
    """Write the result document as sorted, indented JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        0 when invariants hold, 1 otherwise.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    config = _config_from_args(args, parser)
    if config.workers == "processes" and config.backend == "memory":
        parser.error("process workers require --backend pg")
    schema = ""
    if config.backend == "pg":
        schema = _create_schema(config.dsn)
        config = replace(config, schema=schema)
    try:
        result = run_benchmark(config)
    finally:
        if config.backend == "pg" and not config.keep_schema:
            _drop_schema(config.dsn, schema)
    out = Path(cast("str", args.out)) if cast("str", args.out) else _default_out(config)
    _write_result(out, result)
    sys.stdout.write(f"wrote {out}\n")
    invariants = cast("dict[str, object]", result["invariants"])
    return 0 if invariants["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
