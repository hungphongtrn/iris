"""Chaos soak runner for the iris Lambda adapter.

Models Lambda's invocation semantics at multi-process scale. K warm worker
processes ("containers") each build one Runtime with
iris.adapters.lambda_.runtime.build_runtime against a dedicated throwaway
Postgres schema, and a shared parent-side event queue delivers work to them with
the failure modes a real serverless platform has:

  * at-least-once delivery: events are randomly redelivered, sometimes
    concurrently to two workers;
  * random worker SIGKILL (os.kill -9) at random moments, with the in-flight
    event redelivered afterwards (the dead worker's lease stays until TTL);
  * duplicate wake events, early wakes (before wake_at) and late wakes;
  * approvals racing user messages (supersede), duplicate approvals;
  * small Lambda deadlines (context.get_remaining_time_in_millis());
  * infrastructure faults on an ISOLATED throwaway Postgres container:
    restart, docker pause/unpause (network stall) and max_connections
    exhaustion.

Retry policy: a delivery answered with 409 (session busy) or 503 (storage
unavailable) is requeued with capped exponential backoff, exactly like a
platform would retry the event.

The runner never talks to a real model provider: the worker Runtime is the SAP
demo agent with its scripted mock OpenRouter transport. It is importable and
gated: importing does nothing, and a soak only runs through the CLI (or an
explicit ChaosRunner call from a test).

Usage::

    uv run python -m tests.attack.round2.chaos.scripts.chaos \
        --workers 6 --sessions 24 --seconds 300 --faults \
        --pg-container iris-chaos-pg --manage-pg --out /tmp/chaos.json
"""

from __future__ import annotations

import argparse
import contextlib
import json
import multiprocessing
import os
import random
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import quote

import psycopg
from psycopg import sql

from bench.invariants import check_run
from examples.sap_agent.backend import ensure_schema, seed_demo_orders
from iris.adapters.lambda_.handler import handler
from iris.adapters.lambda_.runtime import Runtime, build_runtime
from iris.adapters.memory.model import MockModelClient, chat_response
from iris.adapters.postgres.journal import PgJournal
from iris.adapters.postgres.schema import migrate
from iris.core.types import (
    ApprovalDecided,
    JournalRecord,
    StepStarted,
    ToolParked,
    TurnDoneRecord,
    TurnFailedRecord,
    TurnParkedRecord,
    TurnPaused,
    UserMessageRecord,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from multiprocessing.connection import Connection
    from multiprocessing.process import BaseProcess

    from iris.adapters.postgres.stream import PgConnection
    from iris.core.protocols import ModelClient, ModelResult
    from iris.core.types import ChatRequest

DEFAULT_DSN = os.environ.get("IRIS_PG_DSN", "postgresql://iris:iris@localhost:55432/iris")
"""Postgres DSN for the chaos database (a throwaway schema lives inside it)."""

DEFAULT_CHAOS_DSN = "postgresql://iris:iris@localhost:55433/iris"
"""Default DSN of the isolated chaos container (never the shared iris-postgres)."""

HTTP_OK = 200
HTTP_BAD_REQUEST = 400
HTTP_UNAUTHORIZED = 401
HTTP_FORBIDDEN = 403
HTTP_NOT_FOUND = 404
HTTP_CONFLICT = 409
HTTP_INTERNAL = 500
HTTP_UNAVAILABLE = 503
ESCAPED_STATUS = 599
"""Synthetic status for an exception that escaped handler() (a contract violation)."""

ALLOWED_STATUSES = frozenset(
    {
        HTTP_OK,
        HTTP_BAD_REQUEST,
        HTTP_UNAUTHORIZED,
        HTTP_FORBIDDEN,
        HTTP_NOT_FOUND,
        HTTP_CONFLICT,
        HTTP_UNAVAILABLE,
    }
)
RETRY_STATUSES = frozenset({HTTP_CONFLICT, HTTP_UNAVAILABLE})
CHANGE_TOOL = "sap.change_order"

MAX_ATTEMPTS = 60
"""Deliveries per event before it is counted as lost (a platform would keep retrying)."""

DRAIN_TIMEOUT_S = 40.0
BOOT_TIMEOUT_S = 60.0
SYNC_POLL_S = 0.05
DOCKER_TIMEOUT_S = 120.0
CONTAINER_READY_TIMEOUT_S = 90.0
MS_PER_SECOND = 1000.0
PAUSE_SECONDS = 3.0
MAXCONN_HOLD_S = 6.0
MAX_HELD_CONNECTIONS = 40

APPROVAL_RACE_RATE = 0.2
APPROVAL_DUPLICATE_RATE = 0.2
EARLY_WAKE_RATE = 0.3
LATE_WAKE_RATE = 0.3
WAKE_DUPLICATE_RATE = 0.25
WAKE_AFTER_S = 0.05
DUPLICATE_DELAY_S = 0.02
MAX_WAKES_PER_SESSION = 4
MAX_PARKS_PER_SESSION = 12

ORDERS = ("4711", "4712")
TENANT = "chaos"


def _utc_now() -> datetime:
    """Return the current aware UTC time (journal clock for invariant reads)."""
    return datetime.now(UTC)


def _dsn_with_schema(dsn: str, schema: str) -> str:
    """Return the DSN with a search_path option scoped to the schema."""
    option = quote(f"-c search_path={schema}")
    separator = "&" if "?" in dsn else "?"
    return f"{dsn}{separator}options={option}"


def _principal(actor: str, scopes: list[str]) -> dict[str, object]:
    """Build the JSON principal used by chaos inputs."""
    return {"tenant_id": TENANT, "actor_id": actor, "scopes": scopes}


class _LambdaContext:
    """Minimal Lambda context: only get_remaining_time_in_millis() is provided."""

    def __init__(self, remaining_ms: int) -> None:
        """Store the remaining time handed to one invocation."""
        self._remaining_ms = remaining_ms

    def get_remaining_time_in_millis(self) -> int:
        """Return the remaining milliseconds for this invocation."""
        return self._remaining_ms


class ExhaustionFallbackModel:
    """ModelClient that answers with plain text when the scripted mock runs out.

    The SAP scenario is a finite script per session. Chaos keeps a warm container
    alive across many redeliveries, so an extra turn (chat follow-up, liveness
    probe) can legitimately arrive after the script is exhausted; a real model
    would answer, so the fallback answers with a valid text response instead of
    letting MockOpenRouter's AssertionError escape as an internal error.
    """

    def __init__(self, inner: ModelClient, fallback: ModelClient) -> None:
        """Wrap the inner client, delegating to fallback only on script exhaustion."""
        self._inner = inner
        self._fallback = fallback

    def complete(self, request: ChatRequest) -> ModelResult:
        """Complete one request, falling back to text when the script is exhausted."""
        try:
            return self._inner.complete(request)
        except AssertionError as exc:
            if "script exhausted" not in str(exc):
                raise
            return self._fallback.complete(request)


def _fallback_model() -> ModelClient:
    """Build a repeatable plain-text model used after script exhaustion."""
    return MockModelClient(
        [chat_response(content="The request was processed by the chaos fallback.")],
        repeat_last=True,
    )


def _status_of(response: dict[str, object]) -> int:
    """Extract the effective HTTP-style status from a handler response."""
    proxy_status = response.get("statusCode")
    if isinstance(proxy_status, int):
        return proxy_status
    if response.get("ok") is False:
        status = response.get("status")
        return status if isinstance(status, int) else ESCAPED_STATUS
    return HTTP_OK


def _invoke(runtime: Runtime, task: dict[str, object], index: int) -> dict[str, object]:
    """Invoke handler() for one task and return a small result record."""
    event = cast("dict[str, object]", task["event"])
    remaining_ms = cast("int", task["remaining_ms"])
    started = time.perf_counter()
    try:
        response = handler(event, _LambdaContext(remaining_ms), runtime=runtime)
    except Exception as exc:  # noqa: BLE001  # a handler escape is a contract violation, not a worker crash
        response = {
            "ok": False,
            "status": ESCAPED_STATUS,
            "error": {"code": type(exc).__name__, "message": str(exc)},
        }
    duration_ms = (time.perf_counter() - started) * MS_PER_SECOND
    outcome = response.get("outcome")
    error = response.get("error")
    error_code: object = None
    if isinstance(error, dict):
        error_code = cast("dict[str, object]", error).get("code")
    return {
        "kind": "result",
        "task_id": task["task_id"],
        "logical_id": task["logical_id"],
        "duplicate": task["duplicate"],
        "worker": index,
        "status": _status_of(response),
        "ok": response.get("ok") is True,
        "outcome": outcome if isinstance(outcome, dict) else None,
        "error": error_code,
        "duration_ms": duration_ms,
    }


def worker_main(conn: Connection, env: dict[str, str], index: int) -> None:
    """Entry point of one warm Lambda-container process.

    Builds the runtime once (cold start), then serves tasks sequentially over the
    parent pipe like a warm container serving invocations. A SIGKILL from the
    parent terminates it at an arbitrary point, like a killed Lambda execution.
    """
    try:
        runtime = build_runtime(env)
    except Exception as exc:  # noqa: BLE001  # report a boot failure to the parent
        conn.send({"kind": "boot_failed", "error": f"{type(exc).__name__}: {exc}"})
        return
    runtime = replace(runtime, model=ExhaustionFallbackModel(runtime.model, _fallback_model()))
    conn.send({"kind": "ready", "pid": os.getpid()})
    while True:
        try:
            task = conn.recv()
        except EOFError:
            return
        if task is None:
            return
        conn.send(_invoke(runtime, cast("dict[str, object]", task), index))


# --------------------------------------------------------------------------- config


@dataclass(frozen=True, slots=True)
class ChaosConfig:
    """One chaos soak configuration (everything is seeded and bounded)."""

    dsn: str = DEFAULT_DSN
    schema: str = ""
    seed: int = 7
    workers: int = 4
    sessions: int = 8
    seconds: float = 20.0
    duplicate_rate: float = 0.3
    kill_interval_s: float = 5.0
    fault_interval_s: float = 0.0
    pg_container: str = ""
    pg_port: int = 55433
    lambda_timeout_s: float = 8.0
    deadline_ms_min: int = 1200
    deadline_ms_max: int = 6000
    final_recovery_s: float = 20.0
    chat_turns: int = 2
    max_events: int = 50000
    artifact_dir: str = ""
    keep_schema: bool = False
    compact_enabled: bool = True
    replenish: bool = True
    max_rotations: int = 2000


@dataclass(frozen=True, slots=True)
class ChaosEvent:
    """One platform-deliverable event (an envelope plus its deadline)."""

    logical_id: str
    session_id: str
    kind: str
    envelope: dict[str, object]
    remaining_ms: int


@dataclass(slots=True)
class Queued:
    """An event waiting in the shared queue (or in flight on a worker)."""

    event: ChaosEvent
    ready_at: float
    attempts: int = 0
    duplicate: bool = False


@dataclass(slots=True)
class WorkerHandle:
    """Parent-side handle of one worker process (a warm container)."""

    index: int
    process: BaseProcess
    conn: Connection
    busy_since: float | None = None
    inflight: Queued | None = None
    generation: int = 0


@dataclass(slots=True)
class SessionPlan:
    """Per-session story progress for the workload generator."""

    session_id: str
    actor: str
    texts: list[str]
    step: int = 0
    chat_turns: int = 0
    chat_seq: int = 0
    wakes: int = 0
    parks: int = 0
    finished: bool = False


@dataclass(slots=True)
class ChaosMetrics:
    """Counters collected during one soak."""

    drives: int = 0
    events: int = 0
    retries: int = 0
    duplicate_deliveries: int = 0
    kills: int = 0
    status_409: int = 0
    status_503: int = 0
    status_500: int = 0
    other_statuses: Counter[int] = field(default_factory=Counter)
    pg_restarts: int = 0
    pg_pauses: int = 0
    maxconn_events: int = 0
    recovery_ms: list[float] = field(default_factory=list)
    abandoned: int = 0
    lost_events: int = 0
    failed_sessions: list[str] = field(default_factory=list)
    bricked_sessions: list[str] = field(default_factory=list)
    docker_errors: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ChaosReport:
    """Final outcome of a soak (metrics plus invariant results)."""

    config: ChaosConfig
    elapsed_s: float
    drives: int
    events: int
    retries: int
    status_409: int
    status_503: int
    status_500: int
    other_statuses: dict[int, int]
    kills: int
    duplicate_deliveries: int
    pg_restarts: int
    pg_pauses: int
    maxconn_events: int
    recovery_ms: list[float]
    abandoned_events: int
    lost_events: int
    failed_sessions: list[str]
    bricked_sessions: list[str]
    invariant_violations: list[str]
    sap_violations: list[str]
    docker_errors: list[str]

    @property
    def successful_drives(self) -> int:
        """Return deliveries that completed with status 200 (not busy/unavailable)."""
        return self.drives - self.status_409 - self.status_503 - self.status_500

    @property
    def drives_per_second(self) -> float:
        """Return the observed drive throughput."""
        return self.drives / self.elapsed_s if self.elapsed_s > 0 else 0.0

    @property
    def retries_per_event(self) -> float:
        """Return retries per enqueued event."""
        return self.retries / self.events if self.events else 0.0

    @property
    def percent_409(self) -> float:
        """Return the share of deliveries answered 409."""
        return 100.0 * self.status_409 / self.drives if self.drives else 0.0

    @property
    def percent_503(self) -> float:
        """Return the share of deliveries answered 503."""
        return 100.0 * self.status_503 / self.drives if self.drives else 0.0

    def to_dict(self) -> dict[str, object]:
        """Render the report as JSON-safe data."""
        return {
            "config": {
                "seed": self.config.seed,
                "workers": self.config.workers,
                "sessions": self.config.sessions,
                "seconds": self.config.seconds,
                "duplicate_rate": self.config.duplicate_rate,
                "kill_interval_s": self.config.kill_interval_s,
                "fault_interval_s": self.config.fault_interval_s,
                "pg_container": self.config.pg_container,
                "lambda_timeout_s": self.config.lambda_timeout_s,
                "deadline_ms": [self.config.deadline_ms_min, self.config.deadline_ms_max],
                "final_recovery_s": self.config.final_recovery_s,
            },
            "elapsed_s": self.elapsed_s,
            "metrics": {
                "drives": self.drives,
                "successful_drives": self.successful_drives,
                "drives_per_second": self.drives_per_second,
                "events": self.events,
                "retries": self.retries,
                "retries_per_event": self.retries_per_event,
                "status_409": self.status_409,
                "status_503": self.status_503,
                "status_500": self.status_500,
                "percent_409": self.percent_409,
                "percent_503": self.percent_503,
                "other_statuses": {str(key): value for key, value in self.other_statuses.items()},
                "kills": self.kills,
                "duplicate_deliveries": self.duplicate_deliveries,
                "pg_restarts": self.pg_restarts,
                "pg_pauses": self.pg_pauses,
                "maxconn_events": self.maxconn_events,
                "recovery_ms": self.recovery_ms,
                "abandoned_events": self.abandoned_events,
                "lost_events": self.lost_events,
            },
            "failed_sessions": self.failed_sessions,
            "bricked_sessions": self.bricked_sessions,
            "invariant_violations": self.invariant_violations,
            "sap_violations": self.sap_violations,
            "docker_errors": self.docker_errors,
        }


# --------------------------------------------------------------------------- runner


class ChaosRunner:
    """Drive the chaos workload against K worker processes and check invariants."""

    def __init__(self, config: ChaosConfig) -> None:
        """Set up empty runner state for one soak."""
        self._config = config
        self._rng = random.Random(config.seed)  # noqa: S311  # seeded catastrophe scheduling, not cryptography
        self._ctx = multiprocessing.get_context("fork")
        self._workers: list[WorkerHandle] = []
        self._queue: list[Queued] = []
        self._followed: set[str] = set()
        self._plans: dict[str, SessionPlan] = {}
        self._metrics = ChaosMetrics()
        self._seq = 0
        self._task_seq = 0
        self._next_kill_at = 0.0
        self._next_fault_at = 0.0
        self._unpause_at: float | None = None
        self._release_connections_at: float | None = None
        self._held_connections: list[Any] = []
        self._recovery_pending: float | None = None
        self._final_ids: dict[str, str] = {}
        self._recovering = False
        self._schema = config.schema
        self._scoped_dsn = ""
        self._artifact_dir = Path(config.artifact_dir) if config.artifact_dir else Path()
        self._owned_container = False
        self._rotations = 0

    # ------------------------------------------------------------------ public

    def run(self) -> ChaosReport:
        """Run the soak, then the invariant sweep, and return the report."""
        started = time.monotonic()
        self._prepare()
        invariant_violations: list[str] = []
        sap_violations: list[str] = []
        try:
            self._start_pool()
            try:
                self._seed_sessions()
                self._loop()
                self._drain()
                self._final_recovery()
            finally:
                self._stop_pool()
            invariant_violations, sap_violations = self._check_invariants()
        finally:
            self._teardown()
        return self._build_report(time.monotonic() - started, invariant_violations, sap_violations)

    # ------------------------------------------------------------------ setup

    def _prepare(self) -> None:
        """Start the isolated database container (if managed), create the schema."""
        if self._config.pg_container:
            self._ensure_container()
        self._schema = self._config.schema or f"iris_chaos_{uuid.uuid4().hex[:10]}"
        self._scoped_dsn = _dsn_with_schema(self._config.dsn, self._schema)
        self._create_schema()
        if not self._config.artifact_dir:
            self._artifact_dir = Path(tempfile.mkdtemp(prefix="iris-chaos-"))
        else:
            self._artifact_dir.mkdir(parents=True, exist_ok=True)

    def _create_schema(self) -> None:
        """Create, migrate and seed the throwaway schema before workers start."""
        with psycopg.connect(self._config.dsn) as admin:
            admin.execute(
                sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(self._schema))
            )
        with psycopg.connect(self._scoped_dsn) as conn:
            migrate(conn)
            ensure_schema(conn)
            seed_demo_orders(conn)

    def _teardown(self) -> None:
        """Release held connections, drop the schema and remove an owned container."""
        self._clear_faults()
        if self._scoped_dsn and not self._config.keep_schema:
            with (
                contextlib.suppress(Exception),
                psycopg.connect(self._config.dsn, autocommit=True, connect_timeout=5) as admin,
            ):
                admin.execute(
                    sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(self._schema))
                )
        if self._owned_container and self._config.pg_container:
            self._docker("rm", "-f", self._config.pg_container)

    def _worker_env(self, index: int) -> dict[str, str]:
        """Build the environment of one worker container (own artifact directory)."""
        env = dict(os.environ)
        env.update(
            {
                "IRIS_PG_DSN": self._scoped_dsn,
                "IRIS_MODEL_MODE": "mock",
                "IRIS_AGENT": "examples.sap_agent",
                "IRIS_ARTIFACT_DIR": str(self._artifact_dir / f"w{index}"),
                "IRIS_SCHEDULER_MODE": "recording",
                "IRIS_DEADLINE_MARGIN_MS": "0",
                "IRIS_DB_IDLE_PING_S": "0",
                "IRIS_COMPACT_TOKEN_THRESHOLD": "800",
                "IRIS_COMPACT_ENABLED": "1" if self._config.compact_enabled else "0",
                "IRIS_SAP_BUSY_DELAY_S": "0.2",
            }
        )
        return env

    # ------------------------------------------------------------------ worker pool

    def _start_pool(self) -> None:
        """Spawn every worker process and wait until each runtime is ready."""
        self._next_kill_at = time.monotonic() + self._config.kill_interval_s
        self._next_fault_at = time.monotonic() + self._config.fault_interval_s
        for index in range(self._config.workers):
            self._workers.append(self._spawn(index))

    def _spawn(self, index: int) -> WorkerHandle:
        """Spawn one worker process and wait for its ready/boot_failed message."""
        parent_conn, child_conn = self._ctx.Pipe(duplex=True)
        process = self._ctx.Process(
            target=worker_main, args=(child_conn, self._worker_env(index), index)
        )
        process.start()
        child_conn.close()
        if not parent_conn.poll(BOOT_TIMEOUT_S):
            process.kill()
            process.join(5)
            parent_conn.close()
            msg = f"worker {index} did not become ready within {BOOT_TIMEOUT_S}s"
            raise RuntimeError(msg)
        message = cast("dict[str, object]", parent_conn.recv())
        if message.get("kind") != "ready":
            process.kill()
            process.join(5)
            parent_conn.close()
            msg = f"worker {index} failed to boot: {message.get('error')}"
            raise RuntimeError(msg)
        return WorkerHandle(index=index, process=process, conn=parent_conn)

    def _stop_pool(self) -> None:
        """Ask every worker to exit, then join (kill on timeout) and close pipes."""
        for worker in self._workers:
            with contextlib.suppress(OSError):
                worker.conn.send(None)
        for worker in self._workers:
            worker.process.join(timeout=10)
            if worker.process.is_alive():
                worker.process.kill()
                worker.process.join(timeout=5)
            worker.conn.close()
        self._workers.clear()

    def _detach_worker(self, worker: WorkerHandle) -> Queued | None:
        """Remove one worker, returning its in-flight event (if any)."""
        queued = worker.inflight
        worker.inflight = None
        worker.busy_since = None
        with contextlib.suppress(OSError):
            worker.conn.close()
        with contextlib.suppress(Exception):
            worker.process.kill()
        worker.process.join(timeout=5)
        with contextlib.suppress(ValueError):
            self._workers.remove(worker)
        return queued

    def _replace_worker(self, worker: WorkerHandle) -> None:
        """Replace a dead worker with a fresh process and redeliver its event."""
        index = worker.index
        queued = self._detach_worker(worker)
        self._workers.append(self._spawn(index))
        if queued is not None:
            self._retry(queued)

    def _kill_worker(self, worker: WorkerHandle) -> None:
        """SIGKILL one worker mid-invocation, like a killed Lambda execution."""
        pid = worker.process.pid
        if isinstance(pid, int):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        self._metrics.kills += 1
        self._replace_worker(worker)

    # ------------------------------------------------------------------ workload

    def _seed_sessions(self) -> None:
        """Create every session plan and enqueue its first user message."""
        for index in range(self._config.sessions):
            session_id = f"chaos-{index:03d}"
            order = ORDERS[index % len(ORDERS)]
            text = (
                f"Please change the quantity on order {order} to {10 + index}. [chaos-{session_id}]"
            )
            plan = SessionPlan(session_id=session_id, actor=f"user-{index}", texts=[text])
            self._plans[session_id] = plan
            self._enqueue_user(plan, text)

    def _replenish(self) -> bool:
        """Start a fresh session when the queue drains, keeping the soak busy."""
        if not self._config.replenish or self._rotations >= self._config.max_rotations:
            return False
        self._rotations += 1
        index = self._config.sessions + self._rotations - 1
        session_id = f"chaos-{index:03d}"
        order = ORDERS[index % len(ORDERS)]
        text = f"Please change the quantity on order {order} to {10 + index}. [chaos-{session_id}]"
        plan = SessionPlan(session_id=session_id, actor=f"user-{index}", texts=[text])
        self._plans[session_id] = plan
        self._enqueue_user(plan, text)
        return True

    def _deadline_ms(self) -> int:
        """Draw a small Lambda remaining-time value."""
        return self._rng.randint(self._config.deadline_ms_min, self._config.deadline_ms_max)

    def _next_logical_id(self) -> str:
        """Return the next deterministic event id."""
        self._seq += 1
        return f"e{self._seq:06d}"

    def _enqueue_user(self, session: SessionPlan, text: str) -> None:
        """Enqueue a user message delivery."""
        self._enqueue(self._user_event(session, text))

    def _user_event(self, session: SessionPlan, text: str) -> ChaosEvent:
        """Build a user message envelope for one session."""
        logical_id = self._next_logical_id()
        return ChaosEvent(
            logical_id=logical_id,
            session_id=session.session_id,
            kind="user",
            envelope={
                "op": "drive",
                "session_id": session.session_id,
                "request_id": logical_id,
                "input": {
                    "type": "user.message",
                    "principal": _principal(session.actor, ["sap:request"]),
                    "text": text,
                },
            },
            remaining_ms=self._deadline_ms(),
        )

    def _approval_event(self, session: SessionPlan, call_id: str) -> ChaosEvent:
        """Build an approval decision envelope for a parked call."""
        return ChaosEvent(
            logical_id=self._next_logical_id(),
            session_id=session.session_id,
            kind="approval",
            envelope={
                "op": "drive",
                "session_id": session.session_id,
                "input": {
                    "type": "approval.decision",
                    "call_id": call_id,
                    "approved": True,
                    "approver": _principal("manager", ["sap:approve"]),
                },
            },
            remaining_ms=self._deadline_ms(),
        )

    def _wake_event(self, session: SessionPlan, wake_id: str) -> ChaosEvent:
        """Build a wake envelope for a parked delay/deadline."""
        return ChaosEvent(
            logical_id=self._next_logical_id(),
            session_id=session.session_id,
            kind="wake",
            envelope={"op": "wake", "session_id": session.session_id, "wake_id": wake_id},
            remaining_ms=self._deadline_ms(),
        )

    def _enqueue(
        self, event: ChaosEvent, ready_at: float | None = None, *, force: bool = False
    ) -> None:
        """Append one delivery to the shared queue (bounded by max_events)."""
        if not force and self._metrics.events >= self._config.max_events:
            return
        self._metrics.events += 1
        when = time.monotonic() if ready_at is None else ready_at
        self._queue.append(Queued(event=event, ready_at=when))

    def _chat_text(self, session: SessionPlan) -> str:
        """Return the next chat follow-up text for a session."""
        session.chat_seq += 1
        return f"Any update on my orders? [chaos-{session.session_id}-{session.chat_seq}]"

    def _advance_story(self, session: SessionPlan) -> None:
        """Move a session to its next story step, chat turn, or completion."""
        if session.finished:
            return
        if session.step + 1 < len(session.texts):
            session.step += 1
            self._enqueue_user(session, session.texts[session.step])
            return
        if session.chat_turns < self._config.chat_turns:
            session.chat_turns += 1
            self._enqueue_user(session, self._chat_text(session))
            return
        session.finished = True

    def _follow_outcome(self, queued: Queued, outcome: dict[str, object]) -> None:
        """React to one authoritative outcome (enqueue the next platform event)."""
        session = self._plans[queued.event.session_id]
        outcome_type = outcome.get("type")
        if outcome_type == "turn.parked":
            session.parks += 1
            reason = outcome.get("reason")
            if reason == "approval":
                self._follow_approval(session, outcome)
            elif reason in {"delay", "deadline"}:
                self._follow_wake(session, outcome)
            return
        if outcome_type == "turn.failed":
            self._mark_failed(session.session_id)
            return
        self._advance_story(session)

    def _follow_approval(self, session: SessionPlan, outcome: dict[str, object]) -> None:
        """Enqueue an approval, sometimes racing a user message or duplicating it."""
        call_id = outcome.get("call_id")
        if not isinstance(call_id, str) or session.parks > MAX_PARKS_PER_SESSION:
            self._advance_story(session)
            return
        if self._rng.random() < APPROVAL_RACE_RATE:
            self._enqueue_user(session, self._chat_text(session))
        self._enqueue(self._approval_event(session, call_id))
        if self._rng.random() < APPROVAL_DUPLICATE_RATE:
            self._enqueue(self._approval_event(session, call_id))

    def _follow_wake(self, session: SessionPlan, outcome: dict[str, object]) -> None:
        """Enqueue a wake, sometimes early/late and sometimes duplicated."""
        wake_id = outcome.get("wake_id")
        if not isinstance(wake_id, str):
            self._advance_story(session)
            return
        session.wakes += 1
        if session.wakes > MAX_WAKES_PER_SESSION:
            self._enqueue_user(session, self._chat_text(session))
            return
        delay_s = _wake_delay_s(outcome.get("wake_at"))
        now = time.monotonic()
        roll = self._rng.random()
        if roll < EARLY_WAKE_RATE:
            ready_at = now
        elif roll < EARLY_WAKE_RATE + LATE_WAKE_RATE and delay_s is not None:
            ready_at = now + delay_s + WAKE_AFTER_S
        else:
            ready_at = now + (delay_s or 0.0) + WAKE_AFTER_S
        self._enqueue(self._wake_event(session, wake_id), ready_at=ready_at)
        if self._rng.random() < WAKE_DUPLICATE_RATE:
            self._enqueue(self._wake_event(session, wake_id), ready_at=ready_at + DUPLICATE_DELAY_S)

    def _mark_failed(self, session_id: str) -> None:
        """Record a failed session once."""
        if session_id not in self._metrics.failed_sessions:
            self._metrics.failed_sessions.append(session_id)

    # ------------------------------------------------------------------ main loop

    def _loop(self) -> None:
        """Run the fault-injected workload for the configured soak duration."""
        end = time.monotonic() + self._config.seconds
        while time.monotonic() < end:
            self._tick_faults()
            self._collect()
            self._handle_timeouts()
            self._dispatch()
            self._maybe_kill()
            if not self._queue and self._inflight_count() == 0 and not self._replenish():
                break
            time.sleep(SYNC_POLL_S)
        self._clear_faults()

    def _drain(self) -> None:
        """Finish queued and in-flight work without new faults, then abandon the rest."""
        deadline = time.monotonic() + DRAIN_TIMEOUT_S
        while time.monotonic() < deadline and (self._queue or self._inflight_count()):
            self._collect()
            self._dispatch()
            time.sleep(SYNC_POLL_S)
        self._metrics.abandoned = len(self._queue)
        self._queue.clear()

    def _inflight_count(self) -> int:
        """Return how many workers hold an in-flight event."""
        return sum(1 for worker in self._workers if worker.inflight is not None)

    def _collect(self) -> None:
        """Receive every available worker message without blocking."""
        dead: list[WorkerHandle] = []
        for worker in list(self._workers):
            while worker.conn.poll():
                try:
                    message = worker.conn.recv()
                except EOFError:
                    dead.append(worker)
                    break
                self._on_message(worker, cast("dict[str, object]", message))
        for worker in dead:
            if worker in self._workers:
                self._replace_worker(worker)

    def _on_message(self, worker: WorkerHandle, message: dict[str, object]) -> None:
        """Account one worker result and route it through the retry/follow-up logic."""
        if message.get("kind") != "result":
            return
        queued = worker.inflight
        worker.inflight = None
        worker.busy_since = None
        if queued is None:
            return
        self._metrics.drives += 1
        status = cast("int", message["status"])
        self._record_status(status)
        self._handle_result(queued, status, message)

    def _record_status(self, status: int) -> None:
        """Update status counters and PG-restart recovery time."""
        if status == HTTP_OK:
            if self._recovery_pending is not None:
                elapsed_ms = (time.monotonic() - self._recovery_pending) * MS_PER_SECOND
                self._metrics.recovery_ms.append(elapsed_ms)
                self._recovery_pending = None
            return
        if status == HTTP_CONFLICT:
            self._metrics.status_409 += 1
        elif status == HTTP_UNAVAILABLE:
            self._metrics.status_503 += 1
        elif status == HTTP_INTERNAL:
            self._metrics.status_500 += 1
        else:
            self._metrics.other_statuses[status] += 1

    def _handle_result(self, queued: Queued, status: int, message: dict[str, object]) -> None:
        """Retry transient statuses, otherwise advance the session once per event."""
        logical = queued.event.logical_id
        if logical in self._final_ids:
            self._handle_final_result(queued, status, message)
            return
        if status in RETRY_STATUSES or status == HTTP_INTERNAL:
            self._retry(queued)
            return
        if logical in self._followed:
            return
        self._followed.add(logical)
        if status != HTTP_OK:
            self._mark_failed(queued.event.session_id)
            return
        outcome = message.get("outcome")
        if not isinstance(outcome, dict):
            self._advance_story(self._plans[queued.event.session_id])
            return
        self._follow_outcome(queued, cast("dict[str, object]", outcome))

    def _retry(self, queued: Queued, delay: float | None = None) -> None:
        """Requeue a delivery with capped exponential backoff (at-least-once)."""
        queued.attempts += 1
        if queued.attempts > MAX_ATTEMPTS:
            self._metrics.lost_events += 1
            return
        backoff = min(0.05 * (2 ** min(queued.attempts, 6)), 2.0)
        queued.ready_at = time.monotonic() + (backoff if delay is None else delay)
        self._queue.append(queued)
        self._metrics.retries += 1

    def _dispatch(self) -> None:
        """Hand ready events to idle workers, injecting concurrent duplicates."""
        self._queue.sort(key=_ready_key)
        now = time.monotonic()
        idle = [worker for worker in self._workers if worker.inflight is None]
        while idle and self._queue and self._queue[0].ready_at <= now:
            queued = self._queue.pop(0)
            self._send(idle.pop(0), queued)
            if idle and not self._recovering and self._rng.random() < self._config.duplicate_rate:
                duplicate = Queued(
                    event=queued.event,
                    ready_at=queued.ready_at,
                    attempts=queued.attempts,
                    duplicate=True,
                )
                self._send(idle.pop(0), duplicate)
                self._metrics.duplicate_deliveries += 1

    def _send(self, worker: WorkerHandle, queued: Queued) -> bool:
        """Deliver one event to a worker, replacing a broken pipe."""
        self._task_seq += 1
        task: dict[str, object] = {
            "task_id": self._task_seq,
            "logical_id": queued.event.logical_id,
            "event": queued.event.envelope,
            "remaining_ms": queued.event.remaining_ms,
            "duplicate": queued.duplicate,
        }
        try:
            worker.conn.send(task)
        except (BrokenPipeError, EOFError, OSError):
            self._queue.append(queued)
            self._replace_worker(worker)
            return False
        worker.inflight = queued
        worker.busy_since = time.monotonic()
        return True

    def _maybe_kill(self) -> None:
        """SIGKILL one busy worker every kill_interval (seeded jitter)."""
        now = time.monotonic()
        if self._config.kill_interval_s <= 0 or now < self._next_kill_at:
            return
        self._next_kill_at = now + self._config.kill_interval_s * self._rng.uniform(0.6, 1.4)
        candidates = [worker for worker in self._workers if worker.inflight is not None]
        if candidates:
            self._kill_worker(self._rng.choice(candidates))

    def _handle_timeouts(self) -> None:
        """Kill invocations that outlived the modeled Lambda timeout."""
        now = time.monotonic()
        for worker in list(self._workers):
            busy_since = worker.busy_since
            if busy_since is not None and now - busy_since > self._config.lambda_timeout_s:
                self._kill_worker(worker)

    # ------------------------------------------------------------------ faults

    def _tick_faults(self) -> None:
        """Undo finished faults and start the next one when due."""
        now = time.monotonic()
        if self._unpause_at is not None and now >= self._unpause_at:
            self._docker("unpause", self._config.pg_container)
            self._unpause_at = None
        if self._release_connections_at is not None and now >= self._release_connections_at:
            self._release_held()
        if not self._config.pg_container or self._config.fault_interval_s <= 0:
            return
        if self._unpause_at is not None or self._release_connections_at is not None:
            return
        if now < self._next_fault_at:
            return
        self._next_fault_at = now + self._config.fault_interval_s * self._rng.uniform(0.8, 1.2)
        choice = self._rng.choice(("restart", "pause", "maxconn"))
        if choice == "restart":
            self._fault_restart()
        elif choice == "pause":
            self._fault_pause()
        else:
            self._fault_maxconn()

    def _fault_restart(self) -> None:
        """Restart the isolated Postgres container and start a recovery timer."""
        if self._docker("restart", self._config.pg_container):
            self._metrics.pg_restarts += 1
            self._recovery_pending = time.monotonic()

    def _fault_pause(self) -> None:
        """Pause the container (network stall) for a few seconds."""
        if self._docker("pause", self._config.pg_container):
            self._metrics.pg_pauses += 1
            self._unpause_at = time.monotonic() + PAUSE_SECONDS

    def _fault_maxconn(self) -> None:
        """Open connections until the server refuses, hold them, then release."""
        while len(self._held_connections) < MAX_HELD_CONNECTIONS:
            try:
                conn = psycopg.connect(self._config.dsn, connect_timeout=2)
            except psycopg.OperationalError:
                break
            self._held_connections.append(conn)
        self._metrics.maxconn_events += 1
        self._release_connections_at = time.monotonic() + MAXCONN_HOLD_S

    def _clear_faults(self) -> None:
        """Undo any in-progress infrastructure fault before settling or tearing down."""
        if self._unpause_at is not None:
            self._docker("unpause", self._config.pg_container)
            self._unpause_at = None
        if self._release_connections_at is not None:
            self._release_held()

    def _release_held(self) -> None:
        """Close every held connection and clear the release timer."""
        for conn in self._held_connections:
            with contextlib.suppress(Exception):
                conn.close()
        self._held_connections.clear()
        self._release_connections_at = None

    def _docker(self, *args: str) -> bool:
        """Run a docker command; return True on success and record failures."""
        try:
            result = subprocess.run(  # noqa: S603  # fixed docker binary, argument list, no shell
                ["docker", *args],  # noqa: S607  # docker resolved from PATH by design
                capture_output=True,
                text=True,
                timeout=DOCKER_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            self._metrics.docker_errors.append(f"docker {' '.join(args)}: {exc}")
            return False
        if result.returncode != 0:
            self._metrics.docker_errors.append(
                f"docker {' '.join(args)}: {result.stderr.strip()[:200]}"
            )
            return False
        return True

    def _docker_quiet(self, *args: str) -> int:
        """Run docker and return its exit code without recording a failure."""
        try:
            result = subprocess.run(  # noqa: S603  # fixed docker binary, argument list, no shell
                ["docker", *args],  # noqa: S607  # docker resolved from PATH by design
                capture_output=True,
                text=True,
                timeout=DOCKER_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return 1
        return result.returncode

    def _ensure_container(self) -> None:
        """Start (or create) the isolated chaos Postgres container and wait for it."""
        name = self._config.pg_container
        if self._docker_quiet("inspect", name) == 0:
            self._docker("start", name)
        else:
            self._owned_container = self._docker(
                "run",
                "-d",
                "--name",
                name,
                "-p",
                f"{self._config.pg_port}:5432",
                "-e",
                "POSTGRES_USER=iris",
                "-e",
                "POSTGRES_PASSWORD=iris",
                "-e",
                "POSTGRES_DB=iris",
                "postgres:16",
                "-c",
                "max_connections=40",
            )
        self._wait_for_postgres()

    def _wait_for_postgres(self) -> None:
        """Poll the chaos DSN until Postgres accepts a connection."""
        deadline = time.monotonic() + CONTAINER_READY_TIMEOUT_S
        while time.monotonic() < deadline:
            try:
                with psycopg.connect(self._config.dsn, connect_timeout=2):
                    return
            except psycopg.OperationalError:
                time.sleep(0.5)
        msg = f"chaos Postgres at {self._config.dsn} did not become ready"
        raise RuntimeError(msg)

    # ------------------------------------------------------------------ recovery

    def _final_recovery(self) -> None:
        """Probe every session with one more user message and require success."""
        self._recovering = True
        for session_id in sorted(self._plans):
            event = self._user_event(self._plans[session_id], f"Liveness check [{session_id}]")
            self._final_ids[event.logical_id] = session_id
            self._enqueue(event, force=True)
        deadline = time.monotonic() + self._config.final_recovery_s
        while time.monotonic() < deadline and self._final_ids:
            self._collect()
            self._dispatch()
            time.sleep(SYNC_POLL_S)
        self._metrics.bricked_sessions.extend(sorted(self._final_ids.values()))
        self._final_ids.clear()
        self._recovering = False

    def _handle_final_result(self, queued: Queued, status: int, message: dict[str, object]) -> None:
        """Record a liveness probe result (retry while the session is busy)."""
        logical = queued.event.logical_id
        session_id = self._final_ids[logical]
        if status in RETRY_STATUSES or status == HTTP_INTERNAL:
            self._retry(queued)
            return
        outcome = message.get("outcome")
        outcome_type = outcome.get("type") if isinstance(outcome, dict) else None
        if status != HTTP_OK or outcome_type == "turn.failed":
            self._mark_failed(session_id)
        del self._final_ids[logical]

    # ------------------------------------------------------------------ invariants

    def _connect(self) -> PgConnection:
        """Open one connection scoped to the chaos schema."""
        return psycopg.connect(self._scoped_dsn)

    def _check_invariants(self) -> tuple[list[str], list[str]]:
        """Run the bench invariant sweep plus the SAP-specific checks."""
        journal = PgJournal(self._connect, clock=_utc_now)
        session_ids = sorted(self._plans)
        bench_violations = [
            violation.render()
            for violation in check_run(journal, session_ids, unsafe_tools=frozenset({CHANGE_TOOL}))
        ]
        bench_violations.extend(_status_errors(self._metrics))
        return bench_violations, self._check_sap(journal, session_ids)

    def _check_sap(self, journal: PgJournal, session_ids: list[str]) -> list[str]:
        """Check SAP side-effect accounting and per-session run liveness."""
        records_by_session = {
            session_id: journal.read(session_id).records for session_id in session_ids
        }
        records: list[JournalRecord] = [
            record for session_records in records_by_session.values() for record in session_records
        ]
        errors = _sap_effect_errors(records, self._scoped_dsn)
        errors.extend(_liveness_errors(records_by_session))
        return errors

    # ------------------------------------------------------------------ report

    def _build_report(
        self,
        elapsed_s: float,
        invariant_violations: list[str],
        sap_violations: list[str],
    ) -> ChaosReport:
        """Snapshot the metrics into an immutable report."""
        metrics = self._metrics
        return ChaosReport(
            config=self._config,
            elapsed_s=elapsed_s,
            drives=metrics.drives,
            events=metrics.events,
            retries=metrics.retries,
            status_409=metrics.status_409,
            status_503=metrics.status_503,
            status_500=metrics.status_500,
            other_statuses=dict(metrics.other_statuses),
            kills=metrics.kills,
            duplicate_deliveries=metrics.duplicate_deliveries,
            pg_restarts=metrics.pg_restarts,
            pg_pauses=metrics.pg_pauses,
            maxconn_events=metrics.maxconn_events,
            recovery_ms=metrics.recovery_ms,
            abandoned_events=metrics.abandoned,
            lost_events=metrics.lost_events,
            failed_sessions=metrics.failed_sessions,
            bricked_sessions=metrics.bricked_sessions,
            invariant_violations=invariant_violations,
            sap_violations=sap_violations,
            docker_errors=metrics.docker_errors,
        )


def _ready_key(item: Queued) -> float:
    """Sort key for the shared queue (earliest ready delivery first)."""
    return item.ready_at


def _wake_delay_s(wake_at: object) -> float | None:
    """Return seconds until wake_at (RFC 3339), or None when absent/invalid."""
    if not isinstance(wake_at, str):
        return None
    try:
        target = datetime.fromisoformat(wake_at)
    except ValueError:
        return None
    if target.tzinfo is None:
        target = target.replace(tzinfo=UTC)
    return max((target - datetime.now(UTC)).total_seconds(), 0.0)


def _sap_effect_errors(records: list[JournalRecord], dsn: str) -> list[str]:
    """Check that each approved SAP change applied at most once."""
    parked: dict[str, ToolParked] = {
        record.call_id: record
        for record in records
        if isinstance(record, ToolParked) and record.tool == CHANGE_TOOL
    }
    approved: Counter[str] = Counter()
    for record in records:
        if isinstance(record, ApprovalDecided) and record.decision == "approved":
            order = parked.get(record.call_id)
            if order is not None:
                approved[str(order.args.get("order_id"))] += 1
    started_keys = {
        record.step_key
        for record in records
        if isinstance(record, StepStarted) and record.tool == CHANGE_TOOL
    }
    started_count = sum(
        1 for record in records if isinstance(record, StepStarted) and record.tool == CHANGE_TOOL
    )
    errors: list[str] = []
    total_attempts = 0
    with psycopg.connect(dsn) as conn:
        rows = conn.execute(
            "SELECT order_id, revision, change_attempts, last_correlation_id"
            " FROM sap_orders WHERE order_id = ANY(%s) ORDER BY order_id",
            (list(ORDERS),),
        ).fetchall()
    for row in rows:
        order_id = str(row[0])
        revision = int(row[1])
        attempts = int(row[2])
        correlation = row[3]
        total_attempts += attempts
        if revision > approved[order_id]:
            errors.append(
                f"R2-CHAOS: order {order_id} revision {revision} exceeds"
                f" {approved[order_id]} approved request(s)"
            )
        if correlation is not None and str(correlation) not in started_keys:
            errors.append(
                f"R2-CHAOS: order {order_id} last_correlation_id {correlation}"
                " has no step.started in the journal"
            )
    if total_attempts > started_count:
        errors.append(
            f"R2-CHAOS: sap change_attempts {total_attempts} exceed"
            f" {started_count} step.started record(s)"
        )
    return errors


def _status_errors(metrics: ChaosMetrics) -> list[str]:
    """Flag handler statuses outside the allowed contract set."""
    errors = [
        f"R2-CHAOS: handler returned status {status} ({count} deliveries)"
        for status, count in sorted(metrics.other_statuses.items())
        if status not in ALLOWED_STATUSES
    ]
    if metrics.status_500:
        errors.append(
            f"R2-CHAOS: handler returned 500 internal_error ({metrics.status_500} deliveries)"
        )
    return errors


def _liveness_errors(records_by_session: dict[str, list[JournalRecord]]) -> list[str]:
    """Flag a session whose last run is open with no park (a stuck invocation)."""
    errors: list[str] = []
    for session_id, records in records_by_session.items():
        open_run = False
        last_park = False
        for record in records:
            if isinstance(record, UserMessageRecord):
                open_run = True
                last_park = False
            elif isinstance(record, (TurnDoneRecord, TurnFailedRecord)):
                open_run = False
                last_park = False
            elif isinstance(record, (TurnParkedRecord, TurnPaused)):
                last_park = True
        if open_run and not last_park:
            errors.append(f"R2-CHAOS: session {session_id} has an open run without a park")
    return errors


# --------------------------------------------------------------------------- CLI


def _parser() -> argparse.ArgumentParser:
    """Build the soak CLI parser."""
    parser = argparse.ArgumentParser(prog="chaos", description=__doc__)
    parser.add_argument("--dsn", default=DEFAULT_DSN)
    parser.add_argument("--schema", default="")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sessions", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--duplicate-rate", type=float, default=0.3)
    parser.add_argument("--kill-interval", type=float, default=5.0)
    parser.add_argument("--faults", action="store_true")
    parser.add_argument("--fault-interval", type=float, default=20.0)
    parser.add_argument("--pg-container", default="")
    parser.add_argument("--pg-port", type=int, default=55433)
    parser.add_argument("--lambda-timeout", type=float, default=8.0)
    parser.add_argument("--deadline-min-ms", type=int, default=1200)
    parser.add_argument("--deadline-max-ms", type=int, default=6000)
    parser.add_argument("--final-recovery", type=float, default=20.0)
    parser.add_argument("--chat-turns", type=int, default=2)
    parser.add_argument("--max-events", type=int, default=50000)
    parser.add_argument("--artifact-dir", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--keep-schema", action="store_true")
    parser.add_argument("--no-compact", action="store_true")
    return parser


def _config_from_args(args: argparse.Namespace) -> ChaosConfig:
    """Validate CLI arguments into a ChaosConfig."""
    dsn = cast("str", args.dsn)
    pg_container = cast("str", args.pg_container)
    if pg_container and dsn == DEFAULT_DSN:
        dsn = DEFAULT_CHAOS_DSN
    fault_interval = cast("float", args.fault_interval) if cast("bool", args.faults) else 0.0
    workers = cast("int", args.workers)
    sessions = cast("int", args.sessions)
    if workers < 1 or sessions < 1:
        msg = "--workers and --sessions must be positive"
        raise ValueError(msg)
    return ChaosConfig(
        dsn=dsn,
        schema=cast("str", args.schema),
        seed=cast("int", args.seed),
        workers=workers,
        sessions=sessions,
        seconds=cast("float", args.seconds),
        duplicate_rate=cast("float", args.duplicate_rate),
        kill_interval_s=cast("float", args.kill_interval),
        fault_interval_s=fault_interval,
        pg_container=pg_container,
        pg_port=cast("int", args.pg_port),
        lambda_timeout_s=cast("float", args.lambda_timeout),
        deadline_ms_min=cast("int", args.deadline_min_ms),
        deadline_ms_max=cast("int", args.deadline_max_ms),
        final_recovery_s=cast("float", args.final_recovery),
        chat_turns=cast("int", args.chat_turns),
        max_events=cast("int", args.max_events),
        artifact_dir=cast("str", args.artifact_dir),
        keep_schema=cast("bool", args.keep_schema),
        compact_enabled=not cast("bool", args.no_compact),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run one configured soak and print its JSON report."""
    args = _parser().parse_args(argv)
    config = _config_from_args(args)
    report = ChaosRunner(config).run()
    rendered = json.dumps(report.to_dict(), indent=2, sort_keys=True)
    out = cast("str", args.out)
    if out:
        Path(out).write_text(rendered + "\n", encoding="utf-8")
    sys.stdout.write(rendered + "\n")
    clean = (
        not report.invariant_violations
        and not report.sap_violations
        and not report.bricked_sessions
        and report.status_500 == 0
    )
    return 0 if clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
