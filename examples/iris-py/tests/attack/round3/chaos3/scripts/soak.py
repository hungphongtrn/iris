"""Round-3 chaos soak: platform model (queue, scheduler, retries), sweeps and report.

Usage::

    timeout 900 uv run python -m tests.attack.round3.chaos3.scripts.soak \
        --dsn postgresql://iris:iris@localhost:55461/iris --workers 14 --sessions 48 --seconds 300
"""

from __future__ import annotations

import argparse
import contextlib
import heapq
import itertools
import json
import multiprocessing
import os
import random
import sys
import tempfile
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import quote

import psycopg
from psycopg import sql

from bench.invariants import check_run
from examples.sap_agent.backend import ensure_schema, seed_demo_orders
from iris.adapters.postgres.journal import PgJournal
from iris.adapters.postgres.schema import migrate
from iris.core.types import (
    ApprovalDecided,
    ExecuteResultRecord,
    LlmResponse,
    StepCompleted,
    StepPending,
    StepUnconfirmed,
    ToolParked,
    TurnDoneRecord,
    TurnFailedRecord,
    TurnParkedRecord,
    TurnPaused,
    UserMessageRecord,
    WakeConsumed,
)
from tests.attack.round3.chaos3.scripts.worker import LEDGER_SQL, UNSAFE_TOOLS, worker_main

if TYPE_CHECKING:
    from multiprocessing.connection import Connection
    from multiprocessing.process import BaseProcess

    from iris.core.types import JournalRecord

PRINCIPAL = {"tenant_id": "chaos", "actor_id": "user", "scopes": ["sap:approve"]}
WAKE_ATTEMPTS = 3
TICK_S = 0.01


@dataclass(frozen=True)
class Config:
    dsn: str
    seed: int = 7
    workers: int = 14
    sessions: int = 48
    seconds: float = 300.0
    messages_per_session: int = 4
    duplicate_rate: float = 0.25
    kill_interval_s: float = 2.0
    deadline_ms: tuple[int, int] = (120, 2500)
    model_latency_s: float = 0.25
    compact_tokens: int = 250
    sched_fail: float = 0.06
    sched_drop: float = 0.03
    sched_kill: float = 0.03
    park_kill: float = 0.05
    commit_kill: float = 0.03
    sweep_s: float = 30.0


@dataclass
class Event:
    kind: str
    session_id: str
    envelope: dict[str, object]
    attempts: int = 0
    killed_at: float | None = None
    follow: bool = True


@dataclass
class Session:
    session_id: str
    messages: int = 0
    last_message: dict[str, object] = field(default_factory=dict)
    wakes: list[str] = field(default_factory=list)


@dataclass
class Worker:
    process: BaseProcess
    conn: Connection
    event: Event | None = None
    since: float = 0.0


class Soak:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.rng = random.Random(config.seed)  # noqa: S311  # seeded scheduling
        self.schema = f"chaos3_{uuid.uuid4().hex[:10]}"
        separator = "&" if "?" in config.dsn else "?"
        option = quote(f"-c search_path={self.schema}")
        self.dsn = f"{config.dsn}{separator}options={option}"
        self.queue: list[tuple[float, int, Event]] = []
        self.seq = itertools.count()
        self.sessions: dict[str, Session] = {}
        self.armed: Counter[str] = Counter()
        self.workers: list[Worker] = []
        self.counts: Counter[str] = Counter()
        self.statuses: Counter[str] = Counter()
        self.recovery_s: list[float] = []
        self.violations: set[str] = set()
        self.faults = True
        self.ctx = multiprocessing.get_context("spawn")
        self.artifacts = tempfile.mkdtemp(prefix="iris-chaos3-")

    # ---------------------------------------------------------------- setup

    def env(self, index: int) -> dict[str, str]:
        config = self.config
        return dict(os.environ) | {
            "IRIS_PG_DSN": self.dsn,
            "IRIS_MODEL_MODE": "mock",
            "IRIS_AGENT": "examples.sap_agent",
            "IRIS_ARTIFACT_DIR": f"{self.artifacts}/a",
            "IRIS_SCHEDULER_MODE": "recording",
            "IRIS_DEADLINE_MARGIN_MS": "0",
            "IRIS_DB_IDLE_PING_S": "0",
            "IRIS_COMPACT_TOKEN_THRESHOLD": str(config.compact_tokens),
            "IRIS_APPROVAL_TTL_S": "20",
            "IRIS_SAP_BUSY_DELAY_S": "4",
            "IRIS_SAP_BUSY_RATE": "0.3",
            "IRIS_SAP_TIMEOUT_RATE": "0.2",
            "CHAOS_SCHED_FAIL": str(config.sched_fail),
            "CHAOS_SCHED_DROP": str(config.sched_drop),
            "CHAOS_SCHED_KILL": str(config.sched_kill),
            "CHAOS_PARK_KILL": str(config.park_kill),
            "CHAOS_COMMIT_KILL": str(config.commit_kill),
            "CHAOS_MODEL_LATENCY_S": str(config.model_latency_s),
            "CHAOS_WORKER": str(index),
        }

    def spawn(self) -> Worker:
        parent, child = self.ctx.Pipe()
        self.counts["workers_spawned"] += 1
        index = self.counts["workers_spawned"]
        process = self.ctx.Process(
            target=worker_main, args=(child, self.env(index), self.config.seed * 1000 + index)
        )
        process.start()
        child.close()
        if not parent.poll(90):
            msg = "worker did not boot"
            raise RuntimeError(msg)
        parent.recv()
        return Worker(process, parent)

    def prepare(self) -> None:
        with psycopg.connect(self.config.dsn) as admin:
            admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(self.schema)))
        with psycopg.connect(self.dsn) as conn:
            migrate(conn)
            ensure_schema(conn)
            seed_demo_orders(conn)
            conn.execute(LEDGER_SQL)
        self.workers = [self.spawn() for _ in range(self.config.workers)]

    def teardown(self) -> None:
        for worker in self.workers:
            with contextlib.suppress(OSError):
                worker.conn.send(None)
        for worker in self.workers:
            worker.process.join(10)
            if worker.process.is_alive():
                worker.process.kill()
                worker.process.join(5)
        with psycopg.connect(self.config.dsn, autocommit=True) as admin:
            admin.execute(
                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(self.schema))
            )

    # ---------------------------------------------------------------- events

    def push(self, event: Event, delay: float = 0.0) -> None:
        heapq.heappush(self.queue, (time.monotonic() + delay, next(self.seq), event))

    def new_message(self, session: Session, delay: float = 0.0) -> None:
        session.messages += 1
        message_id = f"{session.session_id}-m{session.messages}"
        envelope: dict[str, object] = {
            "op": "drive",
            "session_id": session.session_id,
            "input": {
                "type": "user.message",
                "principal": PRINCIPAL,
                "text": f"please {message_id}",
                "message_id": message_id,
            },
        }
        session.last_message = envelope
        self.push(Event("message", session.session_id, envelope), delay)

    def new_session(self) -> None:
        session = Session(f"s{len(self.sessions):04d}")
        self.sessions[session.session_id] = session
        self.new_message(session)

    def wake(self, session_id: str, wake_id: str, delay: float, kind: str = "wake") -> None:
        envelope: dict[str, object] = {"op": "wake", "session_id": session_id, "wake_id": wake_id}
        if kind == "wake":
            self.armed[wake_id] += 1
        self.push(Event(kind, session_id, envelope, follow=kind == "wake"), delay)

    def approval(self, session: Session, call_id: str, wake_id: str) -> None:
        roll = self.rng.random()
        if roll < 0.08:
            self.new_message(session, 0.1)
            return
        if roll < 0.11:
            self.wake(session.session_id, wake_id, 20.5, "replayed_wake")
            return
        envelope: dict[str, object] = {
            "op": "drive",
            "session_id": session.session_id,
            "input": {
                "type": "approval.decision",
                "call_id": call_id,
                "approved": roll < 0.85,
                "approver": PRINCIPAL,
            },
        }
        self.push(Event("approval", session.session_id, envelope), self.rng.uniform(0.0, 0.4))
        if self.rng.random() < self.config.duplicate_rate:
            self.push(Event("approval", session.session_id, envelope, follow=False), 0.3)

    def on_wake_armed(self, message: dict[str, Any]) -> None:
        wake_at = datetime.fromisoformat(message["wake_at"])
        delay = max((wake_at - datetime.now(UTC)).total_seconds(), 0.0)
        # deadline continuations are armed 5s out; compress them so the soak progresses
        delay = min(delay, 1.0) if delay > 4.5 else delay
        session_id, wake_id = message["session_id"], message["wake_id"]
        if self.armed[wake_id]:
            return
        self.sessions[session_id].wakes.append(wake_id)
        self.wake(session_id, wake_id, delay + 0.05)
        if self.faults and self.rng.random() < 0.2:
            self.wake(session_id, wake_id, 0.0, "early_wake")
        if self.faults and self.rng.random() < self.config.duplicate_rate:
            self.wake(session_id, wake_id, delay + 0.06, "duplicate_wake")

    def on_result(self, event: Event, message: dict[str, Any]) -> None:
        outcome = message.get("outcome") or {}
        self.record(message, outcome)
        if self.unfinished(event, message):
            self.redeliver(event)
            return
        if event.kind == "wake":
            self.armed[cast("str", event.envelope["wake_id"])] -= 1
        if event.killed_at is not None:
            self.recovery_s.append(time.monotonic() - event.killed_at)
        if self.faults:
            self.advance(event, outcome)

    def record(self, message: dict[str, Any], outcome: dict[str, Any]) -> None:
        status = message["status"]
        label = f"{status}:{outcome.get('type', '-')}"
        if outcome.get("type") in {"noop", "turn.parked"}:
            label += f":{outcome.get('reason')}"
        self.statuses[label] += 1
        self.counts["drives"] += 1
        if status == 500:
            self.violations.add(f"internal_error: {message.get('error')}")

    def unfinished(self, event: Event, message: dict[str, Any]) -> bool:
        """Wakes follow entrypoint(); clients retry busy, 5xx and unarmed parks."""
        if "wake" in event.kind:
            return bool(message["redeliver"])
        return message["status"] in {409, 500, 503} or message.get("wake_scheduled") is False

    def advance(self, event: Event, outcome: dict[str, Any]) -> None:
        session = self.sessions[event.session_id]
        if outcome.get("type") == "turn.parked" and outcome.get("reason") == "approval":
            if event.follow:
                self.approval(session, outcome["call_id"], outcome["wake_id"])
        elif outcome.get("type") in {"turn.done", "turn.failed"}:
            if session.messages < self.config.messages_per_session:
                self.new_message(session, self.rng.uniform(0.0, 0.2))
            elif event.follow:
                self.new_session()

    def redeliver(self, event: Event) -> None:
        event.attempts += 1
        is_wake = "wake" in event.kind
        if is_wake and self.faults and event.attempts >= WAKE_ATTEMPTS:
            self.counts["dead_lettered"] += 1
            if event.kind == "wake":
                self.armed[cast("str", event.envelope["wake_id"])] -= 1
            return
        if event.attempts > 80:
            self.counts["lost"] += 1
            self.violations.add(f"never delivered: {event.kind} {event.session_id}")
            return
        # platform retry of an async wake waits out a dead worker's lease; clients retry fast
        delay = 4.0 * event.attempts if is_wake else min(0.05 * 2 ** min(event.attempts, 6), 1.5)
        self.push(event, delay)

    # ---------------------------------------------------------------- loop

    def pump(self) -> None:
        for index, worker in enumerate(self.workers):
            dead = False
            while worker.conn.poll():
                try:
                    message = cast("dict[str, Any]", worker.conn.recv())
                except (EOFError, OSError):
                    dead = True
                    break
                kind = message["kind"]
                if kind == "wake":
                    self.on_wake_armed(message)
                elif kind == "dropped":
                    self.counts["dropped_schedules"] += 1
                elif kind == "self_kill":
                    self.counts["self_kill:" + "+".join(message["after"])] += 1
                elif worker.event is not None:
                    event, worker.event = worker.event, None
                    self.on_result(event, message)
            timed_out = worker.event is not None and time.monotonic() - worker.since > 10
            if dead or timed_out or not worker.process.is_alive():
                if timed_out:
                    self.counts["lambda_timeouts"] += 1
                self.replace(index)
        self.dispatch()

    def replace(self, index: int) -> None:
        worker = self.workers[index]
        worker.process.kill()
        worker.process.join(5)
        worker.conn.close()
        self.workers[index] = self.spawn()
        event = worker.event
        if event is not None:
            event.killed_at = event.killed_at or time.monotonic()
            self.redeliver(event)

    def dispatch(self) -> None:
        now = time.monotonic()
        for worker in self.workers:
            if worker.event is not None:
                continue
            if not self.queue or self.queue[0][0] > now:
                return
            event = heapq.heappop(self.queue)[2]
            self.send(worker, event)
            if self.faults and event.follow and self.rng.random() < self.config.duplicate_rate / 3:
                duplicate = Event(event.kind, event.session_id, event.envelope, follow=False)
                if "wake" in event.kind:
                    duplicate.kind = "duplicate_wake"
                self.push(duplicate)
                self.counts["concurrent_duplicates"] += 1

    def send(self, worker: Worker, event: Event) -> None:
        low, high = self.config.deadline_ms
        remaining = self.rng.randint(low, high) if self.faults else 60_000
        if self.faults and self.rng.random() < 0.08:
            remaining = self.rng.randint(0, 30)
        worker.event = event
        worker.since = time.monotonic()
        try:
            worker.conn.send(
                {"event": event.envelope, "remaining_ms": remaining, "faults": self.faults}
            )
        except OSError:
            worker.process.kill()

    def replays(self) -> None:
        candidates = [s for s in self.sessions.values() if s.wakes]
        if candidates:
            session = self.rng.choice(candidates)
            self.wake(session.session_id, self.rng.choice(session.wakes), 0.0, "replayed_wake")
        session = self.rng.choice(list(self.sessions.values()))
        self.push(Event("message", session.session_id, session.last_message, follow=False))

    def run(self) -> dict[str, object]:
        self.prepare()
        try:
            return self.soak()
        finally:
            self.teardown()

    def load(self) -> float:
        """Run the faulty workload; return the elapsed seconds."""
        for _ in range(self.config.sessions):
            self.new_session()
        started = time.monotonic()
        next_kill = started + self.config.kill_interval_s
        next_replay = started + 0.2
        next_sweep = started + self.config.sweep_s
        while (now := time.monotonic()) < started + self.config.seconds:
            self.pump()
            if now >= next_kill:
                next_kill = now + self.config.kill_interval_s * self.rng.uniform(0.5, 1.5)
                self.kill_one()
            if now >= next_replay:
                next_replay = now + 0.2
                self.replays()
            if now >= next_sweep:
                next_sweep = now + self.config.sweep_s
                self.sweep(final=False)
            if len(self.queue) < self.config.workers // 2:
                self.new_session()
            time.sleep(TICK_S)
        return time.monotonic() - started

    def kill_one(self) -> None:
        busy = [w for w in self.workers if w.event is not None]
        if busy:
            self.rng.choice(busy).process.kill()
            self.counts["external_kills"] += 1

    def soak(self) -> dict[str, object]:
        elapsed = self.load()
        drives = self.counts["drives"]
        self.faults = False
        self.drain(90)
        before = self.classify()
        dropped = [sid for sid, state in before.items() if state in {"delay", "deadline", "open"}]
        recovery_started = time.monotonic()
        for session_id in dropped:
            envelope = self.sessions[session_id].last_message
            self.push(Event("message", session_id, envelope, follow=False))
        self.drain(90)
        recovery_pass = time.monotonic() - recovery_started
        after = self.classify()
        stranded = sorted(s for s, state in after.items() if state in {"delay", "deadline", "open"})
        for session in list(self.sessions.values()):
            self.new_message(session)
        self.drain(120)
        probe_stuck = sorted(s for s, state in self.classify().items() if state == "open")
        self.sweep(final=True)
        ordered = sorted(self.recovery_s)

        def percentile(fraction: float) -> float:
            return round(ordered[int(fraction * (len(ordered) - 1))], 3) if ordered else 0.0

        return {
            "elapsed_s": round(elapsed, 1),
            "soak_drives": drives,
            "drives_per_s": round(drives / elapsed, 1),
            "total_drives": self.counts["drives"],
            "sessions": len(self.sessions),
            "statuses": dict(self.statuses.most_common()),
            "counts": dict(self.counts),
            "session_states_after_drain": dict(Counter(before.values())),
            "needed_redelivery": len(dropped),
            "recovery_pass_s": round(recovery_pass, 1),
            "stranded": stranded,
            "probe_stuck": probe_stuck,
            "kill_recovery_s": {
                "n": len(ordered),
                "p50": percentile(0.5),
                "p95": percentile(0.95),
                "max": percentile(1.0),
            },
            "violations": sorted(self.violations),
        }

    def drain(self, limit: float) -> None:
        end = time.monotonic() + limit
        while time.monotonic() < end and (self.queue or any(w.event for w in self.workers)):
            self.pump()
            time.sleep(TICK_S)
        if self.queue:
            self.violations.add(f"drain did not finish: {len(self.queue)} queued")
            self.queue.clear()

    # ---------------------------------------------------------------- invariants

    def journal(self) -> PgJournal:
        return PgJournal(lambda: psycopg.connect(self.dsn), clock=lambda: datetime.now(UTC))

    def classify(self) -> dict[str, str]:
        journal = self.journal()
        return {sid: _state(journal.read(sid).records) for sid in self.sessions}

    def sweep(self, *, final: bool) -> None:
        journal = self.journal()
        for session_id in self.sessions:
            records = journal.read(session_id).records
            self.violations.update(_journal_errors(session_id, records))
        with psycopg.connect(self.dsn) as conn:
            rows = conn.execute(
                "SELECT step_key, tool, tenant, actor, at, result, wake_at FROM chaos_ledger"
                " ORDER BY id"
            ).fetchall()
            orders = conn.execute(
                "SELECT order_id, revision FROM sap_orders WHERE order_id IN ('4711','4712')"
            ).fetchall()
        self.violations.update(_ledger_errors(rows))
        approved = self.approved_changes(journal)
        for order_id, revision in orders:
            if revision > approved[order_id]:
                self.violations.add(f"SAP double apply: {order_id} {revision}>{approved[order_id]}")
        self.counts["sweeps"] += 1
        if final:
            self.counts["ledger_rows"] = len(rows)
            found = check_run(journal, sorted(self.sessions), unsafe_tools=UNSAFE_TOOLS)
            self.violations.update("bench " + violation.render() for violation in found)
            failed = {violation.session_id for violation in found}
            failed |= {text.split(":")[0] for text in self.violations if "max_wakeups" in text}
            for session_id in sorted(failed):
                types = " ".join(_brief(r) for r in journal.read(session_id).records)
                self.violations.add(f"trace {session_id}: {types}")

    def approved_changes(self, journal: PgJournal) -> Counter[str]:
        approved: Counter[str] = Counter()
        for session_id in self.sessions:
            records = journal.read(session_id).records
            parked = {r.call_id: r for r in records if isinstance(r, ToolParked)}
            for record in records:
                if isinstance(record, ApprovalDecided) and record.decision == "approved":
                    call = parked[record.call_id]
                    if call.tool == "sap.change_order":
                        approved[str(call.args.get("order_id"))] += 1
        return approved


def _brief(record: JournalRecord) -> str:
    key = getattr(record, "step_key", None)
    suffix = f"[{key.rsplit('.', 2)[-2]}.{key.rsplit('.', 1)[-1]}]" if key else ""
    if isinstance(record, TurnParkedRecord):
        suffix = f"({record.reason})"
    reason = getattr(record, "reason", None) if isinstance(record, WakeConsumed) else None
    return f"{record.offset}:{record.type}{suffix}" + (f"({reason})" if reason else "")


def _state(records: list[JournalRecord]) -> str:
    """terminal, approval, delay, deadline or open (mid-pass with no wait)."""
    state = "terminal"
    for record in records:
        if isinstance(record, UserMessageRecord):
            state = "open"
        elif isinstance(record, (TurnDoneRecord, TurnFailedRecord)):
            state = "terminal"
        elif isinstance(record, (TurnParkedRecord, TurnPaused)):
            state = record.reason
        elif isinstance(record, (WakeConsumed, ApprovalDecided)):
            state = "open"
    return state


def _journal_errors(session_id: str, records: list[JournalRecord]) -> list[str]:
    """max_deadline_continuations (8) and max_wakeups (3) per run."""
    errors: list[str] = []
    pauses = 0
    delays = 0
    for record in records:
        if isinstance(record, UserMessageRecord):
            pauses = delays = 0
        elif isinstance(record, TurnPaused):
            pauses += 1
            if pauses > 8:
                errors.append(f"{session_id}: more than 8 deadline pauses without progress")
        elif isinstance(
            record,
            (LlmResponse, StepCompleted, StepUnconfirmed, StepPending, ExecuteResultRecord),
        ):
            pauses = 0
        elif isinstance(record, TurnParkedRecord) and record.reason == "delay":
            delays += 1
            if delays > 3:
                errors.append(f"{session_id}: run {record.run_id} exceeds max_wakeups=3")
    return errors


def _ledger_errors(rows: list[tuple[Any, ...]]) -> list[str]:
    """Principal known at dispatch; unsafe re-dispatch only after its pending wake time."""
    errors: list[str] = []
    calls: dict[str, int] = {}
    pending: dict[str, datetime] = {}
    for step_key, tool, tenant, actor, at, result, wake_at in rows:
        if "unknown" in (tenant, actor):
            errors.append(f"unknown principal at dispatch: {tool} {step_key}")
        if result == "pending":
            pending[step_key] = datetime.fromisoformat(wake_at)
            continue
        calls[step_key] = calls.get(step_key, 0) + 1
        due = pending.pop(step_key, None)
        if due is not None and at < due - timedelta(seconds=2):
            errors.append(f"pending retried before wake_at: {tool} {step_key}")
        elif due is None and calls[step_key] > 1 and tool in UNSAFE_TOOLS:
            errors.append(f"duplicate unsafe dispatch: {tool} {step_key}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dsn", required=True)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--sessions", type=int, default=48)
    parser.add_argument("--seconds", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    config = Config(
        dsn=args.dsn,
        workers=args.workers,
        sessions=args.sessions,
        seconds=args.seconds,
        seed=args.seed,
    )
    report = json.dumps(Soak(config).run(), indent=2)
    if args.out:
        Path(args.out).write_text(report + "\n", encoding="utf-8")
    sys.stdout.write(report + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
