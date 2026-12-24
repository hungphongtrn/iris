"""One warm "Lambda container" of the round-3 chaos soak, with in-process fault injection.

Extends the round-2 runner's model (warm runtime, one task per pipe message) with:
scheduler failures and silently dropped schedules, SIGKILL right after a commit,
SIGKILL between a committed park and its schedule call, model latency, and a tool
ledger that records every handler invocation for the continuous invariants.
"""

from __future__ import annotations

import json
import os
import random
import signal
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, cast

import psycopg

from iris.adapters.lambda_.handler import WakeRetryError, entrypoint
from iris.adapters.lambda_.runtime import build_runtime
from iris.adapters.memory.model import MockModelClient, chat_response, execute_call
from iris.adapters.memory.registry import InMemoryToolRegistry
from iris.core.types import (
    ApprovalDecided,
    CompactionRecord,
    Pending,
    StepPending,
    ToolPolicy,
    ToolSpec,
    TurnParkedRecord,
    TurnPaused,
    WakeConsumed,
    format_timestamp,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from multiprocessing.connection import Connection

    from iris.adapters.lambda_.runtime import Runtime
    from iris.core.protocols import Journal, ModelResult, Scheduler, ToolContext, ToolHandler
    from iris.core.types import AppendResult, ChatRequest, ClientStreamEvent, JournalRecord

LEDGER_SQL = """
CREATE TABLE IF NOT EXISTS chaos_ledger (
    id bigserial PRIMARY KEY, session_id text, step_key text, tool text, tenant text,
    actor text, at timestamptz NOT NULL, result text, wake_at text
)
"""

UNSAFE_TOOLS = frozenset({"sap.change_order", "chaos.write"})
PARK_RECORDS = (TurnParkedRecord, TurnPaused, StepPending)
COMMIT_RECORDS = (ApprovalDecided, CompactionRecord, WakeConsumed)


class Faults:
    """Per-worker fault switches; `armed` follows the flag on each task."""

    def __init__(self, env: dict[str, str], seed: int) -> None:
        self.rng = random.Random(seed)  # noqa: S311  # seeded fault schedule
        self.armed = True
        self.sched_fail = float(env.get("CHAOS_SCHED_FAIL", "0"))
        self.sched_drop = float(env.get("CHAOS_SCHED_DROP", "0"))
        self.sched_kill = float(env.get("CHAOS_SCHED_KILL", "0"))
        self.park_kill = float(env.get("CHAOS_PARK_KILL", "0"))
        self.commit_kill = float(env.get("CHAOS_COMMIT_KILL", "0"))
        self.latency_s = float(env.get("CHAOS_MODEL_LATENCY_S", "0"))

    def roll(self, rate: float) -> bool:
        return self.armed and self.rng.random() < rate


def _die() -> None:
    os.kill(os.getpid(), signal.SIGKILL)


class ChaosJournal:
    """Journal proxy that may SIGKILL the worker right after a commit."""

    def __init__(self, inner: Journal, faults: Faults, conn: Connection) -> None:
        self._inner = inner
        self._faults = faults
        self._conn = conn

    def __getattr__(self, name: str) -> object:
        return getattr(self._inner, name)

    def append(  # noqa: PLR0913, PLR0917  # mirrors the Journal protocol
        self,
        session_id: str,
        expected_offset: int,
        lease_token: str,
        idempotency_key: str,
        records: list[JournalRecord],
        stream_events: list[ClientStreamEvent] | None = None,
    ) -> AppendResult:
        result = self._inner.append(
            session_id,
            expected_offset,
            cast("Any", lease_token),
            idempotency_key,
            records,
            stream_events,
        )
        parked = any(isinstance(record, PARK_RECORDS) for record in records)
        other = any(isinstance(record, COMMIT_RECORDS) for record in records)
        if (parked and self._faults.roll(self._faults.park_kill)) or (
            other and self._faults.roll(self._faults.commit_kill)
        ):
            self._conn.send({"kind": "self_kill", "after": [record.type for record in records]})
            _die()
        return result


class ChaosScheduler:
    """Scheduler that reports armed wakes to the parent, and fails, drops or dies."""

    def __init__(self, faults: Faults, conn: Connection) -> None:
        self._faults = faults
        self._conn = conn

    def schedule_recovery(self, session_id: str, at: str) -> None:
        """This harness redelivers dead invocations itself."""

    def schedule_wake(self, session_id: str, wake_id: str, wake_at: str) -> None:
        if self._faults.roll(self._faults.sched_kill):
            self._conn.send({"kind": "self_kill", "after": ["before_schedule"]})
            _die()
        if self._faults.roll(self._faults.sched_fail):
            msg = "injected scheduler failure"
            raise RuntimeError(msg)
        if self._faults.roll(self._faults.sched_drop):
            self._conn.send({"kind": "dropped", "session_id": session_id, "wake_id": wake_id})
            return
        self._conn.send(
            {"kind": "wake", "session_id": session_id, "wake_id": wake_id, "wake_at": wake_at}
        )


def _code(rng: random.Random) -> str:
    order = rng.choice(("4711", "4712"))
    quantity = rng.randint(1, 50)
    change = f'tools.call("sap.change_order", {{"order_id": "{order}", "quantity": {quantity}}})'
    status = f'tools.call("sap.order_status", {{"order_id": "{order}"}})'
    write = f'tools.call("chaos.write", {{"n": {quantity}}})'
    poll = f'tools.call("chaos.poll", {{"n": {quantity}}})'
    listing = 'tools.call("sap.list_orders", {})'
    return rng.choice(
        (
            status,
            listing,
            f"a = {status}\nb = {change}\n[a, b]",
            f"a = {write}\nb = {poll}\n[a, b]",
            f"a = {poll}\nb = {change}\nc = {write}\n[a, b, c]",
            f"x = {listing}\ny = {write}\n[x, y]",
        )
    )


class ChaosModel:
    """Stateless random model (survives compaction and worker changes), with latency."""

    def __init__(self, faults: Faults) -> None:
        self._faults = faults
        self._n = 0

    def complete(self, request: ChatRequest) -> ModelResult:
        rng = self._faults.rng
        if self._faults.latency_s > 0:
            time.sleep(rng.uniform(0.0, self._faults.latency_s))
        self._n += 1
        last = request.messages[-1].role
        if rng.random() < (0.55 if last == "tool" else 0.1):
            response = chat_response(content="done " + "x" * rng.randint(0, 400))
        else:
            call = execute_call(f"call_{rng.randint(0, 3)}", _code(rng))
            response = chat_response(tool_calls=[call])
        return MockModelClient([response]).complete(request)


class Ledger:
    """Autocommit side table recording every tool handler invocation."""

    def __init__(self, dsn: str) -> None:
        self._dsn = dsn
        self._conn: psycopg.Connection[Any] | None = None

    def write(self, ctx: ToolContext, tool: str, result: str, wake_at: str | None = None) -> None:
        if self._conn is None or self._conn.closed:
            self._conn = psycopg.connect(self._dsn, autocommit=True)
        self._conn.execute(
            "INSERT INTO chaos_ledger (session_id, step_key, tool, tenant, actor, at, result,"
            " wake_at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
            (
                ctx.session_id,
                ctx.correlation_id,
                tool,
                ctx.principal.tenant_id,
                ctx.principal.actor_id,
                datetime.now(UTC),
                result,
                wake_at,
            ),
        )


def _ledgered(ledger: Ledger, name: str, inner: ToolHandler) -> ToolHandler:
    def run(args: dict[str, Any], ctx: ToolContext) -> object:
        ledger.write(ctx, name, "call")
        result = inner(args, ctx)
        if isinstance(result, Pending):
            ledger.write(ctx, name, "pending", result.wake_at)
        return result

    return run


def _custom_tool(faults: Faults, pending_rate: float) -> ToolHandler:
    def run(args: dict[str, Any], _ctx: ToolContext) -> object:
        if faults.rng.random() < pending_rate:
            later = datetime.now(UTC) + timedelta(seconds=4)
            return Pending(wake_at=format_timestamp(later))
        return {"ok": args}

    return run


def _registry(runtime: Runtime, faults: Faults, ledger: Ledger) -> InMemoryToolRegistry:
    source = runtime.registry
    registry = InMemoryToolRegistry()
    for spec in source.manifest().tools:
        handler = source.get_handler(spec.name)
        assert handler is not None
        registry.add_tool(spec, _ledgered(ledger, spec.name, handler))
    for name, replay, rate in (("chaos.write", "unsafe", 0.25), ("chaos.poll", "safe", 0.35)):
        spec = ToolSpec(
            name=name, description=name, policy=ToolPolicy.model_validate({"replay": replay})
        )
        registry.add_tool(spec, _ledgered(ledger, name, _custom_tool(faults, rate)))
    return registry


def _invoke(runtime: Runtime, task: dict[str, Any]) -> dict[str, object]:
    remaining = cast("int", task["remaining_ms"])
    end = time.monotonic() + remaining / 1000.0

    class Context:
        def get_remaining_time_in_millis(self) -> int:
            return max(int((end - time.monotonic()) * 1000), 0)

    try:
        response = entrypoint(task["event"], Context(), runtime=runtime)
        redeliver = False
    except WakeRetryError as exc:
        response = cast("dict[str, object]", json.loads(str(exc)))
        redeliver = True
    status = response.get("status")
    if not isinstance(status, int):
        status = 200
    error = response.get("error")
    return {
        "kind": "result",
        "status": status,
        "redeliver": redeliver,
        "outcome": response.get("outcome"),
        "wake_scheduled": response.get("wake_scheduled"),
        "error": error,
    }


def worker_main(conn: Connection, env: dict[str, str], seed: int) -> None:
    """Build one runtime, wrap it with faults, then serve tasks until told to stop."""
    faults = Faults(env, seed)
    base = build_runtime(env)
    ledger = Ledger(env["IRIS_PG_DSN"])
    runtime = replace(
        base,
        journal=cast("Journal", ChaosJournal(base.journal, faults, conn)),
        scheduler=cast("Scheduler", ChaosScheduler(faults, conn)),
        model=ChaosModel(faults),
        registry=_registry(base, faults, ledger),
    )
    conn.send({"kind": "ready"})
    while True:
        tasks: Sequence[dict[str, Any] | None] = (conn.recv(),)
        task = tasks[0]
        if task is None:
            return
        faults.armed = bool(task["faults"])
        conn.send(_invoke(runtime, task))
