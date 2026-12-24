"""R1-RACE: lease fencing versus idempotent replay on the Postgres journal.

Both tests simulate the same production event: worker A freezes past its lease
TTL, worker B takes the lease and advances the session, then A resumes and
retries its first append. A's append uses the same idempotency key (same tail +
action) as B's committed append.
"""

import threading
from collections.abc import Callable
from contextlib import AbstractContextManager
from datetime import timedelta
from types import TracebackType
from typing import override

import pytest

from iris.adapters.memory import (
    InMemoryArtifactStore,
    InMemoryToolRegistry,
    MockModelClient,
    SeqIdGen,
    chat_response,
    execute_call,
)
from iris.adapters.memory.sandbox import FakeSandbox, FakeSandboxSession
from iris.adapters.postgres.journal import PgJournal
from iris.core.errors import IdempotentReplayError
from iris.core.loop import DriveDeps, ModelConfig, drive
from iris.core.protocols import HostBridge, Sandbox
from iris.core.types import (
    ExecBudget,
    Outcome,
    Principal,
    SandboxContext,
    SandboxResult,
    StepStarted,
    ToolPolicy,
    ToolSpec,
    UserMessage,
)
from tests.pg.helpers import FakeClock, PgConnection

PRINCIPAL = Principal(tenant_id="tenant-1", actor_id="user-1")
CODE = 'tools.call {"name": "charge", "args": {}}'


class _GatedSession:
    """Sandbox session that blocks before the first host call, then behaves normally."""

    def __init__(
        self, context: SandboxContext, reached: threading.Event, release: threading.Event
    ) -> None:
        self._inner = FakeSandboxSession(context, supports_snapshot=False)
        self._reached = reached
        self._release = release

    def execute(
        self, code: str, bridge: HostBridge, state_blob: bytes | None = None
    ) -> SandboxResult:
        self._reached.set()
        assert self._release.wait(timeout=10), "gate was never released"
        return self._inner.execute(code, bridge, state_blob)

    def close(self) -> None:
        pass


class _GatedCM(AbstractContextManager[_GatedSession]):
    def __init__(self, session: _GatedSession) -> None:
        self._session = session

    @override
    def __enter__(self) -> _GatedSession:
        return self._session

    @override
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None


class GatedSandbox:
    """Non-snapshot sandbox that pauses inside execute() until released."""

    supports_snapshot = False

    def __init__(self, reached: threading.Event, release: threading.Event) -> None:
        self._reached = reached
        self._release = release

    def open(self, context: SandboxContext) -> _GatedCM:
        return _GatedCM(_GatedSession(context, self._reached, self._release))


def _deps(  # noqa: PLR0913, PLR0917  # test factory mirrors six DriveDeps inputs
    journal: PgJournal,
    sandbox: Sandbox,
    registry: InMemoryToolRegistry,
    model: MockModelClient,
    clock: FakeClock,
    artifacts: InMemoryArtifactStore,
) -> DriveDeps:
    return DriveDeps(
        journal=journal,
        sandbox=sandbox,
        registry=registry,
        model=model,
        artifacts=artifacts,
        clock=clock,
        ids=SeqIdGen(),
        system_prompt="sys",
        model_config=ModelConfig(model="mock/model"),
    )


def _charge_registry(calls: list[int], lock: threading.Lock) -> InMemoryToolRegistry:
    registry = InMemoryToolRegistry()

    def charge(_args: dict[str, object], _ctx: object) -> dict[str, object]:
        with lock:
            calls.append(1)
        return {"charged": True}

    registry.add_tool(
        ToolSpec(name="charge", description="charge", policy=ToolPolicy(replay="unsafe")), charge
    )
    return registry


@pytest.mark.pg
def test_stale_worker_redispatches_unsafe_tool(
    connect: Callable[[], PgConnection], clock: FakeClock
) -> None:
    journal = PgJournal(connect, clock=clock.now)
    calls: list[int] = []
    registry = _charge_registry(calls, threading.Lock())
    artifacts = InMemoryArtifactStore()
    reached, release = threading.Event(), threading.Event()
    a_deps = _deps(
        journal,
        GatedSandbox(reached, release),
        registry,
        MockModelClient([chat_response(tool_calls=[execute_call("exec-A", CODE)])]),
        clock,
        artifacts,
    )
    b_deps = _deps(
        journal,
        FakeSandbox(),
        registry,
        MockModelClient([chat_response(content="done")]),
        clock,
        artifacts,
    )
    message = UserMessage(principal=PRINCIPAL, text="go", message_id="m1")
    results: dict[str, Outcome] = {}

    def run_a() -> None:
        results["a"] = drive("s1", message, a_deps, ExecBudget())

    worker_a = threading.Thread(target=run_a)
    worker_a.start()
    try:
        assert reached.wait(timeout=10)
        # Worker A's TTL elapsed: the lease row is expired exactly as wall time would.
        # The clock is held fixed so both workers format the same second-granularity
        # timestamp (the normal case for two invocations in the same second).
        with connect() as conn, conn.transaction():
            conn.execute(
                "UPDATE sessions SET lease_expires_at = %s WHERE session_id = %s",
                (clock.now(), "s1"),
            )
        results["b"] = drive("s1", message, b_deps, ExecBudget())
    finally:
        release.set()
        worker_a.join(timeout=10)
    records = journal.read("s1").records
    starts = [record for record in records if isinstance(record, StepStarted)]
    assert len(starts) == 1
    assert len(calls) == 1


@pytest.mark.pg
def test_stale_worker_after_clock_advance_returns_busy(
    connect: Callable[[], PgConnection], clock: FakeClock
) -> None:
    journal = PgJournal(connect, clock=clock.now)
    calls: list[int] = []
    registry = _charge_registry(calls, threading.Lock())
    artifacts = InMemoryArtifactStore()
    reached, release = threading.Event(), threading.Event()
    a_deps = _deps(
        journal,
        GatedSandbox(reached, release),
        registry,
        MockModelClient([chat_response(tool_calls=[execute_call("exec-A", CODE)])]),
        clock,
        artifacts,
    )
    b_deps = _deps(
        journal,
        FakeSandbox(),
        registry,
        MockModelClient([chat_response(content="done")]),
        clock,
        artifacts,
    )
    message = UserMessage(principal=PRINCIPAL, text="go", message_id="m1")
    results: dict[str, object] = {}

    def run_a() -> None:
        try:
            results["a"] = drive(
                "s1",
                message,
                a_deps,
                ExecBudget(),
                deadline_at=clock.now() + timedelta(seconds=1),
            )
        except IdempotentReplayError as exc:  # the bug: it escapes instead of SessionBusy
            results["a_exc"] = exc

    worker_a = threading.Thread(target=run_a)
    worker_a.start()
    try:
        assert reached.wait(timeout=10)
        clock.advance(7)
        results["b"] = drive("s1", message, b_deps, ExecBudget())
    finally:
        release.set()
        worker_a.join(timeout=10)
    if "a_exc" in results:
        pytest.fail(f"drive() leaked {results['a_exc']!r} instead of returning SessionBusy")
    assert len(calls) == 1
