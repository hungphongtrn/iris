"""Run spec/conformance/host.json against the Lambda host.

The runner delivers one user message (and, when the vector says so, one cancel) through
the handler. Everything after that comes from the timers the host armed: they fire in
time order on a fake clock and are delivered again when an invocation fails or dies.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import pytest

from iris.adapters.lambda_.handler import entrypoint, handler
from iris.adapters.lambda_.runtime import Runtime
from iris.adapters.memory import (
    FakeSandbox,
    FixedClock,
    InMemoryArtifactStore,
    InMemoryJournal,
    InMemoryStreamSink,
    InMemoryToolRegistry,
    MockModelClient,
    SeqIdGen,
)
from iris.core.loop import ModelConfig
from iris.core.types import ToolPolicy, ToolSpec
from tests.conformance.test_vectors import (
    CONFORMANCE_DIR,
    _CrashAfter,
    _model_steps,
    _tool_handler,
)
from tests.support import DEFAULT_PRINCIPAL, SYSTEM_PROMPT, SimulatedCrashError

if TYPE_CHECKING:
    from iris.core.protocols import ToolContext, ToolHandler

SESSION = "conf-session"
START = datetime(2026, 12, 23, tzinfo=UTC)
INVOCATION_MS = 300_000
ATTEMPTS = 3
"""Deliveries of one timer before the platform gives it up."""
MAX_DELIVERIES = 20

VECTOR_KEYS = frozenset(
    {
        "name",
        "description",
        "tools",
        "model",
        "approval_ttl_s",
        "crash_after_record",
        "cancel_after_s",
        "expect_stream_end",
        "expect_tool_calls",
    }
)
TOOL_KEYS = frozenset({"name", "replay", "approval", "required_scope", "behaviour"})

VECTORS: list[dict[str, Any]] = json.loads(
    (CONFORMANCE_DIR / "host.json").read_text(encoding="utf-8")
)["vectors"]


@dataclass
class Delivery:
    """One message due at a time: a client request or an armed timer."""

    at: datetime
    event: dict[str, object]
    attempt: int = 1
    timer: bool = True


@dataclass
class Timers:
    """The host's scheduler: armed wakes and recoveries join the delivery queue."""

    queue: list[Delivery] = field(default_factory=list)

    def schedule_wake(self, session_id: str, wake_id: str, wake_at: str) -> None:
        self._arm(wake_at, {"op": "wake", "session_id": session_id, "wake_id": wake_id})

    def schedule_recovery(self, session_id: str, at: str) -> None:
        self._arm(at, {"op": "recover", "session_id": session_id})

    def _arm(self, at: str, event: dict[str, object]) -> None:
        self.queue.append(Delivery(datetime.fromisoformat(at), event))


class Context:
    def get_remaining_time_in_millis(self) -> int:
        return INVOCATION_MS


def _counted(calls: dict[str, int], name: str, run: ToolHandler) -> ToolHandler:
    def handle(args: dict[str, Any], ctx: ToolContext) -> object:
        calls[name] += 1
        return run(args, ctx)

    return handle


def _build(vector: dict[str, Any], calls: dict[str, int]) -> tuple[Runtime, Timers]:
    clock = FixedClock(START)
    journal = InMemoryJournal(clock=clock.now)
    artifacts = InMemoryArtifactStore()
    registry = InMemoryToolRegistry()
    for tool in vector["tools"]:
        assert set(tool) <= TOOL_KEYS, f"unknown tool keys {set(tool) - TOOL_KEYS}"
        name = tool["name"]
        calls[name] = 0

        handle = _counted(calls, name, _tool_handler(tool["behaviour"], artifacts))
        spec = ToolSpec(
            name=name,
            description=name,
            policy=ToolPolicy(
                replay=tool.get("replay", "unsafe"),
                approval=tool.get("approval", "none"),
                required_scope=tool.get("required_scope"),
            ),
        )
        registry.add_tool(spec, handle)
    timers = Timers()
    crash = vector.get("crash_after_record")
    runtime = Runtime(
        journal=_CrashAfter(journal, crash) if crash else journal,
        stream=InMemoryStreamSink(journal),
        sandbox=FakeSandbox(),
        registry=registry,
        model=MockModelClient(_model_steps(vector["model"])),
        artifacts=artifacts,
        scheduler=timers,
        clock=clock,
        ids=SeqIdGen(),
        system_prompt=SYSTEM_PROMPT,
        model_config=ModelConfig(model="mock/model"),
        agent_id="test-agent",
        approval_ttl_s=vector.get("approval_ttl_s", 3600.0),
    )
    return runtime, timers


def _deliver(runtime: Runtime, delivery: Delivery) -> bool:
    """One invocation; False when it failed or the worker died."""
    invoke = entrypoint if delivery.timer else handler
    try:
        response = invoke(delivery.event, Context(), runtime=runtime)
    except (SimulatedCrashError, RuntimeError):
        return False
    assert delivery.timer or response["ok"] is True, response
    return True


def _run(vector: dict[str, Any], runtime: Runtime, timers: Timers) -> None:
    clock = runtime.clock
    assert isinstance(clock, FixedClock)
    message: dict[str, object] = {
        "type": "user.message",
        "principal": DEFAULT_PRINCIPAL.model_dump(mode="json"),
        "text": "go",
    }
    timers.queue.append(
        Delivery(START, {"op": "drive", "session_id": SESSION, "input": message}, timer=False)
    )
    if "cancel_after_s" in vector:
        cancel: dict[str, object] = {"op": "cancel", "session_id": SESSION, "run_id": "run-1"}
        at = START + timedelta(seconds=vector["cancel_after_s"])
        timers.queue.append(Delivery(at, cancel, timer=False))
    for _ in range(MAX_DELIVERIES):
        if not timers.queue:
            return
        delivery = min(timers.queue, key=lambda item: item.at)
        timers.queue.remove(delivery)
        clock.advance(max((delivery.at - clock.now()).total_seconds(), 0.0))
        if not _deliver(runtime, delivery) and delivery.timer and delivery.attempt < ATTEMPTS:
            delivery.attempt += 1
            timers.queue.append(delivery)
    pytest.fail(f"timers never ran out: {timers.queue}")


@pytest.mark.parametrize("vector", VECTORS, ids=[str(v["name"]) for v in VECTORS])
def test_host_vector(vector: dict[str, Any]) -> None:
    assert set(vector) <= VECTOR_KEYS, f"unknown vector keys {set(vector) - VECTOR_KEYS}"
    calls: dict[str, int] = {}
    runtime, timers = _build(vector, calls)

    _run(vector, runtime, timers)

    page = runtime.journal.read_stream(SESSION, 0, limit=10_000)
    events = [event.model_dump(mode="json") for event in page.events]
    expected = vector["expect_stream_end"]
    tail = [
        {key: event.get(key) for key in want}
        for event, want in zip(events[-len(expected) :], expected, strict=True)
    ]
    assert tail == expected, [event["type"] for event in events]
    assert [event["type"] for event in events].count("turn.done") == 1
    assert calls == vector["expect_tool_calls"]
