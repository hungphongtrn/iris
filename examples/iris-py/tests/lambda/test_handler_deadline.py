"""Lambda edge: deadline pauses arm a continuation that races redelivery safely."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import httpx
import pytest
from lambda_helpers import (
    approve_input,
    as_dict,
    as_str,
    invoke,
    make_memory_runtime,
    make_scripted_model,
    user_input,
)

from examples.sap_agent.backend import InMemorySapBackend, SapConfig
from examples.sap_agent.scenario import APPROVAL_USER_TEXT, DELAY_USER_TEXT, build_mock_transport
from iris.adapters.memory import FixedClock, InMemoryScheduler, chat_response
from iris.adapters.openrouter import OpenRouterClient
from iris.core.types import format_timestamp

if TYPE_CHECKING:
    from iris.adapters.lambda_.runtime import Runtime
    from iris.core.protocols import ModelClient, ModelResult
    from iris.core.types import ChatRequest

SHORT_MS = 1_000
SESSION = "sess-deadline"


class FailingScheduler(InMemoryScheduler):
    @override
    def schedule_wake(self, session_id: str, wake_id: str, wake_at: str) -> None:
        msg = "scheduler unavailable"
        raise RuntimeError(msg)


class WorkerKilledError(BaseException):
    """The invocation dies between the pause commit and arming the wake."""


class DyingScheduler(InMemoryScheduler):
    @override
    def schedule_wake(self, session_id: str, wake_id: str, wake_at: str) -> None:
        raise WorkerKilledError


class SlowModel:
    """Every model call takes 12 s: past the 10 s deadline, inside the 15 s lease."""

    def __init__(self, inner: ModelClient, clock: FixedClock) -> None:
        self.inner = inner
        self.clock = clock

    def complete(self, request: ChatRequest) -> ModelResult:
        self.clock.advance(12.0)
        return self.inner.complete(request)


def _send(
    runtime: Runtime,
    drive_input: dict[str, object],
    remaining_ms: int = 300_000,
) -> dict[str, object]:
    event: dict[str, object] = {"op": "drive", "session_id": SESSION, "input": drive_input}
    if drive_input["type"] == "user.message":
        event["request_id"] = "req-1"
    return invoke(runtime, event, remaining_ms=remaining_ms)


def _wake(runtime: Runtime, wake_id: str, remaining_ms: int = 300_000) -> dict[str, object]:
    event = {"op": "wake", "session_id": SESSION, "wake_id": wake_id}
    return invoke(runtime, event, remaining_ms=remaining_ms)


def test_deadline_pause_schedules_an_immediate_continuation() -> None:
    clock = FixedClock()
    scheduler = InMemoryScheduler()
    runtime = make_memory_runtime(
        clock=clock, scheduler=scheduler, model=make_scripted_model(chat_response(content="x"))
    )
    response = _send(runtime, user_input("hi"), SHORT_MS)
    outcome = as_dict(response["outcome"])
    assert outcome["reason"] == "deadline"
    assert outcome["wake_at"] is None
    assert response["wake_scheduled"] is True
    soon = format_timestamp(clock.now().replace(second=5))
    assert scheduler.wakes == [(SESSION, outcome["wake_id"], soon)]


@pytest.mark.parametrize("first", ["continuation", "redelivery"])
def test_whichever_arrives_first_wins(first: str) -> None:
    runtime = make_memory_runtime(model=make_scripted_model(chat_response(content="done")))
    wake_id = as_str(as_dict(_send(runtime, user_input("hi"), SHORT_MS)["outcome"])["wake_id"])
    if first == "continuation":
        winner = _wake(runtime, wake_id)
        loser = _send(runtime, user_input("hi"))
        reason = "duplicate_message"
    else:
        winner = _send(runtime, user_input("hi"))
        loser = _wake(runtime, wake_id)
        reason = "stale_wake"
    assert as_dict(winner["outcome"])["type"] == "turn.done"
    assert as_dict(loser["outcome"]) == {
        "v": 1,
        "type": "noop",
        "session_id": SESSION,
        "reason": reason,
        "park_reason": None,
        "wake_id": None,
        "wake_at": None,
    }


def test_scheduler_error_is_reported_and_redelivery_resumes() -> None:
    runtime = make_memory_runtime(
        scheduler=FailingScheduler(), model=make_scripted_model(chat_response(content="done"))
    )
    response = _send(runtime, user_input("hi"), SHORT_MS)
    assert response["ok"] is True
    assert response["wake_scheduled"] is False
    assert response["scheduler_error"] == "scheduler unavailable"
    assert as_dict(_send(runtime, user_input("hi"))["outcome"])["type"] == "turn.done"


def test_death_before_scheduling_is_recovered_by_redelivery() -> None:
    runtime = make_memory_runtime(
        scheduler=DyingScheduler(), model=make_scripted_model(chat_response(content="done"))
    )
    with pytest.raises(WorkerKilledError):
        _send(runtime, user_input("hi"), SHORT_MS)
    assert as_dict(_send(runtime, user_input("hi"))["outcome"])["type"] == "turn.done"


@pytest.mark.parametrize(
    ("text", "reason"), [(APPROVAL_USER_TEXT, "approval"), (DELAY_USER_TEXT, "delay")]
)
def test_redelivery_on_approval_or_delay_park_stays_noop(text: str, reason: str) -> None:
    runtime = make_memory_runtime()
    parked = as_dict(_send(runtime, user_input(text))["outcome"])
    if reason == "delay":
        parked = as_dict(_send(runtime, approve_input(as_str(parked["call_id"])))["outcome"])
    assert parked["reason"] == reason
    again = as_dict(_send(runtime, user_input(text))["outcome"])
    assert (again["type"], again["reason"]) == ("noop", "duplicate_message")


@pytest.mark.parametrize("finisher", ["continuation", "redelivery"])
def test_sap_change_survives_mid_turn_deadlines_without_double_apply(finisher: str) -> None:
    clock = FixedClock()
    backend = InMemorySapBackend(clock=clock, config=SapConfig.from_env({}))
    transport = build_mock_transport({})
    client = OpenRouterClient(httpx.Client(transport=transport), api_key="sk-test", busy_limit_s=0)
    scheduler = InMemoryScheduler()
    runtime = make_memory_runtime(
        clock=clock, backend=backend, scheduler=scheduler, model=SlowModel(client, clock)
    )
    short_ms = 15_000
    response = _send(runtime, user_input(APPROVAL_USER_TEXT), short_ms)
    pauses = 0
    while True:
        outcome = as_dict(response["outcome"])
        if outcome["type"] != "turn.parked":
            break
        if outcome["reason"] == "approval":
            response = _send(runtime, approve_input(as_str(outcome["call_id"])), short_ms)
            continue
        assert outcome["reason"] == "deadline"
        assert response["wake_scheduled"] is True
        pauses += 1
        assert pauses < 10
        if finisher == "continuation":
            response = _wake(runtime, as_str(outcome["wake_id"]), short_ms)
        else:
            response = _send(runtime, user_input(APPROVAL_USER_TEXT), short_ms)
    assert outcome["type"] == "turn.done"
    assert pauses >= 2
    order = backend.get_order("4711")
    assert order is not None
    assert order["revision"] == 1
    for _, wake_id, _ in scheduler.wakes:
        assert as_dict(_wake(runtime, wake_id)["outcome"])["type"] == "noop"
