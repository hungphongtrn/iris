"""Lambda edge: a reported park is re-armed; retry timing is bounded by the template."""

from __future__ import annotations

import re
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, override

import pytest
from lambda_helpers import (
    FakeContext,
    approve_input,
    as_dict,
    as_str,
    invoke,
    make_memory_runtime,
    user_input,
)

from examples.sap_agent.scenario import DELAY_USER_TEXT
from iris.adapters.lambda_.handler import WakeRetryError, entrypoint
from iris.adapters.lambda_.scheduler import EventBridgeScheduler
from iris.adapters.memory import FixedClock, InMemoryScheduler
from iris.core.types import format_timestamp

if TYPE_CHECKING:
    from iris.adapters.lambda_.runtime import Runtime

SESSION = "sess-rearm"
TEMPLATE = Path(__file__).resolve().parents[2] / "infra" / "template.yaml"


class FlakyScheduler(InMemoryScheduler):
    def __init__(self) -> None:
        super().__init__()
        self.failing = True

    @override
    def schedule_wake(self, session_id: str, wake_id: str, wake_at: str) -> None:
        if self.failing:
            msg = "scheduler unavailable"
            raise RuntimeError(msg)
        super().schedule_wake(session_id, wake_id, wake_at)


def _message() -> dict[str, object]:
    return {
        "op": "drive",
        "session_id": SESSION,
        "request_id": "req-1",
        "input": user_input(DELAY_USER_TEXT),
    }


def _delay_parked(runtime: Runtime) -> dict[str, object]:
    """Drive the SAP story past its approval into the delay park."""
    first = as_dict(invoke(runtime, _message())["outcome"])
    approval = {
        "op": "drive",
        "session_id": SESSION,
        "input": approve_input(as_str(first["call_id"])),
    }
    response = invoke(runtime, approval)
    assert as_dict(response["outcome"])["reason"] == "delay"
    return response


def _wake(wake_id: str) -> dict[str, object]:
    return {"op": "wake", "session_id": SESSION, "wake_id": wake_id}


def test_duplicate_message_and_stale_wake_rearm_a_lost_wake() -> None:
    clock = FixedClock()
    scheduler = FlakyScheduler()
    runtime = make_memory_runtime(clock=clock, scheduler=scheduler)
    parked = _delay_parked(runtime)
    assert parked["wake_scheduled"] is False
    wake_id = str(as_dict(parked["outcome"])["wake_id"])
    with pytest.raises(WakeRetryError, match="scheduler unavailable"):
        entrypoint(_wake("wake-old"), FakeContext(), runtime=runtime)
    scheduler.failing = False
    for event, reason in ((_message(), "duplicate_message"), (_wake("wake-old"), "stale_wake")):
        response = invoke(runtime, event)
        outcome = as_dict(response["outcome"])
        assert (outcome["type"], outcome["reason"]) == ("noop", reason)
        assert response["wake_scheduled"] is True
    # the park's own time is only 1 s ahead, so the re-arm keeps a small lead
    soon = format_timestamp(clock.now() + timedelta(seconds=5))
    assert [(w[1], w[2]) for w in scheduler.wakes] == [(wake_id, soon)] * 2


def test_rearming_an_overdue_delay_park_schedules_just_ahead_of_now() -> None:
    clock = FixedClock()
    scheduler = InMemoryScheduler()
    runtime = make_memory_runtime(clock=clock, scheduler=scheduler)
    _delay_parked(runtime)
    clock.advance(86_400)
    assert invoke(runtime, _message())["wake_scheduled"] is True
    assert scheduler.wakes[-1][2] > format_timestamp(clock.now())


class ClientError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class SchedulerService:
    """EventBridge model: names are unique while a schedule exists."""

    def __init__(self) -> None:
        self.live: dict[str, str] = {}

    def create_schedule(self, **kwargs: object) -> object:
        name = as_str(kwargs["Name"])
        if name in self.live:
            code = "ConflictException"
            raise ClientError(code)
        self.live[name] = as_str(as_dict(kwargs["Target"])["Input"])
        return {}


class RejectingClient:
    def __init__(self, code: str) -> None:
        self.code = code

    def create_schedule(self, **_kwargs: object) -> object:
        raise ClientError(self.code)


class WakeRejectingClient(RejectingClient):
    """Accepts recovery schedules, so that the drive itself runs."""

    @override
    def create_schedule(self, **kwargs: object) -> object:
        if '"op":"wake"' in as_str(as_dict(kwargs["Target"])["Input"]):
            raise ClientError(self.code)
        return {}


@pytest.mark.parametrize("code", ["ConflictException", "ThrottlingException"])
def test_a_rejected_schedule_never_counts_as_armed(code: str) -> None:
    scheduler = EventBridgeScheduler(
        target_arn="arn:t", role_arn="arn:r", client=RejectingClient(code)
    )
    with pytest.raises(ClientError, match=code):
        scheduler.schedule_wake("s", "w", "2026-12-23T00:00:00Z")


def test_an_early_fired_schedule_that_still_exists_does_not_block_the_rearm() -> None:
    clock = FixedClock()
    service = SchedulerService()
    scheduler = EventBridgeScheduler(target_arn="arn:t", role_arn="arn:r", client=service)
    runtime = make_memory_runtime(clock=clock, scheduler=scheduler)
    parked = _delay_parked(runtime)
    wake_id = as_str(as_dict(parked["outcome"])["wake_id"])
    (fired,) = [name for name, event in service.live.items() if wake_id in event]
    clock.advance(-60)
    early = invoke(runtime, _wake(wake_id))
    assert as_dict(early["outcome"])["type"] == "turn.parked"
    assert early["wake_scheduled"] is True
    del service.live[fired]  # self-deletion happens after the early wake was handled
    (rearmed,) = [name for name, event in service.live.items() if wake_id in event]
    assert rearmed != fired
    clock.advance(120)
    assert as_dict(invoke(runtime, _wake(wake_id))["outcome"])["type"] == "turn.done"
    duplicate = as_dict(invoke(runtime, _wake(wake_id))["outcome"])
    assert (duplicate["type"], duplicate["reason"]) == ("noop", "stale_wake")


def test_a_fired_timer_that_is_still_listed_is_not_counted_as_armed() -> None:
    scheduler = EventBridgeScheduler(
        target_arn="arn:t", role_arn="arn:r", client=WakeRejectingClient("ConflictException")
    )
    runtime = make_memory_runtime(scheduler=scheduler)
    parked = _delay_parked(runtime)
    assert (parked["wake_scheduled"], parked["retryable"]) == (False, True)


@pytest.mark.parametrize("redelivered", ["approval", "message"])
def test_a_drive_that_cannot_arm_is_retryable_and_redelivery_arms(redelivered: str) -> None:
    scheduler = FlakyScheduler()
    runtime = make_memory_runtime(scheduler=scheduler)
    first = as_dict(invoke(runtime, _message())["outcome"])
    approval: dict[str, object] = {
        "op": "drive",
        "session_id": SESSION,
        "input": approve_input(as_str(first["call_id"])),
    }
    parked = entrypoint(approval, FakeContext(), runtime=runtime)
    assert (parked["ok"], parked["wake_scheduled"], parked["retryable"]) == (True, False, True)
    assert parked["retry_after_ms"] == runtime.retry_after_ms
    scheduler.failing = False
    again = invoke(runtime, approval if redelivered == "approval" else _message())
    assert again["wake_scheduled"] is True
    assert "retryable" not in again
    assert [w[1] for w in scheduler.wakes] == [as_dict(parked["outcome"])["wake_id"]]


def test_async_retries_outlast_the_longest_timeout_and_lease() -> None:
    text = TEMPLATE.read_text(encoding="utf-8")
    block = re.search(r"  LambdaTimeout:\n((?:    .*\n)+)", text)
    retries = re.search(r"MaximumRetryAttempts: (\d+)", text)
    age = re.search(r"MaximumEventAgeInSeconds: (\d+)", text)
    assert block is not None
    assert retries is not None
    assert age is not None
    maximum = re.search(r"MaxValue: (\d+)", block.group(1))
    assert maximum is not None
    timeout, lease_ttl = int(maximum.group(1)), int(maximum.group(1)) + 5
    delays = (60, 120)[: int(retries.group(1))]
    assert sum(delays) >= timeout + lease_ttl + 30
    assert int(age.group(1)) >= 3 * timeout + sum(delays)
