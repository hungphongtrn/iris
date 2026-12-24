"""Lambda edge: an unprocessed wake invocation fails so the platform redelivers it."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, override

import pytest
from lambda_helpers import FakeContext, as_dict, as_str, invoke, make_memory_runtime, user_input

from iris.adapters.lambda_.handler import WakeRetryError, entrypoint
from iris.adapters.lambda_.scheduler import EventBridgeScheduler
from iris.adapters.memory import FixedClock, InMemoryJournal

if TYPE_CHECKING:
    from iris.core.types import JournalRead, Rehydration

SESSION = "sess-wake"
WAKE: dict[str, object] = {"op": "wake", "session_id": SESSION, "wake_id": "wake-1"}


class UnavailableJournal(InMemoryJournal):
    @override
    def read_from_latest_compaction(self, session_id: str) -> Rehydration:
        raise TimeoutError(session_id)

    @override
    def read(self, session_id: str, from_offset: int = 0) -> JournalRead:
        raise TimeoutError(session_id, from_offset)


def test_busy_wake_fails_the_invocation_but_handler_returns_it() -> None:
    clock = FixedClock()
    runtime = make_memory_runtime(clock=clock)
    runtime.journal.acquire_lease(SESSION, 60, clock.now())
    assert invoke(runtime, WAKE)["status"] == 409
    with pytest.raises(WakeRetryError, match="session_busy"):
        entrypoint(WAKE, FakeContext(), runtime=runtime)


def test_transient_store_error_fails_the_wake_invocation() -> None:
    runtime = replace(make_memory_runtime(), journal=UnavailableJournal())
    with pytest.raises(WakeRetryError, match="service_unavailable"):
        entrypoint(WAKE, FakeContext(), runtime=runtime)


def test_processed_wakes_and_non_wake_events_pass_through() -> None:
    clock = FixedClock()
    runtime = make_memory_runtime(clock=clock)
    assert as_dict(entrypoint(WAKE, FakeContext(), runtime=runtime)["outcome"])["type"] == "noop"
    runtime.journal.acquire_lease(SESSION, 60, clock.now())
    drive_event = {"op": "drive", "session_id": SESSION, "input": user_input("hi")}
    assert entrypoint(drive_event, FakeContext(), runtime=runtime)["status"] == 409
    invalid = {"op": "wake", "session_id": SESSION}
    assert entrypoint(invalid, FakeContext(), runtime=runtime)["status"] == 400


class _Client:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def create_schedule(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        return {}


@pytest.mark.parametrize("dead_letter", [None, "arn:aws:sqs:us-east-1:1:dlq"])
def test_schedule_target_has_retry_policy_and_dead_letter(dead_letter: str | None) -> None:
    client = _Client()
    scheduler = EventBridgeScheduler(
        target_arn="arn:t", role_arn="arn:r", dead_letter_arn=dead_letter, client=client
    )
    scheduler.schedule_wake("s", "w", "2026-12-23T00:00:00Z")
    target = as_dict(client.calls[0]["Target"])
    retry = as_dict(target["RetryPolicy"])
    assert retry["MaximumRetryAttempts"] == 10
    if dead_letter is None:
        assert "DeadLetterConfig" not in target
    else:
        assert as_str(as_dict(target["DeadLetterConfig"])["Arn"]) == dead_letter
