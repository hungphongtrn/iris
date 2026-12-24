"""Tests for the Recording and EventBridge Scheduler adapters."""

from __future__ import annotations

import json
from typing import cast

import pytest

from iris.adapters.lambda_.scheduler import (
    EventBridgeScheduler,
    RecordingScheduler,
    schedule_expression,
    schedule_name,
)


class _StubSchedulerClient:
    """Stub boto3 scheduler client recording create_schedule kwargs."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def create_schedule(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        return {"ScheduleArn": "arn:aws:scheduler:test"}


def test_schedule_expression_converts_rfc3339_to_at_utc() -> None:
    assert schedule_expression("2026-12-23T00:14:02Z") == "at(2026-12-23T00:14:02)"
    assert schedule_expression("2026-12-23T02:14:02+02:00") == "at(2026-12-23T00:14:02)"
    with pytest.raises(ValueError, match="valid RFC 3339"):
        schedule_expression("tomorrow")
    with pytest.raises(ValueError, match="timezone-aware"):
        schedule_expression("2026-12-23T00:14:02")


def test_schedule_name_is_valid_and_distinct_per_attempt() -> None:
    name = schedule_name("wake-abc123", "0123456789ab")
    assert name.startswith("iris-wake-")
    assert name.endswith("-0123456789ab")
    assert len(name) <= 64
    assert all(char.isalnum() or char in "-_" for char in name)
    assert name != schedule_name("wake-abc123", "ba9876543210")
    assert name != schedule_name("wake-different", "0123456789ab")


def test_eventbridge_scheduler_creates_self_deleting_wake_schedule() -> None:
    stub = _StubSchedulerClient()
    scheduler = EventBridgeScheduler(
        target_arn="arn:aws:lambda:us-east-1:123456789012:function:iris",
        role_arn="arn:aws:iam::123456789012:role/iris-scheduler",
        group_name="iris-wakes",
        client=stub,
    )
    scheduler.schedule_wake("sess-1", "wake-42", "2026-12-23T00:14:02Z")
    assert len(stub.calls) == 1
    call = stub.calls[0]
    name = call["Name"]
    assert isinstance(name, str)
    assert name == schedule_name("wake-42", name.rsplit("-", 1)[1])
    assert call["GroupName"] == "iris-wakes"
    assert call["ScheduleExpression"] == "at(2026-12-23T00:14:02)"
    assert call["FlexibleTimeWindow"] == {"Mode": "OFF"}
    assert call["ActionAfterCompletion"] == "DELETE"
    target = call["Target"]
    assert isinstance(target, dict)
    assert target["Arn"] == "arn:aws:lambda:us-east-1:123456789012:function:iris"
    assert target["RoleArn"] == "arn:aws:iam::123456789012:role/iris-scheduler"
    payload = json.loads(target["Input"])
    assert payload == {"op": "wake", "session_id": "sess-1", "wake_id": "wake-42"}


def test_eventbridge_scheduler_validates_constructor_arguments() -> None:
    stub = _StubSchedulerClient()
    with pytest.raises(ValueError, match="target_arn"):
        EventBridgeScheduler(target_arn="", role_arn="role", client=stub)
    with pytest.raises(ValueError, match="role_arn"):
        EventBridgeScheduler(target_arn="arn", role_arn="", client=stub)
    with pytest.raises(ValueError, match="group_name"):
        EventBridgeScheduler(target_arn="arn", role_arn="role", group_name="", client=stub)


def test_recording_scheduler_captures_wakes() -> None:
    scheduler = RecordingScheduler()
    scheduler.schedule_wake("s", "w", "2026-12-23T00:00:00Z")
    assert scheduler.wakes == [("s", "w", "2026-12-23T00:00:00Z")]


def test_event_bridge_recovery_invokes_op_recover() -> None:
    stub = _StubSchedulerClient()
    scheduler = EventBridgeScheduler(target_arn="arn:t", role_arn="arn:r", client=stub)

    scheduler.schedule_recovery("s-1", "2026-12-23T00:05:00Z")

    [call] = stub.calls
    assert call["ScheduleExpression"] == "at(2026-12-23T00:05:00)"
    target = cast("dict[str, object]", call["Target"])
    assert target["Input"] == '{"op":"recover","session_id":"s-1"}'
