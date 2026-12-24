"""Scheduler adapters: EventBridge Scheduler wakeups and a local recording stub."""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Protocol, cast

from iris.core.protocols import Scheduler

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)

MAX_SCHEDULE_NAME_LENGTH = 64
"""AWS EventBridge Scheduler schedule name length limit."""

ATTEMPT_LENGTH = 12
"""Random hex characters that make each arming's schedule name unique."""

DELIVERY_RETRY_POLICY = {"MaximumRetryAttempts": 10, "MaximumEventAgeInSeconds": 3600}
"""Bound on Scheduler's own redelivery when it cannot hand the wake to Lambda."""


class HostScheduler(Scheduler, Protocol):
    """The core's wake scheduler plus this host's own recovery timer (SPEC §3.6)."""

    def schedule_recovery(self, session_id: str, at: str) -> None:
        """Schedule an op=recover invocation at RFC 3339 UTC time `at`."""


class RecordingScheduler:
    """Local scheduler that records wakes instead of arming timers.

    Used in local RIE runs and tests where EventBridge is not available.
    """

    def __init__(self) -> None:
        """Create empty wake and recovery lists."""
        self.wakes: list[tuple[str, str, str]] = []
        self.recoveries: list[tuple[str, str]] = []

    def schedule_wake(self, session_id: str, wake_id: str, wake_at: str) -> None:
        """Record one wake request and log it."""
        self.wakes.append((session_id, wake_id, wake_at))
        logger.info("scheduled wake session=%s wake_id=%s wake_at=%s", session_id, wake_id, wake_at)

    def schedule_recovery(self, session_id: str, at: str) -> None:
        """Record one recovery request and log it."""
        self.recoveries.append((session_id, at))
        logger.info("scheduled recovery session=%s at=%s", session_id, at)


class SchedulerClient(Protocol):
    """Minimal boto3 EventBridge Scheduler client surface (stub-friendly)."""

    def create_schedule(self, **kwargs: object) -> object:
        """Create a one-time EventBridge schedule."""


def _load_default_client() -> SchedulerClient:
    """Import boto3 lazily and create a default EventBridge Scheduler client."""
    try:
        module = importlib.import_module("boto3")
    except ImportError as exc:
        msg = "EventBridgeScheduler requires boto3; install the optional 'aws' extra (iris[aws])"
        raise ImportError(msg) from exc
    factory = vars(module).get("client")
    if not callable(factory):
        msg = "boto3 module has no client factory"
        raise TypeError(msg)
    factory_callable = cast("Callable[[str], object]", factory)
    return cast("SchedulerClient", factory_callable("scheduler"))


def schedule_expression(wake_at: str) -> str:
    """Convert an RFC 3339 UTC timestamp into an EventBridge `at()` expression.

    Args:
        wake_at: RFC 3339 timestamp, e.g. `2026-12-23T00:14:02Z`.

    Returns:
        An EventBridge Scheduler at-expression such as `at(2026-12-23T00:14:02)`.

    Raises:
        ValueError: The timestamp is not a valid RFC 3339 timestamp.
    """
    try:
        parsed = datetime.fromisoformat(wake_at)
    except ValueError as exc:
        msg = f"wake_at is not a valid RFC 3339 timestamp: {wake_at!r}"
        raise ValueError(msg) from exc
    if parsed.tzinfo is None:
        msg = f"wake_at must be timezone-aware: {wake_at!r}"
        raise ValueError(msg)
    utc = parsed.astimezone(UTC)
    return f"at({utc.strftime('%Y-%m-%dT%H:%M:%S')})"


def schedule_name(wake_id: str, attempt: str) -> str:
    """Return a valid EventBridge schedule name for one arming of a wake id.

    The wake id digest keeps a wake's schedules recognisable; `attempt` (hex) keeps
    every arming distinct and is never truncated away.
    """
    digest = hashlib.sha256(wake_id.encode("utf-8")).hexdigest()
    prefix = f"iris-wake-{digest}"[: MAX_SCHEDULE_NAME_LENGTH - len(attempt) - 1]
    return f"{prefix}-{attempt}"


class EventBridgeScheduler:
    """Scheduler port that creates one-time EventBridge Scheduler invokes.

    Each wake creates a schedule targeting the iris Lambda with input
    `{"op":"wake","session_id":...,"wake_id":...}` (a recovery:
    `{"op":"recover","session_id":...}`), deletes itself after completion and
    has a flexible time window of OFF (exact firing at `wake_at`). boto3 is imported
    lazily so local/test code without the aws extra can still import this module.
    """

    def __init__(
        self,
        *,
        target_arn: str,
        role_arn: str,
        group_name: str = "iris-wakes",
        dead_letter_arn: str | None = None,
        client: SchedulerClient | None = None,
    ) -> None:
        """Configure the target Lambda ARN, scheduler role, group and dead-letter queue."""
        if not target_arn:
            msg = "target_arn must not be empty"
            raise ValueError(msg)
        if not role_arn:
            msg = "role_arn must not be empty"
            raise ValueError(msg)
        if not group_name:
            msg = "group_name must not be empty"
            raise ValueError(msg)
        self._target_arn = target_arn
        self._role_arn = role_arn
        self._group_name = group_name
        self._dead_letter_arn = dead_letter_arn
        self._client = client

    def _client_or_load(self) -> SchedulerClient:
        """Return the injected or lazily created boto3 scheduler client."""
        if self._client is None:
            self._client = _load_default_client()
        return self._client

    def schedule_wake(self, session_id: str, wake_id: str, wake_at: str) -> None:
        """Create a one-time self-deleting schedule that invokes op=wake at wake_at.

        Every call creates a new schedule. A schedule that fired early deletes itself
        only afterwards, so finding one with the same name would not prove the park is
        still armed. Extra wakes are harmless: the core fences them by wake_id.
        """
        self._create(wake_id, {"op": "wake", "session_id": session_id, "wake_id": wake_id}, wake_at)

    def schedule_recovery(self, session_id: str, at: str) -> None:
        """Create a one-time self-deleting schedule that invokes op=recover at `at`."""
        self._create(f"recover:{session_id}", {"op": "recover", "session_id": session_id}, at)

    def _create(self, key: str, event: dict[str, str], at: str) -> None:
        payload = json.dumps(event, separators=(",", ":"), sort_keys=True)
        target: dict[str, object] = {
            "Arn": self._target_arn,
            "RoleArn": self._role_arn,
            "Input": payload,
            "RetryPolicy": dict(DELIVERY_RETRY_POLICY),
        }
        if self._dead_letter_arn is not None:
            target["DeadLetterConfig"] = {"Arn": self._dead_letter_arn}
        client = self._client_or_load()
        client.create_schedule(
            Name=schedule_name(key, uuid.uuid4().hex[:ATTEMPT_LENGTH]),
            GroupName=self._group_name,
            ScheduleExpression=schedule_expression(at),
            FlexibleTimeWindow={"Mode": "OFF"},
            ActionAfterCompletion="DELETE",
            Target=target,
        )


__all__ = [
    "EventBridgeScheduler",
    "HostScheduler",
    "RecordingScheduler",
    "SchedulerClient",
    "schedule_expression",
    "schedule_name",
]
