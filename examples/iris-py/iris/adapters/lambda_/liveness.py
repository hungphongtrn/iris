"""What keeps a session moving with no further client input (SPEC §3.6).

A park gets a wake. An invocation that dies before it returns gets a recovery: a
message to this host, armed before the input is driven, that redelivers the run's own
message so a dead run resumes and a committed park is armed again.
"""

import contextlib
from datetime import datetime, timedelta

from iris.adapters.lambda_.runtime import Runtime
from iris.core.loop import lease_ttl_s
from iris.core.protocols import Journal
from iris.core.types import (
    NoOp,
    Outcome,
    TurnParked,
    UserMessage,
    UserMessageRecord,
    format_timestamp,
)

DEADLINE_CONTINUATION_DELAY_S = 5
"""Lead time of a deadline continuation; past at() times are undocumented in EventBridge."""
RECOVERY_DELAY_S = 5
"""How long after the lease of an invocation expires its recovery fires."""


def wake_request(runtime: Runtime, outcome: Outcome) -> tuple[str, str, str] | None:
    """(reason, wake_id, wake_at) to arm for an outcome, or None.

    Covers a new park and a NoOp reporting one that is still active. An approval wakes
    when it expires. A wake whose time is already (nearly) past is moved just ahead of
    now, except a new delay park's own.
    """
    if isinstance(outcome, TurnParked):
        reason, wake_id, wake_at = outcome.reason, outcome.wake_id, outcome.wake_at
    elif isinstance(outcome, NoOp) and outcome.wake_id is not None:
        reason, wake_id, wake_at = outcome.park_reason, outcome.wake_id, outcome.wake_at
    else:
        return None
    soon = runtime.clock.now() + timedelta(seconds=DEADLINE_CONTINUATION_DELAY_S)
    if reason == "deadline":
        return reason, wake_id, format_timestamp(soon)
    if reason is None or wake_at is None:
        return None
    with contextlib.suppress(ValueError, TypeError):
        overdue = datetime.fromisoformat(wake_at) < soon
        if overdue and (reason == "approval" or isinstance(outcome, NoOp)):
            return reason, wake_id, format_timestamp(soon)
    return reason, wake_id, wake_at


def arm_recovery(runtime: Runtime, session_id: str, deadline_at: datetime | None) -> None:
    """Schedule a recovery for just after the lease drive() is about to take expires."""
    now = runtime.clock.now()
    ttl_s = lease_ttl_s(now, deadline_at, runtime.lease_padding_s)
    at = now + timedelta(seconds=ttl_s + RECOVERY_DELAY_S)
    runtime.scheduler.schedule_recovery(session_id, format_timestamp(at))


def recovery_input(journal: Journal, session_id: str) -> UserMessage | None:
    """The session's latest message as a redelivery, or None when it has no id to repeat.

    drive() knows the id, so it appends no message: it resumes the run that message owns,
    reports that run's park, or does nothing. Behind a compaction the anchor names the
    open run's message.
    """
    rehydration = journal.read_from_latest_compaction(session_id)
    for record in reversed(rehydration.records):
        if isinstance(record, UserMessageRecord):
            if record.message_id is None:
                return None
            return UserMessage(
                principal=record.principal, text=record.text, message_id=record.message_id
            )
    anchor = rehydration.compaction
    if anchor is None or anchor.open_run_message_id is None or anchor.open_run_principal is None:
        return None
    return UserMessage(
        principal=anchor.open_run_principal, text="", message_id=anchor.open_run_message_id
    )
