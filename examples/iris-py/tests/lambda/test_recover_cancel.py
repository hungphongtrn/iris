"""op=recover, op=cancel and the recovery armed before every client invocation."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, override

import pytest
from lambda_helpers import (
    DEFAULT_REMAINING_MS,
    FakeContext,
    approve_input,
    as_dict,
    drive,
    invoke,
    make_memory_runtime,
    make_scripted_model,
    user_input,
)

from iris.adapters.lambda_.handler import WakeRetryError, entrypoint
from iris.adapters.lambda_.scheduler import RecordingScheduler
from iris.adapters.lambda_.summarizer import DeterministicSummarizer
from iris.adapters.memory import FixedClock
from iris.adapters.memory.model import chat_response
from iris.core.loop import TokenThresholdPolicy
from iris.core.types import UserMessageRecord
from tests.support import SimulatedCrashError

if TYPE_CHECKING:
    from iris.adapters.lambda_.runtime import Runtime

SESSION = "s-1"


def _proxy(body: dict[str, object]) -> dict[str, object]:
    return {"requestContext": {}, "httpMethod": "POST", "body": body}


def _message_ids(runtime: Runtime) -> list[str | None]:
    records = runtime.journal.read(SESSION).records
    return [r.message_id for r in records if isinstance(r, UserMessageRecord)]


def test_recovery_is_armed_after_the_lease_and_only_for_client_requests() -> None:
    scheduler = RecordingScheduler()
    model = make_scripted_model(chat_response(content="hi"))
    runtime = make_memory_runtime(model=model, scheduler=scheduler)
    started = runtime.clock.now()

    drive(runtime, SESSION, user_input("go"))
    invoke(runtime, {"op": "recover", "session_id": SESSION})

    deadline_s = (DEFAULT_REMAINING_MS - runtime.deadline_margin_ms) / 1000
    at = started + timedelta(seconds=deadline_s + runtime.lease_padding_s + 5)
    [(session_id, armed_at)] = scheduler.recoveries
    assert session_id == SESSION
    assert abs((datetime.fromisoformat(armed_at) - at).total_seconds()) < 1


def test_nothing_is_driven_when_the_recovery_cannot_be_armed() -> None:
    class Failing(RecordingScheduler):
        @override
        def schedule_recovery(self, session_id: str, at: str) -> None:
            del session_id, at
            msg = "no scheduler"
            raise RuntimeError(msg)

    runtime = make_memory_runtime(model=make_scripted_model(), scheduler=Failing())

    response = drive(runtime, SESSION, user_input("go"))

    assert (response["status"], response["retryable"]) == (503, True)
    assert as_dict(response["error"])["code"] == "scheduler_unavailable"
    assert runtime.journal.read(SESSION).records == []


def test_a_message_without_an_id_is_given_one() -> None:
    model = make_scripted_model(chat_response(content="hi"))
    runtime = make_memory_runtime(model=model)

    drive(runtime, SESSION, user_input("go"))
    response = invoke(runtime, {"op": "recover", "session_id": SESSION})

    [message_id] = _message_ids(runtime)
    assert message_id is not None
    assert as_dict(response["outcome"])["type"] == "noop"


def test_recover_of_an_unknown_session_is_idle() -> None:
    runtime = make_memory_runtime(model=make_scripted_model())

    response = invoke(runtime, {"op": "recover", "session_id": SESSION})

    assert as_dict(response["outcome"])["reason"] == "idle"


def test_recover_resumes_a_dead_run_behind_a_compaction_anchor() -> None:
    def die(_request: object) -> object:
        raise SimulatedCrashError

    clock = FixedClock(datetime.fromisoformat("2026-12-23T00:00:00+00:00"))
    model = make_scripted_model(die, chat_response(content="finished"))  # type: ignore[arg-type]
    runtime = replace(
        make_memory_runtime(clock=clock, model=model),
        compaction_policy=TokenThresholdPolicy(threshold=1),
        summarizer=DeterministicSummarizer(),
    )
    with pytest.raises(SimulatedCrashError):
        drive(runtime, SESSION, user_input("go"))
    assert runtime.journal.read_from_latest_compaction(SESSION).compaction is not None
    clock.advance(600)

    response = invoke(runtime, {"op": "recover", "session_id": SESSION})

    assert as_dict(response["outcome"])["type"] == "turn.done"
    assert len(_message_ids(runtime)) == 1


def test_cancel_of_a_busy_session_is_accepted() -> None:
    runtime = make_memory_runtime(model=make_scripted_model())
    runtime.journal.acquire_lease(SESSION, 60.0, runtime.clock.now())

    response = invoke(runtime, {"op": "cancel", "session_id": SESSION, "run_id": "run-1"})

    assert (response["ok"], response["status"], response["retryable"]) == (True, 202, True)
    assert "error" not in response
    assert runtime.journal.cancel_requested(SESSION, "run-1")


@pytest.mark.parametrize(
    "body",
    [
        {"op": "recover", "session_id": SESSION},
        {"op": "cancel", "session_id": SESSION, "run_id": "run-1"},
    ],
)
def test_proxy_caller_without_identity_cannot_recover_or_cancel(
    body: dict[str, object],
) -> None:
    model = make_scripted_model(chat_response(content="hi"))
    runtime = make_memory_runtime(model=model)
    message = user_input("go")
    invoke(
        runtime,
        {"op": "drive", "session_id": SESSION, "input": message},
    )

    response = entrypoint(_proxy(body), FakeContext(), runtime=runtime)

    assert response["statusCode"] == 401
    assert not runtime.journal.cancel_requested(SESSION, "run-1")


def test_an_unfinished_recover_invocation_fails_so_it_is_redelivered() -> None:
    model = make_scripted_model(chat_response(content="hi"))
    runtime = make_memory_runtime(model=model)
    drive(runtime, SESSION, user_input("go"))
    runtime.journal.acquire_lease(SESSION, 60.0, runtime.clock.now())

    with pytest.raises(WakeRetryError):
        entrypoint({"op": "recover", "session_id": SESSION}, FakeContext(), runtime=runtime)


def test_a_cancelled_park_ignores_a_later_approval() -> None:
    runtime = make_memory_runtime()
    parked = as_dict(drive(runtime, SESSION, user_input("Raise PO 4500001 to 12 units"))["outcome"])
    assert parked["type"] == "turn.parked"
    [run_id] = {r.run_id for r in runtime.journal.read(SESSION).records if r.run_id is not None}

    response = invoke(runtime, {"op": "cancel", "session_id": SESSION, "run_id": run_id})
    after = drive(runtime, SESSION, approve_input(str(parked["call_id"])))

    assert as_dict(response["outcome"])["stop_reason"] == "cancelled"
    assert as_dict(after["outcome"])["type"] != "turn.done"
