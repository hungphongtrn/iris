"""Release 0.2.0 Lambda edge: lease padding from config and the journal integrity response."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, override

import pytest
from lambda_helpers import FakeContext, as_dict, invoke, make_memory_runtime, user_input

from iris.adapters.lambda_.handler import WakeRetryError, _needs_redelivery, entrypoint
from iris.adapters.lambda_.runtime import (
    DEFAULT_AGENT_PACKAGE,
    DEFAULT_DEADLINE_MARGIN_MS,
    DEFAULT_MAX_CLOCK_SKEW_MS,
    build_runtime,
)
from iris.adapters.memory import InMemoryJournal
from iris.core.errors import IdempotentReplayError

if TYPE_CHECKING:
    from pathlib import Path

    from iris.adapters.lambda_.runtime import Runtime
    from iris.core.loop import DriveDeps

SESSION = "sess-integrity"


def _env(tmp_path: Path, **extra: str) -> dict[str, str]:
    return {
        "IRIS_PG_DSN": "postgresql://iris:iris@127.0.0.1:1/iris",
        "IRIS_MODEL_MODE": "mock",
        "IRIS_AGENT": DEFAULT_AGENT_PACKAGE,
        "IRIS_ARTIFACT_DIR": str(tmp_path / "artifacts"),
        "IRIS_SCHEDULER_MODE": "recording",
        **extra,
    }


def test_the_lease_outlives_the_lambda_kill_by_the_skew_plus_one_second(tmp_path: Path) -> None:
    runtime = build_runtime(_env(tmp_path))
    margin_s = DEFAULT_DEADLINE_MARGIN_MS / 1000
    skew_s = DEFAULT_MAX_CLOCK_SKEW_MS / 1000
    assert runtime.lease_padding_s == margin_s + skew_s + 1.0
    deps: DriveDeps = runtime.drive_deps()
    assert deps.lease_padding_s == runtime.lease_padding_s
    assert deps.lease_padding_s - margin_s > skew_s


def test_the_padding_follows_the_configured_margin_and_skew(tmp_path: Path) -> None:
    runtime = build_runtime(
        _env(tmp_path, IRIS_DEADLINE_MARGIN_MS="0", IRIS_MAX_CLOCK_SKEW_MS="500")
    )
    assert runtime.lease_padding_s == 1.5
    runtime = build_runtime(
        _env(tmp_path, IRIS_DEADLINE_MARGIN_MS="10000", IRIS_MAX_CLOCK_SKEW_MS="4000")
    )
    assert runtime.lease_padding_s == 15.0


@pytest.mark.parametrize("name", ["IRIS_DEADLINE_MARGIN_MS", "IRIS_MAX_CLOCK_SKEW_MS"])
def test_a_negative_margin_or_skew_fails_at_startup(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError, match=name):
        build_runtime(_env(tmp_path, **{name: "-1"}))


class _ConflictingJournal(InMemoryJournal):
    @override
    def append(self, session_id: str, *args: Any, **kwargs: Any) -> Any:
        raise IdempotentReplayError(session_id, "lease-token-123")


def _broken_runtime() -> Runtime:
    runtime = make_memory_runtime()
    journal = _ConflictingJournal(clock=runtime.clock.now)
    return replace(runtime, journal=journal)


def test_a_journal_integrity_error_is_a_non_retryable_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    runtime = _broken_runtime()
    event = {
        "op": "drive",
        "session_id": SESSION,
        "input": user_input("hi"),
        "request_id": "req-1",
    }
    with caplog.at_level("ERROR"):
        response = invoke(runtime, event)
    error = as_dict(response["error"])
    assert response["ok"] is False
    assert response["status"] == 500
    assert error["code"] == "journal_integrity"
    assert "retryable" not in response
    assert "lease-token-123" not in str(response)
    assert any("journal integrity" in record.getMessage() for record in caplog.records)


def test_a_wake_hitting_an_integrity_error_is_not_redelivered() -> None:
    integrity: dict[str, object] = {
        "ok": False,
        "status": 500,
        "error": {"code": "journal_integrity"},
    }
    assert not _needs_redelivery(integrity)
    internal: dict[str, object] = {"ok": False, "status": 500, "error": {"code": "internal_error"}}
    assert _needs_redelivery(internal)


def test_a_busy_wake_is_still_redelivered() -> None:
    runtime = make_memory_runtime()
    token = runtime.journal.acquire_lease(SESSION, 60.0, runtime.clock.now())
    event = {"op": "wake", "session_id": SESSION, "wake_id": "wake-1"}
    with pytest.raises(WakeRetryError):
        entrypoint(event, FakeContext(), runtime=runtime)
    runtime.journal.release_lease(SESSION, token)
