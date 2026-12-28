"""What a host call or a model hook raised is not lost, whatever caught it on the way."""

from __future__ import annotations

import contextlib
from contextlib import nullcontext
from datetime import UTC, datetime
from typing import TYPE_CHECKING, override

import pytest

from iris.adapters.memory import (
    InMemoryJournal,
    MockModelClient,
    chat_response,
    execute_call,
)
from iris.adapters.monty.sandbox import MontySandbox
from iris.adapters.postgres import TransientStoreError
from iris.core.errors import LeaseError, ModelCallError
from iris.core.types import (
    Completed,
    ExecuteResultRecord,
    SessionBusy,
    StepCompleted,
    StepUnconfirmed,
    TextDelta,
    ToolParked,
    TurnDone,
    TurnFailedRecord,
    TurnParked,
    UserMessage,
)
from tests.support import DEFAULT_PRINCIPAL, Harness, SimulatedCrashError, crash_once, make_harness

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

    from iris.adapters.memory.model import Step
    from iris.core.protocols import HostBridge, ModelResult
    from iris.core.types import (
        AppendResult,
        ChatRequest,
        ClientStreamEvent,
        JournalRecord,
        LeaseToken,
        SandboxContext,
    )


_START = datetime(2026, 12, 23, tzinfo=UTC)
"""The harness clock's time, so that a lease of a custom journal does not expire."""


def _user() -> UserMessage:
    return UserMessage(principal=DEFAULT_PRINCIPAL, text="go", message_id="m1")


def _turn(code: str = "x") -> list[Step]:
    return [chat_response(tool_calls=[execute_call("c1", code)]), chat_response(content="done")]


class _Flaky(InMemoryJournal):
    """A journal whose first append that `fails` picks raises `error`."""

    def __init__(
        self,
        error: Exception,
        fails: Callable[[list[JournalRecord], list[ClientStreamEvent]], bool],
    ) -> None:
        super().__init__(clock=lambda: _START)
        self._error: Exception | None = error
        self._fails = fails

    @override
    def append(
        self,
        session_id: str,
        expected_offset: int,
        lease_token: LeaseToken,
        idempotency_key: str,
        records: list[JournalRecord],
        stream_events: list[ClientStreamEvent] | None = None,
    ) -> AppendResult:
        error = self._error
        if error is not None and self._fails(records, stream_events or []):
            self._error = None
            raise error
        return super().append(
            session_id, expected_offset, lease_token, idempotency_key, records, stream_events
        )


_PAY_TWICE = """
try:
    r = tools.call("pay", {})
except Exception:
    r = tools.call("pay", {})
r
"""


@pytest.mark.parametrize("forked", [False, True])
def test_a_store_error_the_script_caught_still_fails_the_drive(
    monkeypatch: pytest.MonkeyPatch, *, forked: bool
) -> None:
    if forked:
        monkeypatch.setattr("iris.adapters.monty.sandbox._inherited_runtime", lambda: True)
    journal = _Flaky(
        TransientStoreError("store is away"),
        lambda records, _: any(isinstance(r, StepCompleted) for r in records),
    )
    harness = make_harness(_turn(_PAY_TWICE), sandbox=MontySandbox(), journal=journal)
    harness.add_tool("pay", lambda _args, _ctx: "paid")

    with pytest.raises(TransientStoreError):
        harness.drive("s1", _user())
    assert harness.call_counts == {"pay": 1}

    assert isinstance(harness.drive("s1", _user()), TurnDone)
    assert harness.call_counts == {"pay": 1}
    assert len(harness.records_of("s1", StepUnconfirmed)) == 1


class _Scripted:
    """A sandbox that runs one function per pass and reports it as completed."""

    supports_snapshot = False

    def __init__(self, *passes: Callable[[HostBridge], object]) -> None:
        self._passes = list(passes)
        self.bridge: HostBridge | None = None

    def open(self, context: SandboxContext) -> AbstractContextManager[_Scripted]:
        del context
        return nullcontext(self)

    def close(self) -> None:
        """Nothing to release."""

    def execute(self, code: str, bridge: HostBridge, state_blob: bytes | None = None) -> Completed:
        del code, state_blob
        self.bridge = bridge
        return Completed(output=self._passes.pop(0)(bridge), stdout="")


def _call(bridge: HostBridge, tool: str) -> object:
    return bridge.call("tools.call", {"name": tool, "args": {}})


def _swallowing(*tools: str) -> Callable[[HostBridge], object]:
    def run(bridge: HostBridge) -> object:
        for tool in tools:
            with contextlib.suppress(BaseException):
                _call(bridge, tool)
        return "carried on"

    return run


def _harness(sandbox: _Scripted, *tools: str) -> Harness:
    harness = make_harness(_turn(), sandbox=sandbox)
    for tool in tools:
        harness.add_tool(tool, lambda _args, _ctx: "ok", replay="safe")
    return harness


def test_a_divergence_the_sandbox_swallowed_still_ends_the_pass() -> None:
    sandbox = _Scripted(lambda bridge: _call(bridge, "a"), _swallowing("b", "a"))
    harness = _harness(sandbox, "a", "b")
    with pytest.raises(SimulatedCrashError):
        harness.drive("s1", _user(), crash_once("before_step.completed"))

    harness.drive("s1", _user())

    assert [r.status for r in harness.records_of("s1", ExecuteResultRecord)] == ["replay_diverged"]
    assert harness.call_counts == {"a": 1}


def test_a_park_the_sandbox_swallowed_still_parks_and_nothing_runs_after_it() -> None:
    harness = _harness(_Scripted(_swallowing("danger", "a")), "a")
    harness.add_tool("danger", lambda _args, _ctx: "ok", approval="required")

    outcome = harness.drive("s1", _user())

    assert isinstance(outcome, TurnParked)
    assert [r.tool for r in harness.records_of("s1", ToolParked)] == ["danger"]
    assert harness.call_counts == {}


def test_a_cancel_the_sandbox_swallowed_still_ends_the_run_there() -> None:
    harness = _harness(_Scripted(_swallowing("stop", "a")), "a")
    harness.add_tool(
        "stop",
        lambda _args, ctx: harness.journal.request_cancel(
            "s1", ctx.correlation_id.partition(".")[0]
        ),
    )

    outcome = harness.drive("s1", _user())

    assert outcome == TurnDone(stop_reason="cancelled", session_id="s1")
    assert [r.status for r in harness.records_of("s1", ExecuteResultRecord)] != ["ok"]
    assert harness.call_counts == {"stop": 1}


def test_the_bridge_takes_no_call_after_the_script_is_over() -> None:
    sandbox = _Scripted(lambda _bridge: None)
    harness = _harness(sandbox, "a")
    harness.drive("s1", _user())
    assert sandbox.bridge is not None

    with pytest.raises(RuntimeError):
        _call(sandbox.bridge, "a")
    assert harness.call_counts == {}


class _Carrying(MockModelClient):
    """A client that survives whatever its hooks raise."""

    def __init__(self, *, then_fails: bool) -> None:
        super().__init__([chat_response(content="Hello")])
        self._then_fails = then_fails
        self.raised: list[Exception] = []

    @override
    def complete(
        self,
        request: ChatRequest,
        on_text: Callable[[str], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> ModelResult:
        assert on_text is not None
        assert cancelled is not None
        for hook in (lambda: on_text("Hel"), lambda: on_text("lo"), cancelled):
            try:
                hook()
            except Exception as exc:  # noqa: BLE001
                self.raised.append(exc)
        if self._then_fails:
            msg = "closed"
            raise ModelCallError(msg, retryable=False)
        return super().complete(request)


@pytest.mark.parametrize("then_fails", [False, True])
def test_a_lease_lost_inside_a_hook_is_not_lost_with_the_client(*, then_fails: bool) -> None:
    lost = LeaseError("taken over")
    journal = _Flaky(lost, lambda _, events: any(isinstance(e, TextDelta) for e in events))
    model = _Carrying(then_fails=then_fails)
    harness = make_harness(model=model, journal=journal)

    outcome = harness.drive("s1", _user())

    assert outcome == SessionBusy(session_id="s1", reason="lease_lost")
    assert model.raised == [lost, lost, lost]
    assert not harness.records_of("s1", TurnFailedRecord)


class _UnreleasableJournal(InMemoryJournal):
    def __init__(self) -> None:
        super().__init__(clock=lambda: _START)

    @override
    def release_lease(self, session_id: str, lease_token: LeaseToken) -> None:
        msg = "release failed"
        raise TransientStoreError(msg)


def test_a_failed_release_does_not_replace_the_outcome() -> None:
    harness = make_harness([chat_response(content="done")], journal=_UnreleasableJournal())

    assert isinstance(harness.drive("s1", _user()), TurnDone)


def test_a_failed_release_does_not_replace_the_error_on_its_way() -> None:
    harness = make_harness(_turn(), sandbox=_Scripted(_crash), journal=_UnreleasableJournal())

    with pytest.raises(SimulatedCrashError):
        harness.drive("s1", _user())


def _crash(_bridge: HostBridge) -> object:
    raise SimulatedCrashError
