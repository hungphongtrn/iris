"""A pass ends at the invocation deadline, and errors name the script's own lines."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest

from iris.adapters.memory import chat_response, execute_call
from iris.adapters.monty.sandbox import MontySandbox
from iris.core.types import Failed, ResumeDelay, SandboxContext, TurnParked, UserMessage
from tests.support import DEFAULT_PRINCIPAL, make_harness

if TYPE_CHECKING:
    from collections.abc import Generator

    from iris.adapters.monty.forked import _Helper

_START = datetime(2026, 12, 23, tzinfo=UTC)


class _SlowHost:
    """A bridge whose `slow` call takes an hour of the injected clock."""

    def __init__(self) -> None:
        self.moment = _START
        self.calls: list[str] = []

    def now(self) -> datetime:
        return self.moment

    def call(self, fn_name: str, args: dict[str, object]) -> object:
        name = str(args.get("name", fn_name))
        self.calls.append(name)
        if name == "slow":
            self.moment += timedelta(hours=1)
        if name == "broken":
            self.moment += timedelta(hours=1)
            msg = "the tool broke"
            raise ValueError(msg)
        return "ok"


def _run(code: str, host: _SlowHost | _Shop, deadline_s: float | None = None) -> object:
    deadline = None
    if deadline_s is not None:
        deadline = (_START + timedelta(seconds=deadline_s)).isoformat()
    context = SandboxContext(session_id="s", deadline_at=deadline)
    with MontySandbox(now=host.now).open(context) as session:
        return session.execute(code, host)


@pytest.fixture(params=[False, True], ids=["in-process", "forked-helper"])
def forked(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Generator[bool]:
    helpers: list[_Helper] = []
    if request.param:
        monkeypatch.setattr("iris.adapters.monty.sandbox._inherited_runtime", lambda: True)
        monkeypatch.setattr("iris.adapters.monty.forked._idle", helpers)
    yield bool(request.param)
    # An idle helper left behind would serve the next test's pass.
    for helper in helpers:
        helper.kill()


@pytest.mark.usefixtures("forked")
@pytest.mark.parametrize(
    "first",
    [
        'tools.call("slow", {})',
        'try:\n    tools.call("broken", {})\nexcept BaseException:\n    pass',
    ],
)
def test_a_script_does_not_go_on_after_a_host_call_that_passed_the_deadline(first: str) -> None:
    host = _SlowHost()

    result = _run(f'print("before")\n{first}\ntools.call("next", {{}})', host, deadline_s=30)

    assert isinstance(result, Failed), result
    assert "deadline" in result.error
    assert result.stdout == "before\n"
    assert "next" not in host.calls


@pytest.mark.usefixtures("forked")
def test_a_script_with_time_left_goes_on() -> None:
    host = _SlowHost()

    result = _run('tools.call("slow", {})\ntools.call("next", {})', host, deadline_s=7200)

    assert not isinstance(result, Failed), result
    assert host.calls == ["slow", "next"]


@pytest.mark.usefixtures("forked")
@pytest.mark.parametrize(
    ("code", "line"),
    [
        ("raise ValueError('x')", 1),
        ('a = 1\nb = tools.call("next", {})\nraise ValueError(b)', 3),
        ("a = 1\nb = (", 2),
    ],
)
def test_an_error_names_the_line_of_the_script(code: str, line: int) -> None:
    result = _run(code, _SlowHost())

    assert isinstance(result, Failed), result
    assert f", line {line}" in result.error


class _Shop:
    """A bridge on an injected clock: `ship` takes an hour, `broken` raises."""

    def __init__(self) -> None:
        self.moment = _START

    def now(self) -> datetime:
        return self.moment

    def call(self, fn_name: str, args: dict[str, object]) -> object:
        name = str(args.get("name", fn_name))
        if name == "broken":
            msg = "the tool broke"
            raise ValueError(msg)
        if name == "ship":
            self.moment += timedelta(hours=1)
            return "x" * 2000
        return {"receipt": f"R-{name}"}


@pytest.mark.usefixtures("forked")
def test_a_stopped_script_says_which_tool_calls_had_completed() -> None:
    code = (
        'tools.search("pay")\n'
        'tools.call("pay", {})\n'
        'try:\n    tools.call("broken", {})\nexcept ValueError:\n    pass\n'
        f'tools.call("{"n" * 300}", {{}})\n'
        'tools.call("ship", {})'
    )

    result = _run(code, _Shop(), deadline_s=30)

    assert isinstance(result, Failed), result
    head, _, listed = result.error.partition("check before you repeat one: ")
    assert head == (
        "deadline passed during a host call; the script was stopped. "
        "Tool calls that had returned, so "
    )
    pay, long, ship = listed.split("; ")
    assert long.startswith("n" * 128 + " -> ")
    assert pay == 'pay -> {"receipt":"R-pay"}'
    assert ship.startswith('ship -> "xxx')
    assert ship.endswith("x...[truncated]")
    assert len(ship) < 530


def test_the_model_is_told_of_a_tool_call_that_crossed_the_deadline() -> None:
    code = 'tools.call("pay", {})'
    harness = make_harness(
        [chat_response(tool_calls=[execute_call("c1", code)]), chat_response(content="done")]
    )
    harness.sandbox = MontySandbox(now=harness.clock.now)
    harness.deadline_at = harness.clock.now() + timedelta(seconds=10)

    def pay(_args: object, _ctx: object) -> object:
        harness.clock.advance(11)
        return {"receipt": "R-1"}

    harness.add_tool("pay", pay, replay="unsafe")
    paused = harness.drive("s", UserMessage(principal=DEFAULT_PRINCIPAL, text="pay once"))
    assert isinstance(paused, TurnParked), paused
    harness.deadline_at = None
    harness.drive("s", ResumeDelay(wake_id=paused.wake_id))

    told = harness.model.requests[-1].messages[-1]
    assert told.role == "tool"
    assert 'pay -> {"receipt":"R-1"}' in (told.content or "").replace("\\", "")
