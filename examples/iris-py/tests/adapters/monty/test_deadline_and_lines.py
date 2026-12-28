"""A pass ends at the invocation deadline, and errors name the script's own lines."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest

from iris.adapters.monty.sandbox import MontySandbox
from iris.core.types import Failed, SandboxContext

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


def _run(code: str, host: _SlowHost, deadline_s: float | None = None) -> object:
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
