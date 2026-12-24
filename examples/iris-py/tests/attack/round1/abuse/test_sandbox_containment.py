"""Sandbox containment regressions that currently hold (not findings).

These pin the properties an attacker tried to break in round 1: control
exceptions never reach script code, OS access is denied, and the Monty resource
limits turn memory/CPU/recursion/suspension bombs into a Failed result instead
of a host crash.
"""

from typing import Any

import pytest

from iris.adapters.monty.sandbox import MontySandbox
from iris.core.errors import AbortPassError, ParkExecutionError
from iris.core.types import (
    Completed,
    ExecLimits,
    Failed,
    Parked,
    PendingHostCall,
    SandboxContext,
)


class _Bridge:
    """Minimal HostBridge whose behaviour is chosen per test."""

    def __init__(self, mode: str = "ok") -> None:
        self.mode = mode
        self.calls = 0
        self.last_call: tuple[str, dict[str, Any]] | None = None

    def call(self, fn_name: str, args: dict[str, Any]) -> object:
        self.calls += 1
        self.last_call = (fn_name, args)
        if self.mode == "abort":
            reason = "unconfirmed"
            raise AbortPassError(reason, {"status": "unconfirmed"})
        if self.mode == "park":
            raise ParkExecutionError(
                PendingHostCall(fn="tools.call", args={"name": "t", "args": {}}, step_key="r.t0.c0")
            )
        return {"ok": True}


def _execute(code: str, bridge: _Bridge, limits: ExecLimits | None = None) -> object:
    with MontySandbox().open(
        SandboxContext(session_id="s1", limits=limits or ExecLimits())
    ) as session:
        return session.execute(code, bridge)


def test_abort_error_is_not_catchable_by_the_script() -> None:
    """A script wrapping the host call in except BaseException must not see AbortPassError."""
    code = "try:\n    tools.call('t', {})\nexcept BaseException:\n    print('caught')\n"
    with pytest.raises(AbortPassError):
        _execute(code, _Bridge("abort"))


def test_park_error_returns_parked_instead_of_reaching_the_script() -> None:
    """ParkExecutionError must become a Parked result, never a script exception."""
    code = "try:\n    tools.call('t', {})\nexcept BaseException:\n    print('caught')\n"
    result = _execute(code, _Bridge("park"))
    assert isinstance(result, Parked)
    assert "caught" not in result.stdout


def test_os_filesystem_access_is_denied() -> None:
    """os.path.exists must be blocked by the OS policy like open()/stat()."""
    result = _execute("import os\nprint(os.path.exists('/etc/passwd'))", _Bridge())
    assert isinstance(result, Failed)
    assert "PermissionError" in result.error


@pytest.mark.parametrize(
    ("code", "limits"),
    [
        ("x = 'a' * (200 * 1024 * 1024)", ExecLimits()),
        ("def f(n):\n    return f(n + 1)\nf(0)", ExecLimits()),
        ("while True:\n    pass", ExecLimits(max_duration_ms=300)),
        (
            "i = 0\nwhile i < 2000:\n    tools.search('x')\n    i += 1",
            ExecLimits(max_duration_ms=5000),
        ),
    ],
    ids=["memory-bomb", "recursion", "infinite-loop", "suspension-flood"],
)
def test_resource_bombs_fail_cleanly(code: str, limits: ExecLimits) -> None:
    """Memory, recursion, time and suspension bombs must return Failed, not raise."""
    result = _execute(code, _Bridge(), limits)
    assert isinstance(result, Failed)


def test_deeply_nested_output_is_capped_by_monty() -> None:
    """A nested container bomb comes back as plain capped data, not a host recursion."""
    result = _execute("x = []\nfor i in range(100000):\n    x = [x]\nx", _Bridge())
    assert isinstance(result, Completed)
