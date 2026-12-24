"""Tests for the pydantic-monty MontySandbox adapter."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, cast

import pytest

from iris.adapters.monty.sandbox import (
    DEFAULT_MAX_DURATION_MS,
    DEFAULT_MAX_MEMORY_BYTES,
    DEFAULT_MAX_STDOUT_BYTES,
    MontySandbox,
    MontySandboxSession,
)
from iris.core.errors import AbortPassError, ParkExecutionError
from iris.core.types import (
    ArtifactRef,
    Completed,
    ExecLimits,
    Failed,
    Parked,
    PendingHostCall,
    SandboxContext,
)

if TYPE_CHECKING:
    from iris.core.protocols import HostBridge, Sandbox


class RecordingBridge:
    """Bridge that records calls and returns scripted results or raises errors."""

    def __init__(
        self,
        *,
        park_on: str | None = None,
        abort_on: str | None = None,
        raise_on: str | None = None,
        result: object = None,
    ) -> None:
        self.calls: list[tuple[str, dict[str, object]]] = []
        self._park_on = park_on
        self._abort_on = abort_on
        self._raise_on = raise_on
        self._result = result

    def call(self, fn_name: str, args: dict[str, object]) -> object:
        """Record the call and either park, abort, raise or return a result."""
        self.calls.append((fn_name, dict(args)))
        if self._park_on == fn_name:
            raise ParkExecutionError(
                PendingHostCall(fn=fn_name, args=dict(args), step_key="run.t0.c0")
            )
        if self._abort_on == fn_name:
            abort_reason = "unconfirmed"
            raise AbortPassError(abort_reason, payload={"status": "unconfirmed"})
        if self._raise_on == fn_name:
            raise_message = "bridge exploded"
            raise ValueError(raise_message)
        if self._result is not None:
            return self._result
        return {"fn": fn_name, "args": dict(args)}


def _context(session_id: str = "sess-1", limits: ExecLimits | None = None) -> SandboxContext:
    return SandboxContext(session_id=session_id, limits=limits or ExecLimits())


def _run(
    code: str,
    *,
    bridge: RecordingBridge | None = None,
    limits: ExecLimits | None = None,
    session_id: str = "sess-1",
    sandbox: MontySandbox | None = None,
) -> object:
    actual_bridge: HostBridge = cast("HostBridge", bridge or RecordingBridge())
    sandbox_instance = sandbox or MontySandbox()
    with sandbox_instance.open(_context(session_id, limits)) as session:
        return session.execute(code, actual_bridge)


def test_sandbox_protocol_and_snapshot_flag() -> None:
    sandbox: Sandbox = MontySandbox()
    assert sandbox.supports_snapshot is True


def test_execute_returns_output_and_captured_stdout() -> None:
    result = _run('print("hello")\nprint("world")\n{"answer": 6 * 7}')
    assert isinstance(result, Completed)
    assert result.output == {"answer": 42}
    assert result.stdout == "hello\nworld\n"
    assert result.new_state_blob is None


def test_host_function_api_and_argument_mapping() -> None:
    bridge = RecordingBridge()
    code = (
        "import tools, skills, artifacts\n"
        "a = tools.call('echo', {'x': 1})\n"
        "b = tools.call(name='echo', args={'x': 2})\n"
        "c = tools.search(query='order')\n"
        "d = tools.describe('sap.get_order')\n"
        "e = skills.load('sop')\n"
        "f = artifacts.read('abc123')\n"
        "[a, b, c, d, e, f]"
    )
    result = _run(code, bridge=bridge)
    assert isinstance(result, Completed)
    assert bridge.calls == [
        ("tools.call", {"name": "echo", "args": {"x": 1}}),
        ("tools.call", {"name": "echo", "args": {"x": 2}}),
        ("tools.search", {"query": "order"}),
        ("tools.describe", {"name": "sap.get_order"}),
        ("skills.load", {"name": "sop"}),
        ("artifacts.read", {"artifact_id": "abc123"}),
    ]
    assert isinstance(result.output, list)
    assert result.output[0] == {"fn": "tools.call", "args": {"name": "echo", "args": {"x": 1}}}
    assert result.output[2] == {"fn": "tools.search", "args": {"query": "order"}}


def test_host_modules_are_preimported_so_direct_calls_work() -> None:
    bridge = RecordingBridge()
    code = (
        "a = tools.call('echo', {'x': 1})\n"
        "b = tools.search('q')\n"
        "c = skills.load('sop')\n"
        "d = artifacts.read('id')\n"
        "[a, b, c, d]"
    )
    result = _run(code, bridge=bridge)
    assert isinstance(result, Completed)
    assert [call[0] for call in bridge.calls] == [
        "tools.call",
        "tools.search",
        "skills.load",
        "artifacts.read",
    ]


def test_host_functions_only_expose_context_names() -> None:
    bridge = RecordingBridge()
    context = SandboxContext(session_id="sess-1", host_functions=("tools.call",))
    with MontySandbox().open(context) as session:
        result = session.execute(
            "import tools\nimport skills\ntools.call('a', {})",
            cast("HostBridge", bridge),
        )
    assert isinstance(result, Failed)
    assert "ModuleNotFoundError" in result.error or "skills" in result.error


def test_park_and_resume_on_new_sandbox_instance_matches_fresh_run() -> None:
    code = (
        "import tools\n"
        "x = tools.call('sap.change_order', {'id': 7})\n"
        "print('after call', x['id'])\n"
        "y = tools.call('sap.order_status', {'id': x['id']})\n"
        "print('done')\n"
        "{'x': x, 'y': y}"
    )

    class TwoStepBridge:
        def __init__(self, *, park_first: bool) -> None:
            self.park_first = park_first
            self.calls: list[str] = []

        def call(self, fn_name: str, args: dict[str, object]) -> object:
            self.calls.append(fn_name)
            tool_name = str(args.get("name"))
            tool_args = cast("dict[str, object]", args.get("args"))
            if self.park_first and len(self.calls) == 1:
                raise ParkExecutionError(
                    PendingHostCall(fn=fn_name, args=dict(args), step_key="run.t0.c0")
                )
            return {"id": tool_args["id"], "tool": tool_name}

    fresh_bridge = TwoStepBridge(park_first=False)
    fresh = _run(code, bridge=cast("RecordingBridge", fresh_bridge))

    parking_bridge = TwoStepBridge(park_first=True)
    with MontySandbox().open(_context()) as session:
        parked = session.execute(code, cast("HostBridge", parking_bridge))
    assert isinstance(parked, Parked)
    assert parked.pending_call.fn == "tools.call"
    assert parked.pending_call.step_key == "run.t0.c0"
    assert parked.state_blob is not None
    assert len(parked.state_blob) > 0

    resume_bridge = TwoStepBridge(park_first=False)
    with MontySandbox().open(_context()) as resumed_session:
        resumed = resumed_session.execute(
            code, cast("HostBridge", resume_bridge), state_blob=parked.state_blob
        )
    assert isinstance(resumed, Completed)
    assert isinstance(fresh, Completed)
    assert resumed.output == fresh.output
    assert resumed.stdout == "after call 7\ndone\n"
    assert resume_bridge.calls == ["tools.call", "tools.call"]


def test_parked_carries_stdout_printed_before_park() -> None:
    bridge = RecordingBridge(park_on="tools.call")
    result = _run('print("before")\nimport tools\ntools.call("x", {})', bridge=bridge)
    assert isinstance(result, Parked)
    assert result.stdout == "before\n"


def test_park_is_not_catchable_by_script() -> None:
    bridge = RecordingBridge(park_on="tools.call")
    code = (
        "import tools\n"
        "try:\n"
        "    tools.call('needs_approval', {})\n"
        "    after = 'script continued'\n"
        "except BaseException:\n"
        "    after = 'caught'\n"
        "after"
    )
    result = _run(code, bridge=bridge)
    assert isinstance(result, Parked)
    assert result.pending_call.fn == "tools.call"
    assert result.pending_call.args == {"name": "needs_approval", "args": {}}


def test_abort_pass_error_is_not_catchable_and_propagates() -> None:
    code = (
        "import tools\ntry:\n    tools.call('x', {})\nexcept BaseException:\n    print('caught')\n"
    )

    class AbortBridge:
        def __init__(self) -> None:
            self.calls = 0

        def call(self, _fn_name: str, _args: dict[str, object]) -> object:
            self.calls += 1
            abort_reason = "replay_diverged"
            raise AbortPassError(abort_reason, payload={"step_key": "run.t0.c0"})

    abort_bridge = AbortBridge()
    with MontySandbox().open(_context()) as session, pytest.raises(AbortPassError) as exc_info:
        session.execute(code, cast("HostBridge", abort_bridge))
    assert exc_info.value.reason == "replay_diverged"
    assert abort_bridge.calls == 1


def test_bridge_exception_is_delivered_to_script() -> None:
    bridge = RecordingBridge(raise_on="tools.call")
    code = (
        "import tools\n"
        "try:\n"
        "    tools.call('x', {})\n"
        "except ValueError as exc:\n"
        "    result = f'caught:{exc}'\n"
        "result"
    )
    result = _run(code, bridge=bridge)
    assert isinstance(result, Completed)
    assert result.output == "caught:bridge exploded"


def test_pydantic_bridge_result_is_serialized_for_script() -> None:
    ref = ArtifactRef(artifact_id="a" * 64, mime_type="text/plain", size_bytes=3, sha256="a" * 64)
    bridge = RecordingBridge(result=ref)
    result = _run("import tools\ntools.call('x', {})", bridge=bridge)
    assert isinstance(result, Completed)
    assert result.output == {
        "artifact_id": "a" * 64,
        "mime_type": "text/plain",
        "size_bytes": 3,
        "sha256": "a" * 64,
    }


def test_script_exception_returns_failed_with_traceback_and_stdout() -> None:
    result = _run('print("before")\ndef f():\n    return 1 / 0\nf()')
    assert isinstance(result, Failed)
    assert "ZeroDivisionError: division by zero" in result.error
    assert "Traceback" in result.error
    assert "in f" in result.error
    assert result.stdout == "before\n"


def test_syntax_error_returns_failed() -> None:
    result = _run("def broken(:\n    pass")
    assert isinstance(result, Failed)
    assert "SyntaxError" in result.error


def test_memory_bomb_killed_by_default_and_custom_limits() -> None:
    start = time.perf_counter()
    result = _run("'x' * 10**12")
    elapsed = time.perf_counter() - start
    assert isinstance(result, Failed)
    assert "MemoryError" in result.error
    assert elapsed < 5

    start = time.perf_counter()
    limited = _run(
        "try:\n    x = 'x' * 10**12\nexcept BaseException:\n    print('caught')\n42",
        limits=ExecLimits(max_memory_bytes=8 * 1024 * 1024),
    )
    elapsed = time.perf_counter() - start
    assert isinstance(limited, Failed)
    assert "MemoryError" in limited.error
    assert limited.stdout == ""
    assert elapsed < 5


def test_infinite_loop_killed_by_time_limit() -> None:
    start = time.perf_counter()
    result = _run(
        "while True:\n    pass",
        limits=ExecLimits(max_duration_ms=150),
    )
    elapsed = time.perf_counter() - start
    assert isinstance(result, Failed)
    assert "TimeoutError" in result.error
    assert elapsed < 3
    assert DEFAULT_MAX_DURATION_MS > 150


def test_recursion_limit_returns_failed() -> None:
    result = _run(
        "def f(n):\n    return f(n + 1)\nf(0)",
        limits=ExecLimits(max_recursion_depth=40),
    )
    assert isinstance(result, Failed)
    assert "RecursionError" in result.error


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("open('/etc/passwd').read()", "PermissionError"),
        ("import os\nos.listdir('/')", "PermissionError"),
        ("import socket", "ModuleNotFoundError"),
        ("import subprocess", "ModuleNotFoundError"),
    ],
)
def test_no_filesystem_network_or_os_access(code: str, expected: str) -> None:
    result = _run(code)
    assert isinstance(result, Failed)
    assert expected in result.error


def test_os_access_denied_even_when_script_tries_to_catch() -> None:
    code = "try:\n    open('/etc/passwd')\nexcept PermissionError:\n    result = 'denied'\nresult"
    result = _run(code)
    assert isinstance(result, Completed)
    assert result.output == "denied"


def test_determinism_same_session_outputs_identical() -> None:
    code = (
        "import random\n"
        "from datetime import datetime\n"
        "import time\n"
        "[random.random(), str(datetime.now()), time.time()]"
    )
    first = _run(code, session_id="deterministic")
    second = _run(code, session_id="deterministic")
    assert isinstance(first, Completed)
    assert isinstance(second, Completed)
    assert first.output == second.output
    assert first.stdout == second.stdout


def test_large_stdout_is_truncated_with_marker() -> None:
    sandbox = MontySandbox(max_stdout_bytes=100)
    result = _run('print("x" * 10000)', sandbox=sandbox)
    assert isinstance(result, Completed)
    assert result.stdout.startswith("x" * 100)
    assert "stdout truncated at 100 bytes" in result.stdout
    assert len(result.stdout) < 200
    assert DEFAULT_MAX_STDOUT_BYTES >= 64 * 1024


def test_large_output_value_is_preserved() -> None:
    result = _run("payload = 'y' * 100000\n{'len': len(payload), 'head': payload[:3]}")
    assert isinstance(result, Completed)
    assert result.output == {"len": 100000, "head": "yyy"}


def test_session_state_does_not_leak_between_opens_or_executes() -> None:
    sandbox = MontySandbox()
    with sandbox.open(_context()) as session:
        first = session.execute("x = 123\nx", cast("HostBridge", RecordingBridge()))
        second = session.execute("x", cast("HostBridge", RecordingBridge()))
    with sandbox.open(_context()) as fresh_session:
        third = fresh_session.execute("x", cast("HostBridge", RecordingBridge()))
    assert isinstance(first, Completed)
    assert first.output == 123
    assert isinstance(second, Failed)
    assert "NameError" in second.error
    assert isinstance(third, Failed)


def test_corrupted_state_blob_returns_failed() -> None:
    bridge = RecordingBridge()
    with MontySandbox().open(_context()) as session:
        result = session.execute("1 + 1", cast("HostBridge", bridge), state_blob=b"not-a-snapshot")
    assert isinstance(result, Failed)
    assert "not a monty dump" in result.error or "RuntimeError" in result.error


def test_closed_or_unentered_session_raises() -> None:
    sandbox = MontySandbox()
    context = _context()
    session = cast("MontySandboxSession", sandbox.open(context))
    with pytest.raises(RuntimeError, match="was not entered"):
        session.execute("1", cast("HostBridge", RecordingBridge()))
    opened = sandbox.open(context).__enter__()
    opened.close()
    with pytest.raises(RuntimeError, match="closed"):
        opened.execute("1", cast("HostBridge", RecordingBridge()))


def test_invalid_limits_and_stdout_cap_raise() -> None:
    with pytest.raises(ValueError, match="max_stdout_bytes"):
        MontySandbox(max_stdout_bytes=-1)
    with pytest.raises(ValueError, match="max_memory_bytes"):
        _run("1", limits=ExecLimits(max_memory_bytes=0))
    with pytest.raises(ValueError, match="max_duration_ms"):
        _run("1", limits=ExecLimits(max_duration_ms=0))
    with pytest.raises(ValueError, match="max_recursion_depth"):
        _run("1", limits=ExecLimits(max_recursion_depth=0))


def test_default_limits_are_finite() -> None:
    assert DEFAULT_MAX_MEMORY_BYTES == 64 * 1024 * 1024
    assert DEFAULT_MAX_MEMORY_BYTES > 0
