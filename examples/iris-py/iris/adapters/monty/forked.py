"""Run Monty out of process when this process inherited its runtime through fork().

pydantic-monty drives its workers from a process-global tokio runtime. A forked
child of a process that already used it inherits the runtime's epoll descriptor
but none of its threads: using Monty there deadlocks, and can corrupt the
*parent's* runtime (hangs and segfaults). Such a child must never touch the
library, so each pass is delegated to a freshly exec'd helper interpreter, with
host calls proxied back over a pipe.
"""

from __future__ import annotations

import builtins
import os
import subprocess
import sys
import threading
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from typing import TYPE_CHECKING, cast

from iris.core.errors import AbortPassError, ParkExecutionError
from iris.core.types import Failed

if TYPE_CHECKING:
    from iris.core.protocols import HostBridge
    from iris.core.types import SandboxContext, SandboxResult

STARTUP_ALLOWANCE_S = 20.0
"""Wall-clock slack for a helper's interpreter start on top of the pass limit."""


_BOOT = "from iris.adapters.monty.forked import main; main()"


class DeadlinePassedError(BaseException):
    """A host call came back after `deadline_at`; not an Exception, so no script sees it."""


class _Helper:
    """One helper interpreter and the pipe to it."""

    def __init__(self) -> None:
        self.conn, remote = Pipe()
        with remote:
            self.process = subprocess.Popen(  # noqa: S603  # own interpreter, fixed code
                [sys.executable, "-c", _BOOT, str(remote.fileno())],
                pass_fds=[remote.fileno()],
            )

    def kill(self) -> None:
        """Kill and reap the helper (its monty worker exits on the closed pipe)."""
        self.conn.close()
        self.process.kill()
        self.process.wait()


_idle: list[_Helper] = []
_lock = threading.Lock()


def _forget_in_child() -> None:
    """Drop helpers inherited through fork(); they still belong to the parent."""
    global _lock  # noqa: PLW0603  # the inherited lock may be held
    _lock = threading.Lock()
    for helper in _idle:
        helper.conn.close()
    _idle.clear()


os.register_at_fork(after_in_child=_forget_in_child)


def execute_in_helper(  # noqa: PLR0913  # one pass: context, limits, code, bridge, snapshot
    context: SandboxContext,
    max_stdout_bytes: int,
    timeout_s: float,
    *,
    code: str,
    bridge: HostBridge,
    state_blob: bytes | None,
) -> SandboxResult:
    """Execute one pass in a helper process under a hard per-turn wall-clock limit.

    The helper is reused only after a clean pass; on timeout, crash or any error it
    is killed and reaped.

    Args:
        context: Sandbox context of the pass.
        max_stdout_bytes: Captured-output cap.
        timeout_s: Longest wait for one helper turn (host calls are not counted).
        code: Script to run.
        bridge: Host bridge serving the script's calls in this process.
        state_blob: Snapshot to resume, if any.

    Returns:
        The sandbox result, or Failed when the helper hung or died.

    Raises:
        AbortPassError: The bridge aborted the pass.
    """
    with _lock:
        helper = _idle.pop() if _idle else None
    helper = helper or _Helper()
    clean = False
    try:
        helper.conn.send((context, max_stdout_bytes, code, state_blob))
        while True:
            if not helper.conn.poll(timeout_s + STARTUP_ALLOWANCE_S):
                return Failed(error="sandbox worker timed out", stdout="")
            kind, payload = helper.conn.recv()
            if kind == "call":
                helper.conn.send(_answer(bridge, *payload))
                continue
            clean = True
            if kind == "abort":
                raise AbortPassError(*payload)
            if kind == "done":
                return cast("SandboxResult", payload)
            return Failed(error=str(payload), stdout="")
    except (EOFError, ConnectionError):
        return Failed(error="sandbox worker crashed", stdout="")
    finally:
        if clean:
            with _lock:
                _idle.append(helper)
        else:
            helper.kill()


def _answer(bridge: HostBridge, fn_name: str, args: dict[str, object]) -> tuple[str, object]:
    """Serve one proxied host call."""
    try:
        return "value", bridge.call(fn_name, args)
    except ParkExecutionError as exc:
        return "park", exc.pending_call
    except AbortPassError as exc:
        return "abort", (exc.reason, exc.payload)
    except DeadlinePassedError as exc:
        return "deadline", str(exc)
    except Exception as exc:  # noqa: BLE001  # delivered to script code by the helper
        if type(exc).__module__ == builtins.__name__:
            return "raise", exc
        return "raise", RuntimeError(f"{type(exc).__name__}: {exc}")


class _PipeBridge:
    """Helper-side HostBridge forwarding every call to the parent."""

    def __init__(self, conn: Connection) -> None:
        self._conn = conn

    def call(self, fn_name: str, args: dict[str, object]) -> object:
        """Forward one host call and replay the parent's answer."""
        self._conn.send(("call", (fn_name, args)))
        kind, payload = self._conn.recv()
        if kind == "park":
            raise ParkExecutionError(payload)
        if kind == "abort":
            raise AbortPassError(*payload)
        if kind == "deadline":
            raise DeadlinePassedError(payload)
        if kind == "raise":
            raise payload
        return payload


def _serve(conn: Connection) -> None:
    """Run passes until the parent closes the pipe."""
    from iris.adapters.monty.sandbox import MontySandbox  # noqa: PLC0415  # import cycle

    bridge = _PipeBridge(conn)
    while True:
        try:
            context, max_stdout_bytes, code, state_blob = conn.recv()
        except (EOFError, ConnectionError):
            return
        try:
            with MontySandbox(max_stdout_bytes=max_stdout_bytes).open(context) as session:
                reply = ("done", session.execute(code, bridge, state_blob))
        except AbortPassError as exc:
            reply = ("abort", (exc.reason, exc.payload))
        except Exception as exc:  # noqa: BLE001  # reported to the parent as a failed pass
            reply = ("error", f"{type(exc).__name__}: {exc}")
        conn.send(reply)


def main() -> None:
    """Helper entry point: serve passes on the pipe descriptor given in argv[1]."""
    _serve(Connection(int(sys.argv[1])))
