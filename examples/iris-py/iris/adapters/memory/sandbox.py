"""Deterministic fake sandboxes that interpret a tiny line-based program.

Script format (one host call per line, blank lines and `#` comments ignored):

    tools.call {"name": "sap.get_order", "args": {"order_id": "1"}}
    tools.search {"query": "sap"}
    stdout hello from the script
    raise boom

The sandbox calls `bridge.call(fn, args)` sequentially. A ParkExecutionError
becomes `Parked` (with a program-counter snapshot when supports_snapshot), and an
AbortPassError is never caught: it propagates out of execute() exactly as the
Sandbox contract requires.
"""

import json
from contextlib import AbstractContextManager
from types import TracebackType
from typing import Any, override

from iris.core.errors import ParkExecutionError
from iris.core.protocols import HostBridge
from iris.core.types import (
    Completed,
    Failed,
    Parked,
    SandboxContext,
    SandboxResult,
)


class FakeSandboxSession:
    """One disposable interpreter over the line-based program."""

    def __init__(self, context: SandboxContext, *, supports_snapshot: bool) -> None:
        """Create a session; `context` is accepted but needs no resources."""
        self._supports_snapshot = supports_snapshot
        self._context = context

    def execute(
        self, code: str, bridge: HostBridge, state_blob: bytes | None = None
    ) -> SandboxResult:
        """Interpret the program from line 0 (or the snapshot program counter)."""
        lines = [
            line for line in code.splitlines() if line.strip() and not line.lstrip().startswith("#")
        ]
        start = 0
        if state_blob is not None:
            start = int(state_blob.decode("ascii"))
        results: list[Any] = []
        stdout: list[str] = []
        for index in range(start, len(lines)):
            line = lines[index].strip()
            if line.startswith("raise "):
                return Failed(error=line.removeprefix("raise ").strip(), stdout="\n".join(stdout))
            if line.startswith("stdout "):
                stdout.append(line.removeprefix("stdout "))
                continue
            try:
                result = _host_call(bridge, line)
            except ParkExecutionError as exc:
                blob = str(index).encode("ascii") if self._supports_snapshot else None
                return Parked(
                    pending_call=exc.pending_call, state_blob=blob, stdout="\n".join(stdout)
                )
            results.append(result)
        return Completed(output=results, stdout="\n".join(stdout))

    def close(self) -> None:
        """Nothing to release: the interpreter holds no state between passes."""


def _host_call(bridge: HostBridge, line: str) -> object:
    """Parse `fn_name <json>` and route it through the bridge."""
    name, _, raw = line.partition(" ")
    args = json.loads(raw) if raw.strip() else {}
    if not isinstance(args, dict):
        msg = f"host call arguments must be an object: {line!r}"
        raise TypeError(msg)
    return bridge.call(name, args)


class _SessionManager(AbstractContextManager[FakeSandboxSession]):
    """Context manager returned by FakeSandbox.open()."""

    def __init__(self, session: FakeSandboxSession) -> None:
        self._session = session

    @override
    def __enter__(self) -> FakeSandboxSession:
        return self._session

    @override
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._session.close()


class FakeSandbox:
    """Non-snapshot fake sandbox for core tests (no Monty dependency)."""

    supports_snapshot = False

    def open(self, context: SandboxContext) -> AbstractContextManager[FakeSandboxSession]:
        """Open a disposable session."""
        return _SessionManager(
            FakeSandboxSession(context, supports_snapshot=self.supports_snapshot)
        )


class SnapshotFakeSandbox(FakeSandbox):
    """Snapshot-capable fake sandbox: approval resume continues at the parked line."""

    supports_snapshot = True
