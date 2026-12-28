"""pydantic-monty sandbox adapter for durable CodeMode execution.

The sandbox exposes host functions as sandbox-importable modules built from
`SandboxContext.host_functions`:

    import tools
    import skills
    import artifacts

    order = tools.call("sap.get_order", {"order_id": "4711"})
    hits = tools.search("order")
    spec = tools.describe("sap.get_order")
    sop = skills.load("sap_order_change")
    raw = artifacts.read(order["artifact_id"])

Each dotted logical host function `a.b` becomes attribute `b` of module `a`.
Available top-level modules are pre-imported before user code runs, so scripts
can call `tools.call(...)` directly or write `import tools` themselves.
Every host call suspends the Monty VM at a `FunctionSnapshot`; the adapter
forwards it to `HostBridge.call(fn_name, args)` and resumes with the result.
`ParkExecutionError` dumps the suspended VM to bytes and returns `Parked`;
`AbortPassError` propagates out of `execute()` and is never delivered to
script code (the VM is closed without resuming).
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast

from pydantic import BaseModel
from pydantic_monty import (
    ExternalModule,
    FunctionSnapshot,
    Monty,
    MontyComplete,
    MontyCrashedError,
    MontyError,
    MontyRuntimeError,
    MontySyntaxError,
    MontyTypingError,
    NameLookupSnapshot,
    OSPolicy,
    ResourceLimits,
)

from iris.adapters.monty.forked import DeadlinePassedError, execute_in_helper
from iris.core.errors import AbortPassError, ParkExecutionError
from iris.core.types import (
    Completed,
    ExecLimits,
    Failed,
    Parked,
    SandboxContext,
    SandboxResult,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager
    from types import TracebackType
    from typing import Any, Literal, Self

    from pydantic_monty import ExternalResult, SyncSnapshot

    from iris.core.protocols import HostBridge

DEFAULT_MAX_MEMORY_BYTES = 64 * 1024 * 1024
"""Default Monty heap cap (64 MiB) when ExecLimits.max_memory_bytes is unset."""

DEFAULT_MAX_DURATION_MS = 5_000
"""Default wall-time cap per execute pass when ExecLimits.max_duration_ms is unset."""

DEFAULT_MAX_RECURSION_DEPTH = 200
"""Default Monty call-stack cap when ExecLimits.max_recursion_depth is unset."""

DEFAULT_MAX_SUSPENSIONS = 1000
"""Fixed Monty cap on external calls, OS callbacks and lookups per checkout."""

DEFAULT_MAX_STDOUT_BYTES = 64 * 1024
"""Default byte cap on captured print()/stderr output."""

SANDBOX_FIXED_DATETIME = datetime(2026, 1, 1, tzinfo=UTC)
"""Frozen clock exposed to sandbox code so replays are deterministic."""

WORKER_GRACE_S = 2.0
"""Seconds past the duration limit before a silent Monty worker is killed."""

_MIN_DOTTED_PARTS = 2

_LISTED_NAME_CHARS = 128
_LISTED_RESULT_CHARS = 500
"""Caps on one tool call listed in the error of a pass stopped at the deadline."""

_HOST_FUNCTION_PARAMS: dict[str, tuple[str, ...]] = {
    "tools.call": ("name", "args"),
    "tools.search": ("query",),
    "tools.describe": ("name",),
    "skills.load": ("name",),
    "artifacts.read": ("artifact_id",),
}


class _CapturedOutput:
    """Cap captured sandbox stdout/stderr at a byte budget."""

    def __init__(self, max_bytes: int) -> None:
        """Create a capture buffer limited to `max_bytes` UTF-8 bytes."""
        self._max_bytes = max_bytes
        self._chunks: list[str] = []
        self._size = 0
        self._truncated = False

    def feed(self, _stream: Literal["stdout", "stderr"], text: str) -> None:
        """Append one print fragment, truncating once the byte cap is reached."""
        if not text or self._truncated:
            return
        remaining = self._max_bytes - self._size
        encoded = text.encode("utf-8")
        if len(encoded) <= remaining:
            self._chunks.append(text)
            self._size += len(encoded)
            return
        if remaining > 0:
            prefix = encoded[:remaining].decode("utf-8", errors="ignore")
            self._chunks.append(prefix)
        self._size = self._max_bytes
        self._truncated = True

    def render(self) -> str:
        """Return captured text plus a truncation marker when the cap was hit."""
        text = "".join(self._chunks)
        if self._truncated:
            text += f"\n...[stdout truncated at {self._max_bytes} bytes]"
        return text


def _host_stub(*_args: object, **_kwargs: object) -> None:
    """Placeholder callable for ExternalModule attributes (never invoked)."""
    msg = "host functions must be dispatched through the sandbox session"
    raise RuntimeError(msg)


def _to_json_value(value: object) -> object:
    """Convert Pydantic models and Python containers into JSON-native values."""
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_to_json_value(item) for item in value]
    if isinstance(value, dict):
        result: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                msg = f"JSON object keys must be strings, got {type(key).__name__}"
                raise TypeError(msg)
            result[key] = _to_json_value(cast("object", item))
        return result
    msg = f"Unsupported JSON value type: {type(value).__name__}"
    raise TypeError(msg)


def _build_external_modules(host_functions: tuple[str, ...]) -> dict[str, ExternalModule]:
    """Build sandbox module objects from dotted host function names."""
    tree: dict[str, object] = {}
    for dotted in host_functions:
        parts = dotted.split(".")
        if len(parts) < _MIN_DOTTED_PARTS or any(not part.isidentifier() for part in parts):
            msg = f"host function name must be a dotted identifier: {dotted!r}"
            raise ValueError(msg)
        node = tree
        for part in parts[:-1]:
            existing = node.get(part)
            if existing is None:
                child: dict[str, object] = {}
                node[part] = child
                node = child
            elif isinstance(existing, dict):
                node = cast("dict[str, object]", existing)
            else:
                msg = f"host function tree conflict at {dotted!r}"
                raise ValueError(msg)
        leaf = parts[-1]
        if leaf in node:
            msg = f"duplicate host function name: {dotted!r}"
            raise ValueError(msg)
        node[leaf] = _host_stub
    return {name: _module_from_tree(cast("dict[str, object]", node)) for name, node in tree.items()}


def _module_from_tree(node: dict[str, object]) -> ExternalModule:
    """Recursively convert a host function tree into nested ExternalModules."""
    attrs: dict[str, object] = {}
    for key, value in node.items():
        attrs[key] = (
            _module_from_tree(cast("dict[str, object]", value))
            if isinstance(value, dict)
            else _host_stub
        )
    return ExternalModule(attrs)


def _normalize_unknown_args(
    fn_name: str,
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> dict[str, Any]:
    """Map arguments for a host function without a declared signature."""
    if len(args) == 1 and not kwargs and isinstance(args[0], dict):
        raw: object = args[0]
    elif not args and kwargs:
        raw = kwargs
    else:
        msg = f"{fn_name}: host function expects keyword arguments or a single dict"
        raise TypeError(msg)
    normalized = _to_json_value(raw)
    if not isinstance(normalized, dict):
        msg = f"{fn_name}: host arguments must be a JSON object"
        raise TypeError(msg)
    return cast("dict[str, Any]", normalized)


def _validate_host_args(fn_name: str, args_obj: dict[str, Any]) -> None:
    """Validate function-specific argument shapes before crossing the bridge."""
    if fn_name == "tools.call":
        tool_name = args_obj.get("name")
        tool_args = args_obj.get("args")
        if not isinstance(tool_name, str) or not isinstance(tool_args, dict):
            msg = "tools.call expects name: str and args: dict"
            raise TypeError(msg)


def _normalize_host_args(
    fn_name: str,
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> dict[str, Any]:
    """Map a suspended host call's positional/keyword arguments to a JSON dict."""
    params = _HOST_FUNCTION_PARAMS.get(fn_name)
    if params is None:
        return _normalize_unknown_args(fn_name, args, kwargs)
    if len(args) > len(params):
        msg = f"{fn_name}: expected at most {len(params)} positional arguments, got {len(args)}"
        raise TypeError(msg)
    result: dict[str, object] = dict(zip(params, args, strict=False))
    for key, value in kwargs.items():
        if key not in params:
            msg = f"{fn_name}: unexpected keyword argument {key!r}"
            raise TypeError(msg)
        if key in result:
            msg = f"{fn_name}: multiple values for argument {key!r}"
            raise TypeError(msg)
        result[key] = value
    missing = [name for name in params if name not in result]
    if missing:
        msg = f"{fn_name}: missing required arguments: {', '.join(missing)}"
        raise TypeError(msg)
    normalized = _to_json_value(result)
    if not isinstance(normalized, dict):
        msg = f"{fn_name}: host arguments must be a JSON object"
        raise TypeError(msg)
    args_obj = cast("dict[str, Any]", normalized)
    _validate_host_args(fn_name, args_obj)
    return args_obj


def _exception_payload(exc: Exception) -> ExternalResult:
    """Convert a host exception into a result Monty can raise in the script."""
    known = (
        ArithmeticError,
        AssertionError,
        FileNotFoundError,
        ImportError,
        IndexError,
        KeyError,
        LookupError,
        NotImplementedError,
        OSError,
        OverflowError,
        PermissionError,
        RecursionError,
        RuntimeError,
        TimeoutError,
        TypeError,
        ValueError,
        ZeroDivisionError,
    )
    if isinstance(exc, known):
        return {"exception": exc}
    return {"exception": RuntimeError(f"{type(exc).__name__}: {exc}")}


def _format_monty_error(exc: MontyError) -> str:
    """Render a Monty error with its traceback when available."""
    if isinstance(exc, (MontyRuntimeError, MontySyntaxError)):
        return exc.display("traceback")
    if isinstance(exc, MontyTypingError):
        return exc.display()
    return str(exc)


def _monty_limits(limits: ExecLimits) -> ResourceLimits:
    """Build Monty resource limits from ExecLimits with safe defaults."""
    max_memory = (
        DEFAULT_MAX_MEMORY_BYTES if limits.max_memory_bytes is None else limits.max_memory_bytes
    )
    duration_ms = (
        DEFAULT_MAX_DURATION_MS if limits.max_duration_ms is None else limits.max_duration_ms
    )
    recursion = (
        DEFAULT_MAX_RECURSION_DEPTH
        if limits.max_recursion_depth is None
        else limits.max_recursion_depth
    )
    if max_memory <= 0:
        msg = "max_memory_bytes must be positive"
        raise ValueError(msg)
    if duration_ms <= 0:
        msg = "max_duration_ms must be positive"
        raise ValueError(msg)
    if recursion <= 0:
        msg = "max_recursion_depth must be positive"
        raise ValueError(msg)
    duration_s = duration_ms / 1000.0
    return ResourceLimits(
        max_feed_duration_secs=duration_s,
        max_turn_duration_secs=duration_s,
        max_memory=max_memory,
        max_recursion_depth=recursion,
        max_suspensions=DEFAULT_MAX_SUSPENSIONS,
        max_total_sleep_secs=0.0,
    )


def _os_policy(context: SandboxContext) -> OSPolicy:
    """Build deterministic, sleep-free OSPolicy for a session."""
    return OSPolicy(
        datetime=SANDBOX_FIXED_DATETIME,
        sleep="zero",
        process_time="zero",
        random_start={"seed": context.session_id},
    )


def _call_bridge(
    snapshot: FunctionSnapshot,
    logical_name: str,
    bridge: HostBridge,
) -> tuple[Parked | None, SyncSnapshot]:
    """Dispatch one logical host call to the bridge and resume the VM."""
    try:
        call_args = _normalize_host_args(logical_name, snapshot.args, snapshot.kwargs)
    except TypeError as exc:
        return None, snapshot.resume({"exception": exc})
    try:
        bridge_result = bridge.call(logical_name, call_args)
    except ParkExecutionError as exc:
        state_blob = snapshot.dump()
        return Parked(pending_call=exc.pending_call, state_blob=state_blob), snapshot
    except AbortPassError:
        raise
    except Exception as exc:  # noqa: BLE001  # host tool exceptions are delivered to script code
        return None, snapshot.resume(_exception_payload(exc))
    try:
        return_value = _to_json_value(bridge_result)
    except TypeError as exc:
        return None, snapshot.resume({"exception": exc})
    return None, snapshot.resume({"return_value": return_value})


def _advance(
    state: FunctionSnapshot | NameLookupSnapshot,
    bridge: HostBridge,
    host_functions: frozenset[str],
) -> tuple[Parked | None, SyncSnapshot]:
    """Advance one non-terminal Monty snapshot."""
    if isinstance(state, NameLookupSnapshot):
        return None, state.resume()
    fn_name = state.function_name
    if fn_name == "import":
        return None, state.resume_auto()
    if state.is_os_function:
        error = PermissionError(f"OS access is not allowed in sandbox: {fn_name}")
        result: ExternalResult = {"exception": error}
        return None, state.resume(result)
    logical_name = str(fn_name)
    if logical_name not in host_functions:
        missing: ExternalResult = {
            "exception": NameError(f"host function is not exposed: {logical_name}")
        }
        return None, state.resume(missing)
    return _call_bridge(state, logical_name, bridge)


def _run_snapshot_loop(
    initial: SyncSnapshot,
    bridge: HostBridge,
    host_functions: frozenset[str],
) -> tuple[SyncSnapshot, Parked | None]:
    """Drive snapshots, dispatching host calls until completion or park."""
    state: SyncSnapshot = initial
    while not isinstance(state, MontyComplete):
        if not isinstance(state, (FunctionSnapshot, NameLookupSnapshot)):
            msg = f"unsupported sandbox suspension: {type(state).__name__}"
            raise TypeError(msg)
        parked, state = _advance(state, bridge, host_functions)
        if parked is not None:
            return state, parked
    return state, None


_runtime_pid: int | None = None
"""Process that started pydantic-monty's global runtime (inherited by forked children)."""


def _inherited_runtime() -> bool:
    """True in a forked child of a process that already used pydantic-monty."""
    return _runtime_pid is not None and _runtime_pid != os.getpid()


def _duration_s(limits: ExecLimits) -> float:
    """Wall-time cap of one execute pass in seconds."""
    if limits.max_duration_ms is None:
        return DEFAULT_MAX_DURATION_MS / 1000.0
    return limits.max_duration_ms / 1000.0


def _resolve_deadline(context: SandboxContext, now: Callable[[], datetime]) -> SandboxContext:
    """Fold `deadline_at` into the wall-time cap, so the rest of the adapter sees only limits.

    The cap becomes the smaller of the configured (or default) duration and the time left
    before the deadline, at least 1 ms. A helper process then needs no clock of its own.

    SPEC §3.3.
    """
    if context.deadline_at is None:
        return context
    left_ms = int((datetime.fromisoformat(context.deadline_at) - now()).total_seconds() * 1000)
    limits = context.limits
    cap_ms = DEFAULT_MAX_DURATION_MS if limits.max_duration_ms is None else limits.max_duration_ms
    return context.model_copy(
        update={
            "limits": limits.model_copy(update={"max_duration_ms": max(min(cap_ms, left_ms), 1)}),
            "deadline_at": None,
        }
    )


class _DeadlineBridge:
    """Ends the pass when a host call comes back after the deadline (SPEC §3.3).

    Monty's duration limit counts only the script's own computing, and cannot be
    lowered once the pass has started. The error lists the tool calls that had returned, so
    that the model checks before it repeats one. A returned call may have answered an error.
    """

    def __init__(self, bridge: HostBridge, expired: Callable[[], bool]) -> None:
        self._bridge = bridge
        self._expired = expired
        self._returned: list[str] = []

    def call(self, fn_name: str, args: dict[str, object]) -> object:
        try:
            result = self._bridge.call(fn_name, args)
        except (ParkExecutionError, AbortPassError):
            raise
        except Exception:
            self._check()
            raise
        if fn_name == "tools.call":
            shown = json.dumps(result, ensure_ascii=False, separators=(",", ":"), default=str)
            if len(shown) > _LISTED_RESULT_CHARS:
                shown = shown[:_LISTED_RESULT_CHARS] + "...[truncated]"
            name = str(args.get("name"))[:_LISTED_NAME_CHARS]
            self._returned.append(f"{name} -> {shown}")
        self._check()
        return result

    def _check(self) -> None:
        if not self._expired():
            return
        error = "deadline passed during a host call; the script was stopped"
        if self._returned:
            error += (
                ". Tool calls that had returned, so check before you repeat one: "
                f"{'; '.join(self._returned)}"
            )
        raise DeadlinePassedError(error)


class MontySandboxSession:
    """One disposable Monty session opened by MontySandbox.open()."""

    def __init__(
        self,
        context: SandboxContext,
        max_stdout_bytes: int,
        expired: Callable[[], bool] | None = None,
    ) -> None:
        """Store context and output cap; the worker pool opens on enter."""
        self._context = context
        self._expired = expired
        self._max_stdout_bytes = max_stdout_bytes
        self._pool: Monty | None = None
        self._closed = False

    def __enter__(self) -> Self:
        """Enter the context manager and create the worker pool."""
        if self._closed:
            msg = "sandbox session is already closed"
            raise RuntimeError(msg)
        if not _inherited_runtime():
            global _runtime_pid  # noqa: PLW0603  # records the runtime's owning process
            _runtime_pid = os.getpid()
            hard_limit = _duration_s(self._context.limits) + WORKER_GRACE_S
            self._pool = Monty(
                min_processes=1,
                max_processes=1,
                checkout_timeout=hard_limit,
                request_timeout=hard_limit,
            )
            self._pool.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the worker pool when leaving the context."""
        self.close()

    def close(self) -> None:
        """Release the Monty worker pool (idempotent)."""
        pool, self._pool = self._pool, None
        self._closed = True
        if pool is not None:
            pool.__exit__(None, None, None)

    def _require_open(self) -> None:
        """Raise when the session was already closed."""
        if self._closed:
            msg = "sandbox session is closed"
            raise RuntimeError(msg)

    def execute(
        self,
        code: str,
        bridge: HostBridge,
        state_blob: bytes | None = None,
    ) -> SandboxResult:
        """Execute code in a fresh Monty VM, or resume a parked snapshot."""
        self._require_open()
        if self._expired is not None:
            bridge = _DeadlineBridge(bridge, self._expired)
        if _inherited_runtime():
            return execute_in_helper(
                self._context,
                self._max_stdout_bytes,
                _duration_s(self._context.limits) + WORKER_GRACE_S,
                code=code,
                bridge=bridge,
                state_blob=state_blob,
            )
        if self._pool is None:
            msg = "sandbox session was not entered"
            raise RuntimeError(msg)
        output_buffer = _CapturedOutput(self._max_stdout_bytes)
        try:
            return self._run_pass(self._pool, code, bridge, state_blob, output_buffer)
        except AbortPassError:
            raise
        except DeadlinePassedError as exc:
            return Failed(error=str(exc), stdout=output_buffer.render())
        except MontyCrashedError as exc:
            return Failed(error=_format_monty_error(exc), stdout=output_buffer.render())
        except MontyError as exc:
            return Failed(error=_format_monty_error(exc), stdout=output_buffer.render())

    def _run_pass(
        self,
        pool: Monty,
        code: str,
        bridge: HostBridge,
        state_blob: bytes | None,
        output_buffer: _CapturedOutput,
    ) -> SandboxResult:
        """Run or resume the script on a checked-out worker."""
        limits = _monty_limits(self._context.limits)
        external_modules = _build_external_modules(self._context.host_functions)
        os_policy = _os_policy(self._context)
        with pool.checkout(
            limits=limits,
            external_modules=external_modules,
            os_policy=os_policy,
            print_flush_interval=0,
        ) as session:
            if state_blob is not None:
                state = session.load_snapshot(state_blob, print_callback=output_buffer.feed)
            else:
                if external_modules:
                    # A feed of its own, so that errors name the script's own lines.
                    session.feed_run(f"import {', '.join(sorted(external_modules))}")
                state = session.feed_start(code, print_callback=output_buffer.feed)
            final_state, parked = _run_snapshot_loop(
                state,
                bridge,
                frozenset(self._context.host_functions),
            )
            if parked is not None:
                return parked.model_copy(update={"stdout": output_buffer.render()})
            if not isinstance(final_state, MontyComplete):
                msg = f"unexpected final sandbox state: {type(final_state).__name__}"
                raise TypeError(msg)
            try:
                output = _to_json_value(final_state.output)
            except TypeError as exc:
                return Failed(
                    error=f"sandbox output is not JSON-serializable: {exc}",
                    stdout=output_buffer.render(),
                )
            return Completed(output=output, stdout=output_buffer.render())


class MontySandbox:
    """Factory for snapshot-capable pydantic-monty CodeMode sandbox sessions."""

    supports_snapshot: bool = True

    def __init__(
        self,
        *,
        max_stdout_bytes: int = DEFAULT_MAX_STDOUT_BYTES,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        """Create a sandbox factory with a captured-output byte cap.

        `now` is the clock `SandboxContext.deadline_at` is measured on (default: system UTC).
        """
        if max_stdout_bytes < 0:
            msg = "max_stdout_bytes must be non-negative"
            raise ValueError(msg)
        self._max_stdout_bytes = max_stdout_bytes
        self._now: Callable[[], datetime] = (lambda: datetime.now(UTC)) if now is None else now

    def open(self, context: SandboxContext) -> AbstractContextManager[MontySandboxSession]:
        """Open a disposable session exposing context.host_functions."""
        expired = None
        if context.deadline_at is not None:
            deadline = datetime.fromisoformat(context.deadline_at)

            def expired() -> bool:
                return self._now() >= deadline

        return MontySandboxSession(
            _resolve_deadline(context, self._now),
            self._max_stdout_bytes,
            expired,
        )
