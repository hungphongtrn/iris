"""Plain AWS Lambda request/response handler for iris.

The handler accepts either:
  * a plain invocation envelope (DriveEvent / ReadStreamEvent / WakeEvent /
    RecoverEvent / CancelEvent / CreateSessionEvent / ForkEvent), or
  * an API Gateway / Function URL proxy event whose JSON body is that envelope.

It validates the envelope with Pydantic, derives deadline_at from
context.get_remaining_time_in_millis() minus a safety margin, arms a recovery for
the case that this invocation dies, calls drive(), arms the wake of a park (again
when a NoOp reports it as still active; see liveness.py), and returns the Outcome
JSON plus the next client stream page. Invalid input becomes a 400-style error
response; handler() never lets an exception escape. The deployed function is
entrypoint(), which fails an unfinished wake or recover invocation so the platform
redelivers it.
"""

from __future__ import annotations

import contextlib
import json
import logging
import uuid
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, cast

import psycopg

from iris.adapters.lambda_.events import (
    CancelEvent,
    CreateSessionEvent,
    DriveEvent,
    ForkEvent,
    LambdaEvent,
    ReadStreamEvent,
    RecoverEvent,
    WakeEvent,
)
from iris.adapters.lambda_.liveness import arm_recovery, recovery_input, wake_request
from iris.adapters.lambda_.request import (
    HTTP_ACCEPTED,
    HTTP_CONFLICT,
    HTTP_FORBIDDEN,
    HTTP_GONE,
    HTTP_INTERNAL,
    HTTP_OK,
    HTTP_UNAUTHORIZED,
    HTTP_UNAVAILABLE,
    RequestError,
    error_payload,
    extract_envelope,
    is_proxy_event,
)
from iris.adapters.lambda_.runtime import Runtime, get_runtime
from iris.core.errors import (
    ConflictError,
    JournalIntegrityError,
    LeaseError,
    StreamPositionGoneError,
)
from iris.core.loop import drive
from iris.core.types import (
    ApprovalDecision,
    Cancel,
    ExecBudget,
    Input,
    InputRejected,
    NoOp,
    Principal,
    ResumeDelay,
    SessionBusy,
    SessionCreated,
    UserMessage,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from iris.core.protocols import Journal
    from iris.core.types import JournalRecord

logger = logging.getLogger(__name__)

HEADERS_JSON = {"content-type": "application/json"}
RETRYABLE_STORE_ERRORS = frozenset(
    {
        "InterfaceError",
        "OperationalError",
        "PoolTimeout",
        "StoreUnavailableError",
        "TransientStoreError",
    }
)
"""Exception class names treated as transient storage failures (mapped to 503)."""


class WakeRetryError(Exception):
    """A wake or recover invocation did not finish; failing it makes the platform redeliver it.

    The platform bounds the retries and dead-letters the event when they run out.
    """


def _deadline_at(runtime: Runtime, context: object) -> datetime | None:
    """Derive deadline_at from Lambda remaining time minus the safety margin."""
    getter = getattr(context, "get_remaining_time_in_millis", None)
    if not callable(getter):
        return None
    try:
        remaining = getter()
    except Exception:
        logger.exception("get_remaining_time_in_millis() failed")
        return None
    if isinstance(remaining, bool) or not isinstance(remaining, (int, float)):
        return None
    remaining_ms = max(float(remaining) - float(runtime.deadline_margin_ms), 0.0)
    return runtime.clock.now() + timedelta(milliseconds=remaining_ms)


def _stream_page_dict(runtime: Runtime, session_id: str, offset: int) -> dict[str, object]:
    """Read a stream page and dump it as JSON-native data."""
    page = runtime.stream.read(session_id, offset)
    return cast("dict[str, object]", page.model_dump(mode="json"))


def _gone_error(exc: StreamPositionGoneError) -> dict[str, object]:
    """Error object for a stream position that is no longer kept."""
    return {"code": exc.code, "message": str(exc), "earliest_offset": exc.earliest_offset}


def _attached_stream(runtime: Runtime, session_id: str, offset: int) -> dict[str, object]:
    """Stream fields of a committed operation: a gone position must not fail it."""
    try:
        return {"stream": _stream_page_dict(runtime, session_id, offset)}
    except StreamPositionGoneError as exc:
        return {"stream": None, "stream_error": _gone_error(exc)}


def _retryable_payload(
    runtime: Runtime,
    status: int,
    code: str,
    message: str,
) -> dict[str, object]:
    """Build an error payload with retryable=true and a Retry-After hint."""
    payload = error_payload(status, code, message)
    payload["retryable"] = True
    payload["retry_after_ms"] = runtime.retry_after_ms
    return payload


def _busy_payload(runtime: Runtime, outcome: SessionBusy) -> dict[str, object]:
    """Map SessionBusy to a retryable 409 without hiding the outcome."""
    payload = _retryable_payload(
        runtime,
        HTTP_CONFLICT,
        "session_busy",
        outcome.reason or "session is busy",
    )
    payload["outcome"] = outcome.model_dump(mode="json")
    return payload


def _drive_and_page(  # noqa: PLR0913  # explicit response envelope inputs
    runtime: Runtime,
    *,
    op: str,
    session_id: str,
    drive_input: Input,
    stream_offset: int,
    budget: ExecBudget | None,
    context: object,
) -> tuple[int, dict[str, object]]:
    """Run drive() with the derived deadline, arm timers, and collect the stream."""
    deadline_at = _deadline_at(runtime, context)
    # The scheduler's own invocations are redelivered by the platform if they die.
    if op not in ("wake", "recover"):
        try:
            arm_recovery(runtime, session_id, deadline_at)
        except Exception as exc:
            logger.exception("scheduling recovery failed")
            raise RequestError(
                HTTP_UNAVAILABLE,
                "scheduler_unavailable",
                "the request was not started; retry it",
                retryable=True,
            ) from exc
    effective_budget = budget if budget is not None else runtime.budget
    outcome = drive(
        session_id,
        drive_input,
        runtime.drive_deps(deadline_at),
        effective_budget,
        deadline_at,
    )
    if isinstance(outcome, SessionBusy):
        return HTTP_CONFLICT, _busy_payload(runtime, outcome)
    if isinstance(outcome, InputRejected) and outcome.code == "forbidden":
        payload = error_payload(HTTP_FORBIDDEN, outcome.code, outcome.error)
        payload["outcome"] = outcome.model_dump(mode="json")
        return HTTP_FORBIDDEN, payload
    result: dict[str, object] = {
        "ok": True,
        "op": op,
        "session_id": session_id,
        "outcome": outcome.model_dump(mode="json"),
    }
    request = wake_request(runtime, outcome)
    if request is not None:
        reason, wake_id, wake_at = request
        try:
            runtime.scheduler.schedule_wake(session_id, wake_id, wake_at)
        except Exception as exc:
            logger.exception("scheduling %s wake failed", reason)
            result["wake_scheduled"] = False
            result["scheduler_error"] = str(exc)
            # The drive is committed, so the status stays 200; redelivery re-arms.
            result["retryable"] = True
            result["retry_after_ms"] = runtime.retry_after_ms
        else:
            result["wake_scheduled"] = True
    result.update(_attached_stream(runtime, session_id, stream_offset))
    return HTTP_OK, result


def _principal_of(drive_input: Input) -> Principal | None:
    """Return the caller identity carried by an Input, when it has one."""
    if isinstance(drive_input, UserMessage):
        return drive_input.principal
    if isinstance(drive_input, ApprovalDecision):
        return drive_input.approver
    if isinstance(drive_input, Cancel):
        return drive_input.principal
    return None


def _replace_principal(drive_input: Input, principal: Principal) -> Input:
    """Overwrite a body-supplied identity with the authenticated caller."""
    if isinstance(drive_input, UserMessage):
        return drive_input.model_copy(update={"principal": principal})
    if isinstance(drive_input, ApprovalDecision):
        return drive_input.model_copy(update={"approver": principal})
    if isinstance(drive_input, Cancel) and drive_input.principal is not None:
        return drive_input.model_copy(update={"principal": principal})
    return drive_input


def _tenant_in(records: list[JournalRecord]) -> str | None:
    """Return the tenant on the session.created record, if any."""
    for record in records:
        if isinstance(record, SessionCreated) and record.principal is not None:
            return record.principal.tenant_id
    return None


def _session_owner_tenant(journal: Journal, session_id: str) -> str | None:
    """Look up the tenant that created a session (None for an unknown session).

    Reads from the latest compaction anchor first; falls back to the full journal
    only when the anchor hides session.created.
    """
    rehydration = journal.read_from_latest_compaction(session_id)
    owner = _tenant_in(rehydration.records)
    if owner is not None or rehydration.compaction is None:
        return owner
    return _tenant_in(journal.read(session_id).records)


def _check_tenant(
    runtime: Runtime,
    session_id: str,
    principal: Principal | None,
    *,
    proxy: bool,
) -> None:
    """Reject a caller whose tenant differs from the session owner's tenant."""
    owner = _session_owner_tenant(runtime.journal, session_id)
    if principal is None:
        if proxy and owner is not None:
            raise RequestError(
                HTTP_UNAUTHORIZED,
                "unauthenticated",
                "request has no authenticated caller identity",
            )
        return
    if owner is not None and owner != principal.tenant_id:
        raise RequestError(
            HTTP_FORBIDDEN,
            "forbidden",
            "caller is not allowed to access this session",
        )


def _resolved_principal(runtime: Runtime, event: object, *, proxy: bool) -> Principal | None:
    """Resolve the caller from the proxy request context (None for plain invokes)."""
    if not proxy or runtime.principal_resolver is None:
        return None
    return runtime.principal_resolver.resolve(cast("Mapping[str, object]", event))


def _stamp_message_id(drive_input: Input, request_id: str | None) -> Input:
    """Give a UserMessage the id its redeliveries are recognised by.

    The envelope request id wins over the message's own; a message with neither gets a
    generated one, so that this host can redeliver it itself (op=recover).
    """
    if not isinstance(drive_input, UserMessage):
        return drive_input
    message_id = request_id or drive_input.message_id or f"message-{uuid.uuid4().hex}"
    return drive_input.model_copy(update={"message_id": message_id})


def _authorize_drive_input(  # noqa: PLR0913  # session, input, caller, trust mode
    runtime: Runtime,
    session_id: str,
    drive_input: Input,
    resolved: Principal | None,
    *,
    proxy: bool,
    request_id: str | None = None,
) -> Input:
    """Bind a drive Input to the authenticated caller and enforce tenant isolation."""
    drive_input = _stamp_message_id(drive_input, request_id)
    if proxy and not runtime.trust_body_principal:
        if resolved is None and isinstance(drive_input, (UserMessage, ApprovalDecision)):
            raise RequestError(
                HTTP_UNAUTHORIZED,
                "unauthenticated",
                "request has no authenticated caller identity",
            )
        if resolved is not None:
            drive_input = _replace_principal(drive_input, resolved)
    caller = _principal_of(drive_input)
    if caller is None and proxy:
        caller = resolved
    _check_tenant(runtime, session_id, caller, proxy=proxy)
    return drive_input


def _create_session(
    runtime: Runtime,
    event: CreateSessionEvent,
    context: object,
    *,
    resolved: Principal | None,
    proxy: bool,
) -> tuple[int, dict[str, object]]:
    """Allocate/ensure a session id, optionally driving an initial input."""
    session_id = event.session_id or runtime.ids.new_id("session")
    if event.input is not None:
        drive_input = _authorize_drive_input(
            runtime,
            session_id,
            event.input,
            resolved,
            proxy=proxy,
            request_id=event.request_id,
        )
        return _drive_and_page(
            runtime,
            op="create_session",
            session_id=session_id,
            drive_input=drive_input,
            stream_offset=event.stream_offset,
            budget=event.budget,
            context=context,
        )
    _check_tenant(runtime, session_id, resolved, proxy=proxy)
    try:
        token = runtime.journal.acquire_lease(session_id, 5.0, runtime.clock.now())
    except LeaseError as exc:
        raise RequestError(
            HTTP_CONFLICT,
            "session_busy",
            str(exc),
            retryable=True,
            retry_after_ms=runtime.retry_after_ms,
        ) from exc
    with contextlib.suppress(LeaseError):
        runtime.journal.release_lease(session_id, token)
    return HTTP_OK, {
        "ok": True,
        "op": "create_session",
        "session_id": session_id,
        **_attached_stream(runtime, session_id, event.stream_offset),
    }


def _fork_session(
    runtime: Runtime,
    event: ForkEvent,
    *,
    resolved: Principal | None,
    proxy: bool,
) -> tuple[int, dict[str, object]]:
    """Fork a session at an offset, mapping conflict errors to 409."""
    _check_tenant(runtime, event.source_session_id, resolved, proxy=proxy)
    try:
        runtime.journal.fork(event.source_session_id, event.at_offset, event.new_session_id)
    except ConflictError as exc:
        raise RequestError(HTTP_CONFLICT, "conflict", str(exc)) from exc
    return HTTP_OK, {
        "ok": True,
        "op": "fork",
        "source_session_id": event.source_session_id,
        "new_session_id": event.new_session_id,
        "at_offset": event.at_offset,
    }


def _recover(
    runtime: Runtime,
    event: RecoverEvent,
    context: object,
) -> tuple[int, dict[str, object]]:
    """Redeliver the latest message: resume a dead run or arm its park again."""
    drive_input = recovery_input(runtime.journal, event.session_id)
    if drive_input is None:
        return HTTP_OK, {
            "ok": True,
            "op": "recover",
            "session_id": event.session_id,
            "outcome": NoOp(session_id=event.session_id, reason="idle").model_dump(mode="json"),
            **_attached_stream(runtime, event.session_id, event.stream_offset),
        }
    return _drive_and_page(
        runtime,
        op="recover",
        session_id=event.session_id,
        drive_input=drive_input,
        stream_offset=event.stream_offset,
        budget=event.budget,
        context=context,
    )


def _cancel(
    runtime: Runtime,
    event: CancelEvent,
    context: object,
    *,
    resolved: Principal | None,
) -> tuple[int, dict[str, object]]:
    """Flag the run, then deliver the cancel input; a busy session is still accepted."""
    runtime.journal.request_cancel(event.session_id, event.run_id)
    status, payload = _drive_and_page(
        runtime,
        op="cancel",
        session_id=event.session_id,
        drive_input=Cancel(run_id=event.run_id, principal=resolved),
        stream_offset=event.stream_offset,
        budget=event.budget,
        context=context,
    )
    if status == HTTP_CONFLICT:
        # The flag stops the invocation holding the session; deliver again to be sure.
        payload = {**payload, "ok": True, "status": HTTP_ACCEPTED, "op": "cancel"}
        payload.pop("error")
        return HTTP_ACCEPTED, payload
    return status, payload


def _execute_operation(
    runtime: Runtime,
    envelope: LambdaEvent,
    context: object,
    *,
    event: object,
    proxy: bool,
) -> tuple[int, dict[str, object]]:
    """Dispatch one validated envelope variant."""
    resolved = _resolved_principal(runtime, event, proxy=proxy)
    if isinstance(envelope, DriveEvent):
        drive_input = _authorize_drive_input(
            runtime,
            envelope.session_id,
            envelope.input,
            resolved,
            proxy=proxy,
            request_id=envelope.request_id,
        )
        return _drive_and_page(
            runtime,
            op="drive",
            session_id=envelope.session_id,
            drive_input=drive_input,
            stream_offset=envelope.stream_offset,
            budget=envelope.budget,
            context=context,
        )
    if isinstance(envelope, WakeEvent):
        _check_tenant(runtime, envelope.session_id, resolved, proxy=proxy)
        return _drive_and_page(
            runtime,
            op="wake",
            session_id=envelope.session_id,
            drive_input=ResumeDelay(wake_id=envelope.wake_id),
            stream_offset=envelope.stream_offset,
            budget=envelope.budget,
            context=context,
        )
    if isinstance(envelope, (RecoverEvent, CancelEvent)):
        _check_tenant(runtime, envelope.session_id, resolved, proxy=proxy)
        return (
            _recover(runtime, envelope, context)
            if isinstance(envelope, RecoverEvent)
            else _cancel(runtime, envelope, context, resolved=resolved)
        )
    if isinstance(envelope, ReadStreamEvent):
        _check_tenant(runtime, envelope.session_id, resolved, proxy=proxy)
        return HTTP_OK, {
            "ok": True,
            "op": "read_stream",
            "session_id": envelope.session_id,
            "stream": _stream_page_dict(runtime, envelope.session_id, envelope.offset),
        }
    if isinstance(envelope, CreateSessionEvent):
        return _create_session(runtime, envelope, context, resolved=resolved, proxy=proxy)
    return _fork_session(runtime, envelope, resolved=resolved, proxy=proxy)


def _is_retryable_store_error(exc: BaseException) -> bool:
    """True for connection exhaustion, broken connections and transient store errors."""
    if isinstance(exc, (psycopg.OperationalError, psycopg.InterfaceError, TimeoutError)):
        return True
    return any(cls.__name__ in RETRYABLE_STORE_ERRORS for cls in type(exc).__mro__)


def _invalidate_connection(runtime: Runtime) -> None:
    """Drop the warm connection so the next invocation reconnects."""
    if runtime.reconnect is None:
        return
    try:
        runtime.reconnect()
    except Exception:  # reconnect is best effort; the response is already retryable
        logger.exception("discarding the warm connection failed")


def _process(
    rt: Runtime, event: object, context: object, *, proxy: bool
) -> tuple[int, dict[str, object]]:
    """Validate and execute one event, mapping every failure to a response."""
    try:
        envelope = extract_envelope(event, proxy=proxy)
        return _execute_operation(rt, envelope, context, event=event, proxy=proxy)
    except RequestError as exc:
        payload = error_payload(exc.status, exc.code, exc.message, exc.details)
        if exc.retryable:
            payload["retryable"] = True
            payload["retry_after_ms"] = (
                exc.retry_after_ms if exc.retry_after_ms is not None else rt.retry_after_ms
            )
        return exc.status, payload
    except StreamPositionGoneError as exc:
        payload = error_payload(HTTP_GONE, exc.code, str(exc))
        return HTTP_GONE, {**payload, "error": _gone_error(exc)}
    except JournalIntegrityError as exc:
        logger.exception("journal integrity violation")
        return HTTP_INTERNAL, error_payload(HTTP_INTERNAL, exc.code, str(exc))
    except Exception as exc:  # the handler must never crash the invocation
        if _is_retryable_store_error(exc):
            logger.warning("transient store error while processing iris event: %s", exc)
            _invalidate_connection(rt)
            return HTTP_UNAVAILABLE, _retryable_payload(
                rt,
                HTTP_UNAVAILABLE,
                "service_unavailable",
                "storage is temporarily unavailable; retry the request",
            )
        logger.exception("unhandled error while processing iris event")
        return HTTP_INTERNAL, error_payload(HTTP_INTERNAL, "internal_error", str(exc))


def handler(event: object, context: object, *, runtime: Runtime | None = None) -> dict[str, object]:
    """AWS Lambda entrypoint (plain request/response or proxy event).

    Args:
        event: Plain iris envelope dict or API Gateway/Function URL proxy event.
        context: Lambda context; get_remaining_time_in_millis() is used for deadline_at.
        runtime: Optional runtime override for direct tests.

    Returns:
        A JSON-serializable response dict. Proxy events get an HTTP proxy response
        with statusCode/headers/body; plain invocations get the payload dict directly.
    """
    proxy = is_proxy_event(event)
    try:
        rt = runtime if runtime is not None else get_runtime()
    except Exception as exc:
        logger.exception("iris runtime initialization failed")
        status = HTTP_INTERNAL
        payload = error_payload(status, "configuration_error", str(exc))
    else:
        status, payload = _process(rt, event, context, proxy=proxy)
    if proxy:
        return {
            "statusCode": status,
            "headers": dict(HEADERS_JSON),
            "body": json.dumps(payload, separators=(",", ":"), ensure_ascii=False),
        }
    return payload


def _needs_redelivery(response: dict[str, object]) -> bool:
    """True when a wake or recovery was not finished: busy, failed, or a wake unarmed."""
    status = response.get("status")
    if response.get("retryable") is True:
        return True
    error = response.get("error")
    if isinstance(error, dict) and error.get("code") == JournalIntegrityError.code:
        return False
    return isinstance(status, int) and status >= HTTP_INTERNAL


def entrypoint(
    event: object, context: object, *, runtime: Runtime | None = None
) -> dict[str, object]:
    """Deployed Lambda function: handler() plus the redelivery contract of its timers.

    Wakes and recoveries are asynchronous invocations, so a returned error would count
    as delivered. Only direct op=wake and op=recover events are affected; every other
    response passes through, including retryable ones: direct and proxy callers of the
    other ops read `retryable` and redeliver themselves, and raising would discard their
    outcome.

    Args:
        event: Plain iris envelope dict or proxy event.
        context: Lambda context passed to handler().
        runtime: Optional runtime override for direct tests.

    Returns:
        The handler() response.

    Raises:
        WakeRetryError: A direct wake or recover invocation was busy, hit a server-side
            error or could not schedule the wake of an active park.
    """
    response = handler(event, context, runtime=runtime)
    timer = (
        isinstance(event, dict)
        and cast("dict[str, object]", event).get("op") in ("wake", "recover")
        and not is_proxy_event(event)
    )
    if timer and _needs_redelivery(response):
        raise WakeRetryError(json.dumps(response, separators=(",", ":")))
    return response


__all__ = ["WakeRetryError", "entrypoint", "handler"]
