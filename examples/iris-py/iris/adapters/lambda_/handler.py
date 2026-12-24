"""Plain AWS Lambda request/response handler for iris.

The handler accepts either:
  * a plain invocation envelope (DriveEvent / ReadStreamEvent / WakeEvent /
    CreateSessionEvent / ForkEvent), or
  * an API Gateway / Function URL proxy event whose JSON body is that envelope.

It validates the envelope with Pydantic, derives deadline_at from
context.get_remaining_time_in_millis() minus a safety margin, calls drive(), arms
a wake schedule for TurnParked(delay) and an immediate continuation for
TurnParked(deadline) (re-arming either when a NoOp reports it as still active), and
returns the Outcome JSON plus the next client stream page. Invalid input becomes a
400-style error response; handler() never lets an exception escape. The deployed
function is entrypoint(), which fails an unfinished wake invocation so the platform
redelivers it.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import json
import logging
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, cast

import psycopg
from pydantic import ValidationError

from iris.adapters.lambda_ import events as envelope_events
from iris.adapters.lambda_.events import (
    CreateSessionEvent,
    DriveEvent,
    ForkEvent,
    LambdaEvent,
    ReadStreamEvent,
    WakeEvent,
)
from iris.adapters.lambda_.runtime import Runtime, get_runtime
from iris.core.errors import ConflictError, JournalIntegrityError, LeaseError
from iris.core.loop import drive
from iris.core.types import (
    ApprovalDecision,
    Cancel,
    ExecBudget,
    Input,
    InputRejected,
    NoOp,
    Outcome,
    Principal,
    ResumeDelay,
    SessionBusy,
    SessionCreated,
    TurnParked,
    UserMessage,
    format_timestamp,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from iris.core.protocols import Journal
    from iris.core.types import JournalRecord

logger = logging.getLogger(__name__)

HEADERS_JSON = {"content-type": "application/json"}
MAX_VALIDATION_ERRORS = 20
DEADLINE_CONTINUATION_DELAY_S = 5
"""Lead time of a deadline continuation; past at() times are undocumented in EventBridge."""
HTTP_OK = 200
HTTP_BAD_REQUEST = 400
HTTP_UNAUTHORIZED = 401
HTTP_FORBIDDEN = 403
HTTP_CONFLICT = 409
HTTP_INTERNAL = 500
HTTP_UNAVAILABLE = 503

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
    """A wake invocation did not finish; failing it makes the platform redeliver it.

    The platform bounds the retries and dead-letters the event when they run out.
    """


class _RequestError(Exception):
    """Structured error that maps to an HTTP-style error response."""

    def __init__(  # noqa: PLR0913  # explicit HTTP error fields
        self,
        status: int,
        code: str,
        message: str,
        details: list[dict[str, object]] | None = None,
        *,
        retryable: bool = False,
        retry_after_ms: int | None = None,
    ) -> None:
        """Store status/code/message, optional details and retry hints."""
        self.status = status
        self.code = code
        self.message = message
        self.details = details
        self.retryable = retryable
        self.retry_after_ms = retry_after_ms
        super().__init__(message)


def _error_payload(
    status: int,
    code: str,
    message: str,
    details: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    """Build the error response body shared by plain and proxy responses."""
    error: dict[str, object] = {"code": code, "message": message}
    if details is not None:
        error["details"] = details
    return {"ok": False, "status": status, "error": error}


def _details_from_validation(exc: ValidationError) -> list[dict[str, object]]:
    """Convert Pydantic validation errors into JSON-safe compact details."""
    return [
        {
            "loc": [str(part) for part in item["loc"]],
            "msg": str(item["msg"]),
            "type": str(item["type"]),
        }
        for item in exc.errors()[:MAX_VALIDATION_ERRORS]
    ]


def _is_proxy_event(event: object) -> bool:
    """True for API Gateway REST/HTTP API or Lambda Function URL proxy events."""
    if not isinstance(event, dict):
        return False
    mapping = cast("dict[str, object]", event)
    if "requestContext" not in mapping:
        return False
    return "httpMethod" in mapping or mapping.get("version") == "2.0"


def _decode_proxy_body(event: dict[str, object]) -> object:
    """Extract and parse the JSON body of a proxy event."""
    body = event.get("body")
    if body is None or body == "":
        raise _RequestError(HTTP_BAD_REQUEST, "invalid_body", "HTTP body is required")
    if isinstance(body, str):
        text = body
        if event.get("isBase64Encoded") is True:
            try:
                text = base64.b64decode(body, validate=True).decode("utf-8")
            except (binascii.Error, UnicodeDecodeError) as exc:
                raise _RequestError(
                    HTTP_BAD_REQUEST, "invalid_body", "body is not valid base64 UTF-8"
                ) from exc
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise _RequestError(
                HTTP_BAD_REQUEST, "invalid_json", f"body is not valid JSON: {exc.msg}"
            ) from exc
    if isinstance(body, (dict, list)):
        return body
    raise _RequestError(HTTP_BAD_REQUEST, "invalid_body", "HTTP body must be a JSON string")


def _parse_envelope(data: object) -> LambdaEvent:
    """Validate decoded data as the Lambda event envelope, mapping errors to 400."""
    try:
        return envelope_events.parse_envelope(data)
    except ValidationError as exc:
        raise _RequestError(
            HTTP_BAD_REQUEST,
            "invalid_request",
            "event does not match the iris Lambda envelope",
            _details_from_validation(exc),
        ) from exc


def _extract_envelope(event: object, *, proxy: bool) -> LambdaEvent:
    """Decode a proxy body or plain event into the validated envelope."""
    if proxy:
        mapping = cast("dict[str, object]", event)
        return _parse_envelope(_decode_proxy_body(mapping))
    return _parse_envelope(event)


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


def _retryable_payload(
    runtime: Runtime,
    status: int,
    code: str,
    message: str,
) -> dict[str, object]:
    """Build an error payload with retryable=true and a Retry-After hint."""
    payload = _error_payload(status, code, message)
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


def _wake_request(runtime: Runtime, outcome: Outcome) -> tuple[str, str, str] | None:
    """(reason, wake_id, wake_at) to arm for an outcome, or None.

    Covers a new delay/deadline park and a NoOp reporting one that is still active.
    A re-armed wake whose time is already (nearly) past is moved just ahead of now.
    """
    if isinstance(outcome, TurnParked):
        reason, wake_id, wake_at = outcome.reason, outcome.wake_id, outcome.wake_at
    elif isinstance(outcome, NoOp) and outcome.wake_id is not None:
        reason, wake_id, wake_at = outcome.park_reason, outcome.wake_id, outcome.wake_at
    else:
        return None
    soon = runtime.clock.now() + timedelta(seconds=DEADLINE_CONTINUATION_DELAY_S)
    if reason == "deadline":
        return reason, wake_id, format_timestamp(soon)
    if reason != "delay" or wake_at is None:
        return None
    with contextlib.suppress(ValueError, TypeError):
        if isinstance(outcome, NoOp) and datetime.fromisoformat(wake_at) < soon:
            return reason, wake_id, format_timestamp(soon)
    return reason, wake_id, wake_at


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
    """Run drive() with the derived deadline, arm wakes, and collect the stream."""
    deadline_at = _deadline_at(runtime, context)
    effective_budget = budget if budget is not None else runtime.budget
    outcome = drive(
        session_id,
        drive_input,
        runtime.drive_deps(),
        effective_budget,
        deadline_at,
    )
    if isinstance(outcome, SessionBusy):
        return HTTP_CONFLICT, _busy_payload(runtime, outcome)
    if isinstance(outcome, InputRejected) and outcome.code == "forbidden":
        payload = _error_payload(HTTP_FORBIDDEN, outcome.code, outcome.error)
        payload["outcome"] = outcome.model_dump(mode="json")
        return HTTP_FORBIDDEN, payload
    result: dict[str, object] = {
        "ok": True,
        "op": op,
        "session_id": session_id,
        "outcome": outcome.model_dump(mode="json"),
    }
    request = _wake_request(runtime, outcome)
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
    result["stream"] = _stream_page_dict(runtime, session_id, stream_offset)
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
            raise _RequestError(
                HTTP_UNAUTHORIZED,
                "unauthenticated",
                "request has no authenticated caller identity",
            )
        return
    if owner is not None and owner != principal.tenant_id:
        raise _RequestError(
            HTTP_FORBIDDEN,
            "forbidden",
            "caller is not allowed to access this session",
        )


def _resolved_principal(runtime: Runtime, event: object, *, proxy: bool) -> Principal | None:
    """Resolve the caller from the proxy request context (None for plain invokes)."""
    if not proxy or runtime.principal_resolver is None:
        return None
    return runtime.principal_resolver.resolve(cast("Mapping[str, object]", event))


def _stamp_request_id(drive_input: Input, request_id: str | None) -> Input:
    """Forward the envelope request id into UserMessage.message_id for redelivery dedupe."""
    if request_id is None or not isinstance(drive_input, UserMessage):
        return drive_input
    if "message_id" not in type(drive_input).model_fields:
        return drive_input
    return drive_input.model_copy(update={"message_id": request_id})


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
    drive_input = _stamp_request_id(drive_input, request_id)
    if proxy and not runtime.trust_body_principal:
        if resolved is None and isinstance(drive_input, (UserMessage, ApprovalDecision)):
            raise _RequestError(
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
        raise _RequestError(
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
        "stream": _stream_page_dict(runtime, session_id, event.stream_offset),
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
        raise _RequestError(HTTP_CONFLICT, "conflict", str(exc)) from exc
    return HTTP_OK, {
        "ok": True,
        "op": "fork",
        "source_session_id": event.source_session_id,
        "new_session_id": event.new_session_id,
        "at_offset": event.at_offset,
    }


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
        envelope = _extract_envelope(event, proxy=proxy)
        return _execute_operation(rt, envelope, context, event=event, proxy=proxy)
    except _RequestError as exc:
        payload = _error_payload(exc.status, exc.code, exc.message, exc.details)
        if exc.retryable:
            payload["retryable"] = True
            payload["retry_after_ms"] = (
                exc.retry_after_ms if exc.retry_after_ms is not None else rt.retry_after_ms
            )
        return exc.status, payload
    except JournalIntegrityError as exc:
        logger.exception("journal integrity violation")
        return HTTP_INTERNAL, _error_payload(HTTP_INTERNAL, exc.code, str(exc))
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
        return HTTP_INTERNAL, _error_payload(HTTP_INTERNAL, "internal_error", str(exc))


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
    proxy = _is_proxy_event(event)
    try:
        rt = runtime if runtime is not None else get_runtime()
    except Exception as exc:
        logger.exception("iris runtime initialization failed")
        status = HTTP_INTERNAL
        payload = _error_payload(status, "configuration_error", str(exc))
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
    """True when a wake was not finished: busy, failed, or its next wake is unarmed."""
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
    """Deployed Lambda function: handler() plus the wake redelivery contract.

    Wakes are asynchronous invocations, so a returned error would count as delivered.
    Only direct op=wake events are affected; every other response passes through,
    including retryable ones: direct and proxy callers of the other ops read
    `retryable` and redeliver themselves, and raising would discard their outcome.

    Args:
        event: Plain iris envelope dict or proxy event.
        context: Lambda context passed to handler().
        runtime: Optional runtime override for direct tests.

    Returns:
        The handler() response.

    Raises:
        WakeRetryError: A direct wake invocation was busy, hit a server-side error or
            could not schedule the wake of an active park.
    """
    response = handler(event, context, runtime=runtime)
    wake = isinstance(event, dict) and event.get("op") == "wake" and not _is_proxy_event(event)
    if wake and _needs_redelivery(response):
        raise WakeRetryError(json.dumps(response, separators=(",", ":")))
    return response


__all__ = ["WakeRetryError", "entrypoint", "handler"]
