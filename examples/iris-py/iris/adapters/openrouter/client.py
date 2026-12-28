"""Vendored thin OpenRouter chat-completions client over httpx.

The client never talks to the network unless the caller injects an explicit
transport and either the transport is not a real `httpx.HTTPTransport` (tests
inject `httpx.MockTransport`) or `IRIS_ALLOW_NETWORK=1` is set.

Wire behavior:
  - request body is exactly `ChatRequest.model_dump(mode="json", exclude_none=True)`
    serialized with sorted keys and compact separators for stable prompt caches;
  - for Anthropic/Claude models, which cache only on request, the body marks the end of
    the system prompt and of the history (`anthropic_cache=False` turns it off);
  - streaming SSE is aggregated into a `ChatResponse`, with `ModelTextDelta`
    events (and `ModelGenerationAborted` on mid-stream EOF/errors) returned in
    `ModelResult.events` or `ModelCallError.events`;
  - a provider that ignores `stream: true` and answers `application/json` is read as a
    non-streamed reply;
  - a busy service (no connection, 408/409/429/5xx, such an error inside a 200 reply, a
    reply that broke off) is waited for with the same request, for `busy_limit_s` from the
    first failure; giving up then is not retryable. A request that was sent and lost may be
    billed, so it is tried at most three times. Nothing is asked again once text or a tool
    call has arrived;
  - a request that cannot be sent as it is (bad URL or header) fails at once;
  - with a `deadline_at`, the whole call (every attempt, every read and every backoff
    sleep) ends before it: a wait that would pass it ends there, still retryable;
  - `on_text` receives a streamed reply's text as it arrives (the first piece at once,
    later ones joined), and `cancelled` is asked while the call waits; the connection is
    read on a worker thread (`exchange.py`), and hooks run on the calling thread only.
"""

from __future__ import annotations

import json
import math
import os
import random as _random
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING, cast

import httpx
from pydantic import ValidationError

from iris.adapters.openrouter.exchange import Exchange
from iris.adapters.openrouter.stream import (
    StreamAccumulator,
    _stream_error_message,
    classify_error,
    is_empty_balance,
    is_retryable_status,
    parse_usage,
    reply_text,
)
from iris.core.errors import ModelCallError
from iris.core.protocols import ModelResult
from iris.core.types import (
    ChatRequest,
    ChatResponse,
    ModelTextDelta,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from iris.core.types import ModelEvent

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_HTTP_REFERER = "https://github.com/iris-agent/iris"
DEFAULT_TITLE = "iris"
DEFAULT_BUSY_LIMIT_S = 300.0
DEFAULT_RETRY_BASE_DELAY_S = 0.5
MAX_RETRY_DELAY_S = 15.0
_RETRY_AFTER_JITTER_S = 0.5
_MAX_DOUBLINGS = 30
_MAX_BROKEN_TRIES = 3
_CLAUDE_WORD = re.compile(r"(?<![a-z])claude(?![a-z])")
DEFAULT_COMMIT_INTERVAL_S = 0.2
_POLL_S = 0.1
_CANCEL_POLL_S = 0.5
_HTTP_CLIENT_ERROR = 400
# Only these say the request cannot have reached the service, so nothing is billed.
_NEVER_SENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
# Our own request is at fault, so waiting cannot mend it.
_UNSENDABLE = (httpx.UnsupportedProtocol, httpx.LocalProtocolError, httpx.InvalidURL, UnicodeError)


def _is_anthropic_model(model: str) -> bool:
    """Return True when the model id routes to an Anthropic Claude model."""
    lowered = model.lower()
    return lowered.startswith("anthropic/") or _CLAUDE_WORD.search(lowered) is not None


def _add_anthropic_cache_control(body: dict[str, Any]) -> dict[str, Any]:
    """Mark the end of the system prompt and of the history, on content blocks.

    Every message that could carry a marker goes out in block form, marked or not, so that
    from call to call only the marker moves. The first one is shared between sessions.
    """
    messages: list[dict[str, Any]] = []
    marked: list[dict[str, Any]] = []
    for message in body["messages"]:
        text = message.get("content")
        if message["role"] == "assistant" or not isinstance(text, str) or not text.strip():
            messages.append(message)
            continue
        block = {"type": "text", "text": text}
        if message["role"] == "system" and not marked:
            marked.append(block)
        messages.append({**message, "content": [block]})
    last = next(
        (m["content"][0] for m in reversed(messages) if isinstance(m.get("content"), list)), None
    )
    if last is not None:
        marked.append(last)
    for block in marked:
        block["cache_control"] = {"type": "ephemeral"}
    return {**body, "messages": messages}


def _encode_body(body: dict[str, Any]) -> bytes:
    """Serialize a wire body deterministically with sorted keys."""
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def _decode_json_object(data: bytes) -> dict[str, Any] | None:
    """Parse bytes as a JSON object, returning None when invalid or non-object."""
    text = data.decode("utf-8", errors="replace")
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except ValueError:
        return None
    if isinstance(parsed, dict):
        return cast("dict[str, Any]", parsed)
    return None


def _parse_json_bytes(data: bytes, status_code: int) -> dict[str, Any]:
    """Parse response bytes into a dict, wrapping non-JSON bodies for audit."""
    parsed = _decode_json_object(data)
    if parsed is not None:
        return parsed
    text = data.decode("utf-8", errors="replace")
    if not text:
        return {"status_code": status_code, "body": ""}
    try:
        non_object = json.loads(text)
    except ValueError:
        return {"status_code": status_code, "body": text}
    return {"status_code": status_code, "body": non_object}


def _http_error_message(status_code: int, raw_response: dict[str, Any]) -> str:
    """Build a concise human-readable error message from a raw error body."""
    summary = ""
    error = raw_response.get("error")
    if isinstance(error, dict):
        error_dict = cast("dict[str, object]", error)
        message = error_dict.get("message")
        if isinstance(message, str):
            summary = message
    if not summary:
        body = raw_response.get("body")
        if isinstance(body, str):
            summary = body[:200]
    if summary:
        return f"OpenRouter HTTP {status_code}: {summary}"
    return f"OpenRouter HTTP {status_code}"


class _Deadline:
    """Wall-clock deadline of one `complete()` call (none means unbounded)."""

    def __init__(self, at: datetime | None, now: Callable[[], datetime]) -> None:
        """Remember the deadline and the clock it is measured on."""
        self._at = at
        self._now = now

    def remaining_s(self) -> float | None:
        """Seconds left, or None when there is no deadline."""
        if self._at is None:
            return None
        return (self._at - self._now()).total_seconds()

    def expired(self) -> bool:
        """True once no time is left."""
        remaining = self.remaining_s()
        return remaining is not None and remaining <= 0

    def timeout(self, base: httpx.Timeout) -> httpx.Timeout:
        """Per-phase HTTP timeouts, none of them longer than the time left."""
        remaining = self.remaining_s()
        if remaining is None:
            return base
        cap = max(remaining, 0.001)

        def limit(value: float | None) -> float:
            return cap if value is None else min(value, cap)

        return httpx.Timeout(
            connect=limit(base.connect),
            read=limit(base.read),
            write=limit(base.write),
            pool=limit(base.pool),
        )


def _deadline_error(body: dict[str, Any], events: list[ModelEvent] | None = None) -> ModelCallError:
    """The error for a call that ran out of time before the deadline (retryable)."""
    return ModelCallError(
        "OpenRouter call exceeded the invocation deadline",
        raw_request=body,
        events=[] if events is None else events,
        retryable=True,
    )


class _Hooks:
    """The caller's `on_text` and `cancelled`, run at their pace on the calling thread."""

    def __init__(
        self,
        on_text: Callable[[str], None] | None,
        cancelled: Callable[[], bool] | None,
        now: Callable[[], datetime],
        interval_s: float,
    ) -> None:
        """Hold the hooks of one call; either may be absent."""
        self.on_text = on_text
        self.cancelled = cancelled
        self._now = now
        self._interval_s = interval_s
        self._handed = 0
        self._handed_at: datetime | None = None
        self._asked_at = time.monotonic()

    def hand_over(self, parts: list[str], *, rest: bool = False) -> None:
        """Give `on_text` the pieces not yet given, when one is due (`rest`: now)."""
        if self.on_text is None or len(parts) == self._handed:
            return
        now = self._now()
        held_s = None if self._handed_at is None else (now - self._handed_at).total_seconds()
        if not rest and held_s is not None and held_s < self._interval_s:
            return
        piece = "".join(parts[self._handed :])
        self._handed, self._handed_at = len(parts), now
        self.on_text(piece)
        self._asked_at = -_CANCEL_POLL_S

    def cancel_due(self) -> bool:
        """Ask `cancelled` when a piece was handed over or it has not been asked lately."""
        if self.cancelled is None or time.monotonic() - self._asked_at < _CANCEL_POLL_S:
            return False
        self._asked_at = time.monotonic()
        return self.cancelled()


def _cancelled_error(
    body: dict[str, Any], events: list[ModelEvent] | None = None
) -> ModelCallError:
    """The error for a call its caller cancelled."""
    return ModelCallError(
        "OpenRouter call cancelled",
        raw_request=body,
        events=[] if events is None else events,
        retryable=False,
    )


@dataclass(slots=True)
class _Reply:
    """What one exchange brought back; streamed lines go to the accumulator."""

    status: int = 0
    headers: httpx.Headers | None = None
    content: bytes = b""
    whole: bool = False
    """A successful reply in one JSON document, whatever was asked for."""
    failure: BaseException | None = None


def _read(
    exchange: Exchange,
    accumulator: StreamAccumulator | None,
    hooks: _Hooks,
    deadline: _Deadline,
    body: dict[str, Any],
) -> _Reply:
    """Take an exchange to its end, running the hooks while it lasts and time remains."""
    reply = _Reply()
    while True:
        remaining = deadline.remaining_s()
        item = exchange.take(_POLL_S if remaining is None else max(0.0, min(_POLL_S, remaining)))
        kind, value = ("", None) if item is None else item
        if kind == "head":
            head = cast("tuple[int, httpx.Headers, bool]", value)
            reply.status, reply.headers, reply.whole = head
        elif kind == "body":
            reply.content = cast("bytes", value)
        elif kind == "error":
            reply.failure = cast("BaseException", value)
            return reply
        elif kind == "end":
            return reply
        elif kind == "line" and accumulator is not None:
            accumulator.process_line(cast("str", value))
            if accumulator.saw_done or accumulator.error_message is not None:
                return reply
        # A body is complete, and `end` follows it at once.
        if kind != "body" and deadline.expired():
            events = None
            if accumulator is not None:
                hooks.hand_over(accumulator.text_parts, rest=True)
                events = accumulator.events_for_abort("deadline")
            raise _deadline_error(body, events)
        _run_hooks(hooks, accumulator, body)


def _run_hooks(hooks: _Hooks, accumulator: StreamAccumulator | None, body: dict[str, Any]) -> None:
    """Hand over due text and stop the call if its caller cancelled it."""
    if accumulator is not None:
        hooks.hand_over(accumulator.text_parts)
    if not hooks.cancel_due():
        return
    events = None
    if accumulator is not None:
        hooks.hand_over(accumulator.text_parts, rest=True)
        events = accumulator.events_for_abort("cancelled")
    raise _cancelled_error(body, events)


@dataclass(slots=True)
class _Failure:
    """One try that failed, and whether to wait and send it again."""

    error: ModelCallError
    busy: bool = False
    visible: bool = False
    """Text or a tool call had arrived, so it is never asked for again."""
    broke_off: bool = False
    """The request was sent and its reply lost or cut: it may be billed."""
    cause: BaseException | None = None


def _visible(accumulator: StreamAccumulator) -> bool:
    return bool(accumulator.text_parts or accumulator.tool_calls)


def _failure_of(
    reply: _Reply, accumulator: StreamAccumulator | None, body: dict[str, Any]
) -> _Failure | None:
    """The failure an exchange ended in, if its transport or HTTP status says so."""
    failure = reply.failure
    if isinstance(failure, _UNSENDABLE):
        # Its message may quote a header, so neither it nor the exception goes on.
        msg = f"OpenRouter request could not be sent ({type(failure).__name__})"
        return _Failure(ModelCallError(msg, raw_request=body, retryable=False))
    if failure is not None and not isinstance(failure, httpx.TransportError):
        raise failure
    sent = failure is not None and not isinstance(failure, _NEVER_SENT)
    if reply.status >= _HTTP_CLIENT_ERROR:
        raw_error = _parse_json_bytes(reply.content, reply.status)
        busy = is_retryable_status(reply.status) and not is_empty_balance(raw_error.get("error"))
        error = ModelCallError(
            _http_error_message(reply.status, raw_error),
            raw_request=body,
            raw_response=raw_error,
            retryable=busy,
        )
        return _Failure(error, busy=busy, broke_off=sent, cause=failure)
    if failure is None:
        return None
    if accumulator is not None and reply.status:
        # Text may have been handed over: the caller decides whether to ask again.
        error = ModelCallError(
            f"OpenRouter stream transport error: {failure}",
            raw_request=body,
            raw_response=accumulator.raw_response(),
            events=accumulator.events_for_abort("stream_eof"),
        )
        return _Failure(
            error,
            busy=True,
            visible=_visible(accumulator),
            broke_off=sent,
            cause=failure,
        )
    error = ModelCallError(f"OpenRouter transport error: {failure}", raw_request=body)
    return _Failure(error, busy=True, broke_off=sent, cause=failure)


def _asked_delay_s(headers: httpx.Headers | None, now: datetime) -> float | None:
    """How long the service asked to be left alone (`retry-after-ms` or `Retry-After`)."""
    if headers is None:
        return None
    for name, unit_s in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        try:
            asked = float(headers.get(name, "")) * unit_s
        except ValueError:
            continue
        if math.isfinite(asked) and asked >= 0:
            return asked
    try:
        at = parsedate_to_datetime(headers.get("retry-after", ""))
    except ValueError:
        return None
    # A date without a zone is UTC in HTTP.
    return max(0.0, (at.replace(tzinfo=at.tzinfo or UTC) - now).total_seconds())


class _BusyWait:
    """The waits of one call."""

    def __init__(
        self,
        limit_s: float,
        first_s: float,
        sleep: Callable[[float], None],
        random: Callable[[], float],
        now: Callable[[], datetime],
    ) -> None:
        """Count the tries of one call against `limit_s`."""
        self._limit_s = limit_s
        self._first_s = first_s
        self._sleep = sleep
        self._random = random
        self._now = now
        self._tries = 0
        self._broken = 0
        self._since: datetime | None = None

    def _pause_s(self, asked_s: float | None) -> float:
        base = min(self._first_s * 2.0 ** min(self._tries, _MAX_DOUBLINGS), MAX_RETRY_DELAY_S)
        self._tries += 1
        pause = base / 2 + self._random() * base / 2
        if asked_s is None:
            return pause
        return max(pause, asked_s) + self._random() * _RETRY_AFTER_JITTER_S

    def next(
        self,
        failure: _Failure,
        headers: httpx.Headers | None,
        deadline: _Deadline,
        cancelled: Callable[[], bool] | None,
    ) -> None:
        """Return when it is time to ask again; otherwise raise the call's error."""
        error = failure.error
        if not failure.busy or failure.visible or self._limit_s == 0:
            raise error from failure.cause
        now = self._now()
        self._since = self._since or now
        self._broken += failure.broke_off
        pause = self._pause_s(_asked_delay_s(headers, now))
        waited = (now - self._since).total_seconds()
        if self._broken >= _MAX_BROKEN_TRIES or waited + pause > self._limit_s:
            # Not retryable, so that the core does not multiply the wait.
            error.retryable = False
            raise error from failure.cause
        remaining = deadline.remaining_s()
        if remaining is not None and pause >= remaining:
            # Still busy and retryable at the deadline, so that the core pauses the run.
            while (left := deadline.remaining_s() or 0.0) > 0:
                self._doze(left, error.raw_request, cancelled)
            raise error from failure.cause
        while pause > 0:
            self._doze(pause, error.raw_request, cancelled)
            pause -= _CANCEL_POLL_S

    def _doze(
        self,
        left_s: float,
        body: dict[str, Any] | None,
        cancelled: Callable[[], bool] | None,
    ) -> None:
        """Sleep one piece of a pause, then ask `cancelled`."""
        self._sleep(min(left_s, _CANCEL_POLL_S))
        if cancelled is not None and cancelled():
            raise _cancelled_error(body or {})


class OpenRouterClient:
    """Thin synchronous OpenRouter ModelClient over an injected httpx.Client."""

    def __init__(  # noqa: PLR0913  # constructor config surface is intentionally explicit
        self,
        http: httpx.Client,
        *,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        referer: str = DEFAULT_HTTP_REFERER,
        title: str = DEFAULT_TITLE,
        busy_limit_s: float = DEFAULT_BUSY_LIMIT_S,
        retry_base_delay_s: float = DEFAULT_RETRY_BASE_DELAY_S,
        sleep: Callable[[float], None] | None = None,
        random: Callable[[], float] | None = None,
        anthropic_cache: bool = True,
        now: Callable[[], datetime] | None = None,
        commit_interval_s: float = DEFAULT_COMMIT_INTERVAL_S,
    ) -> None:
        """Create a client over `http`, guarded against accidental real network use.

        `busy_limit_s` is how long one call goes on asking a busy service, counted from
        its first failure; 0 never waits and leaves retrying to the caller.
        """
        _ensure_safe_transport(http)
        if busy_limit_s < 0:
            msg = "busy_limit_s must be non-negative"
            raise ValueError(msg)
        if retry_base_delay_s < 0:
            msg = "retry_base_delay_s must be non-negative"
            raise ValueError(msg)
        if not base_url:
            msg = "base_url must not be empty"
            raise ValueError(msg)
        self._http = http
        self._api_key = api_key
        self._base_url = base_url
        self._referer = referer
        self._title = title
        self._busy_limit_s = busy_limit_s
        self._retry_base_delay_s = retry_base_delay_s
        self._sleep: Callable[[float], None] = time.sleep if sleep is None else sleep
        self._random: Callable[[], float] = _random.random if random is None else random
        self._anthropic_cache = anthropic_cache
        self._commit_interval_s = commit_interval_s
        self._now: Callable[[], datetime] = (lambda: datetime.now(UTC)) if now is None else now

    @property
    def endpoint(self) -> str:
        """Full chat/completions URL for this client's base URL."""
        return f"{self._base_url.rstrip('/')}/chat/completions"

    def _headers(self, *, stream: bool) -> dict[str, str]:
        """Build request headers including auth and OpenRouter attribution."""
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
            "HTTP-Referer": self._referer,
            "X-Title": self._title,
        }

    def _build_body(self, request: ChatRequest) -> dict[str, Any]:
        """Serialize ChatRequest to the exact wire body, optionally caching prefix."""
        body = request.model_dump(mode="json", exclude_none=True)
        if self._anthropic_cache and _is_anthropic_model(request.model):
            return _add_anthropic_cache_control(body)
        return body

    def complete(
        self,
        request: ChatRequest,
        deadline_at: datetime | None = None,
        on_text: Callable[[str], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> ModelResult:
        """Send one chat completion request and return raw wire data plus events.

        Args:
            request: Wire-level chat request.
            deadline_at: Aware instant by which the call (retries and backoff included)
                must be over; a call that cannot finish raises a retryable ModelCallError.
            on_text: Receives a streamed reply's text, in order, while it arrives. Once it
                has been called, or a tool call has arrived, the call is never retried here.
            cancelled: Asked while the call waits; when true the upstream call is closed
                and a ModelCallError raised.
        """
        body = self._build_body(request)
        deadline = _Deadline(deadline_at, self._now)
        hooks = _Hooks(on_text, cancelled, self._now, self._commit_interval_s)
        headers = self._headers(stream=request.stream is True)
        if on_text is not None or cancelled is not None or deadline_at is not None:
            # A connection of its own, so its socket is known and can be shut down.
            headers["Connection"] = "close"
        payload = _encode_body(body)
        wait = _BusyWait(
            self._busy_limit_s, self._retry_base_delay_s, self._sleep, self._random, self._now
        )
        while True:
            if deadline.expired():
                raise _deadline_error(body)
            accumulator = StreamAccumulator() if request.stream else None
            with Exchange(
                self._http,
                self.endpoint,
                content=payload,
                headers=headers,
                timeout=deadline.timeout(self._http.timeout),
                lines=accumulator is not None,
            ) as exchange:
                reply = _read(exchange, accumulator, hooks, deadline, body)
            if reply.whole:
                accumulator = None
            if accumulator is not None:
                hooks.hand_over(accumulator.text_parts, rest=True)
            outcome: ModelResult | _Failure | None = _failure_of(reply, accumulator, body)
            if outcome is None:
                if accumulator is not None:
                    outcome = self._finish_stream(body, accumulator)
                else:
                    outcome = self._parse_non_streaming_success(body, reply.content)
            if isinstance(outcome, ModelResult):
                return outcome
            wait.next(outcome, reply.headers, deadline, cancelled)

    def _parse_non_streaming_success(
        self, body: dict[str, Any], content: bytes
    ) -> ModelResult | _Failure:
        """Parse a 2xx non-streaming response body into a result or a reported failure."""
        raw_response = _decode_json_object(content)
        if raw_response is None:
            msg = "invalid OpenRouter response: expected a JSON object"
            raise ModelCallError(
                msg,
                raw_request=body,
                raw_response=_parse_json_bytes(content, 200),
                retryable=False,
            )
        upstream_error = raw_response.get("error")
        if upstream_error is not None:
            retryable, busy = classify_error(upstream_error)
            error = ModelCallError(
                _stream_error_message(upstream_error),
                raw_request=body,
                raw_response=raw_response,
                retryable=retryable,
            )
            return _Failure(error, busy=busy)
        try:
            # Usage is read apart: one unusable count must not fail the call.
            response = ChatResponse.model_validate(_readable(raw_response))
        except ValidationError as exc:
            msg = f"invalid OpenRouter response: {exc}"
            raise ModelCallError(
                msg,
                raw_request=body,
                raw_response=raw_response,
                retryable=False,
            ) from exc
        parsed_usage = parse_usage(raw_response.get("usage"))
        if parsed_usage is not None:
            response = response.model_copy(update={"usage": parsed_usage})
        events: list[ModelEvent] = []
        if response.choices:
            text = response.choices[0].message.content
            if isinstance(text, str) and text:
                events.append(ModelTextDelta(text=text))
        cost = response.usage.cost if response.usage is not None else None
        return ModelResult(
            raw_request=body,
            raw_response=raw_response,
            response=response,
            events=events,
            cost_usd=cost,
        )

    def _finish_stream(
        self, body: dict[str, Any], accumulator: StreamAccumulator
    ) -> ModelResult | _Failure:
        """Turn an accumulator into success or a mid-stream failure."""
        if accumulator.error_message is not None:
            error = ModelCallError(
                accumulator.error_message,
                raw_request=body,
                raw_response=accumulator.error_response(),
                events=accumulator.events_for_abort("stream_error"),
                retryable=accumulator.error_retryable,
            )
            return _Failure(error, busy=accumulator.error_busy, visible=_visible(accumulator))
        if not accumulator.saw_done or accumulator.finish_reason is None:
            where = "without a finish_reason" if accumulator.saw_done else "before [DONE]"
            error = ModelCallError(
                f"OpenRouter stream ended {where}",
                raw_request=body,
                raw_response=accumulator.raw_response(),
                events=accumulator.events_for_abort("stream_eof"),
            )
            return _Failure(
                error, busy=True, visible=_visible(accumulator), broke_off=accumulator.saw_chunk
            )
        return ModelResult(
            raw_request=body,
            raw_response=accumulator.raw_response(),
            response=accumulator.build_response(),
            events=list(accumulator.events),
            cost_usd=accumulator.cost_usd(),
        )


def _readable(reply: dict[str, Any]) -> dict[str, Any]:
    """The reply as it is validated: no usage, and a refusal in place of missing content."""
    readable = {key: value for key, value in reply.items() if key != "usage"}
    choices = readable.get("choices")
    if isinstance(choices, list):
        readable["choices"] = [_with_reply_text(choice) for choice in cast("list[Any]", choices)]
    return readable


def _with_reply_text(choice: object) -> object:
    if not isinstance(choice, dict):
        return choice
    choice_dict = cast("dict[str, object]", choice)
    message = choice_dict.get("message")
    if not isinstance(message, dict):
        return choice_dict
    message_dict = cast("dict[str, object]", message)
    return {**choice_dict, "message": {**message_dict, "content": reply_text(message_dict)}}


def _ensure_safe_transport(http: httpx.Client) -> None:
    """Refuse real network transports unless IRIS_ALLOW_NETWORK=1."""
    if os.environ.get("IRIS_ALLOW_NETWORK") == "1":
        return
    transport = getattr(http, "_transport", None)
    if transport is None or isinstance(transport, httpx.HTTPTransport):
        msg = (
            "OpenRouterClient refuses a real/network httpx transport: inject an explicit "
            "httpx.MockTransport (or custom BaseTransport) or set IRIS_ALLOW_NETWORK=1"
        )
        raise RuntimeError(msg)
