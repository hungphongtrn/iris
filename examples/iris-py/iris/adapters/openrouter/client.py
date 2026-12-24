"""Vendored thin OpenRouter chat-completions client over httpx.

The client never talks to the network unless the caller injects an explicit
transport and either the transport is not a real `httpx.HTTPTransport` (tests
inject `httpx.MockTransport`) or `IRIS_ALLOW_NETWORK=1` is set.

Wire behavior:
  - request body is exactly `ChatRequest.model_dump(mode="json", exclude_none=True)`
    serialized with sorted keys and compact separators for stable prompt caches;
  - optional `anthropic_cache=True` adds an ephemeral `cache_control` breakpoint to
    the frozen system message for Anthropic/Claude models via OpenRouter;
  - streaming SSE is aggregated into a `ChatResponse`, with `ModelTextDelta`
    events (and `ModelGenerationAborted` on mid-stream EOF/errors) returned in
    `ModelResult.events` or `ModelCallError.events`;
  - a provider that ignores `stream: true` and answers `application/json` is read as a
    non-streamed reply;
  - HTTP 429/5xx retries use injectable exponential backoff `sleep`;
  - with a `deadline_at`, the whole call (every attempt, every read and every backoff
    sleep) ends before it: a retry that cannot finish in time is not started;
  - `on_text` receives a streamed reply's text as it arrives (the first piece at once,
    later ones joined), and `cancelled` is asked while the call waits; the connection is
    read on a worker thread (`exchange.py`), and hooks run on the calling thread only.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast

import httpx
from pydantic import ValidationError

from iris.adapters.openrouter.exchange import Exchange
from iris.adapters.openrouter.stream import (
    StreamAccumulator,
    _stream_error_message,
    _stream_error_retryable,
    is_retryable_status,
    parse_usage,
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
DEFAULT_MAX_RETRIES = 2
DEFAULT_RETRY_BASE_DELAY_S = 0.5
MAX_RETRY_DELAY_S = 60.0
DEFAULT_COMMIT_INTERVAL_S = 0.2
_POLL_S = 0.1
_CANCEL_POLL_S = 0.5
_HTTP_CLIENT_ERROR = 400


def _is_anthropic_model(model: str) -> bool:
    """Return True when the model id routes to an Anthropic Claude model."""
    lowered = model.lower()
    return lowered.startswith("anthropic/") or "claude" in lowered


def _add_anthropic_cache_control(body: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of body with cache_control on the first system message."""
    messages = body.get("messages")
    if not isinstance(messages, list):
        return body
    message_list = cast("list[object]", messages)
    updated_messages: list[object] = []
    annotated = False
    for raw_message in message_list:
        if not annotated and isinstance(raw_message, dict):
            message = cast("dict[str, object]", raw_message)
            content = message.get("content")
            if message.get("role") == "system" and isinstance(content, str) and content:
                patched = dict(message)
                patched["content"] = [
                    {
                        "type": "text",
                        "text": content,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
                updated_messages.append(patched)
                annotated = True
                continue
        updated_messages.append(raw_message)
    if not annotated:
        return body
    patched_body = dict(body)
    patched_body["messages"] = updated_messages
    return patched_body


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

    def fits(self, delay_s: float) -> bool:
        """True when a pause of `delay_s` still leaves time to act afterwards."""
        remaining = self.remaining_s()
        return remaining is None or delay_s < remaining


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
    retry_after: str | None = None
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
            head = cast("tuple[int, str | None, bool]", value)
            reply.status, reply.retry_after, reply.whole = head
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


def _error_of(
    reply: _Reply, accumulator: StreamAccumulator | None, body: dict[str, Any]
) -> ModelCallError | None:
    """The error an exchange ended in, if any; `retryable` says whether to send it again."""
    failure = reply.failure
    if failure is not None:
        if not isinstance(failure, httpx.TransportError):
            raise failure
        if accumulator is not None and 0 < reply.status < _HTTP_CLIENT_ERROR:
            # Text may have been handed over: the caller decides whether to ask again.
            msg = f"OpenRouter stream transport error: {failure}"
            raise ModelCallError(
                msg,
                raw_request=body,
                raw_response=accumulator.raw_response(),
                events=accumulator.events_for_abort("stream_eof"),
                retryable=True,
            ) from failure
        msg = f"OpenRouter transport error: {failure}"
        return ModelCallError(msg, raw_request=body, retryable=True)
    if reply.status < _HTTP_CLIENT_ERROR:
        return None
    raw_error = _parse_json_bytes(reply.content, reply.status)
    return ModelCallError(
        _http_error_message(reply.status, raw_error),
        raw_request=body,
        raw_response=raw_error,
        retryable=is_retryable_status(reply.status),
    )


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
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_base_delay_s: float = DEFAULT_RETRY_BASE_DELAY_S,
        sleep: Callable[[float], None] | None = None,
        anthropic_cache: bool = False,
        now: Callable[[], datetime] | None = None,
        commit_interval_s: float = DEFAULT_COMMIT_INTERVAL_S,
    ) -> None:
        """Create a client over `http`, guarded against accidental real network use."""
        _ensure_safe_transport(http)
        if max_retries < 0:
            msg = "max_retries must be non-negative"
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
        self._max_retries = max_retries
        self._retry_base_delay_s = retry_base_delay_s
        self._sleep: Callable[[float], None] = time.sleep if sleep is None else sleep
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

    def _retry_delay(self, attempt_index: int, retry_after: str | None) -> float:
        """Compute exponential backoff delay honoring Retry-After when larger."""
        delay = self._retry_base_delay_s * (2**attempt_index)
        if retry_after is not None:
            try:
                header_delay = float(retry_after)
            except ValueError:
                header_delay = 0.0
            delay = max(delay, header_delay)
        return min(delay, MAX_RETRY_DELAY_S)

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
                has been called the call is never retried here.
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
        for attempt_index in range(self._max_retries + 1):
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
            error = _error_of(reply, accumulator, body)
            if error is None:
                if accumulator is not None:
                    return self._finish_stream(body, accumulator)
                return self._parse_non_streaming_success(body, reply.content)
            if error.retryable and attempt_index < self._max_retries:
                delay = self._retry_delay(attempt_index, reply.retry_after)
                if self._backoff(deadline, delay, body, cancelled):
                    continue
            raise error from reply.failure
        msg = "OpenRouter retry loop exhausted unexpectedly"
        raise ModelCallError(msg, raw_request=body, retryable=True)

    def _parse_non_streaming_success(self, body: dict[str, Any], content: bytes) -> ModelResult:
        """Parse a 2xx non-streaming response body into a ModelResult."""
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
            raise ModelCallError(
                _stream_error_message(upstream_error),
                raw_request=body,
                raw_response=raw_response,
                retryable=_stream_error_retryable(upstream_error),
            )
        try:
            response = ChatResponse.model_validate(raw_response)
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

    def _backoff(
        self,
        deadline: _Deadline,
        delay_s: float,
        body: dict[str, Any],
        cancelled: Callable[[], bool] | None,
    ) -> bool:
        """Sleep before a retry; False (no sleep) when the deadline would pass first."""
        if not deadline.fits(delay_s):
            return False
        if cancelled is None:
            self._sleep(delay_s)
            return True
        while delay_s > 0:
            self._sleep(min(delay_s, _CANCEL_POLL_S))
            delay_s -= _CANCEL_POLL_S
            if cancelled():
                raise _cancelled_error(body)
        return True

    def _finish_stream(self, body: dict[str, Any], accumulator: StreamAccumulator) -> ModelResult:
        """Turn an accumulator into success or a mid-stream failure."""
        if accumulator.error_message is not None:
            msg = accumulator.error_message
            raise ModelCallError(
                msg,
                raw_request=body,
                raw_response=accumulator.error_response(),
                events=accumulator.events_for_abort("stream_error"),
                retryable=accumulator.error_retryable,
            )
        if not accumulator.saw_done:
            msg = "OpenRouter stream ended before [DONE]"
            raise ModelCallError(
                msg,
                raw_request=body,
                raw_response=accumulator.raw_response(),
                events=accumulator.events_for_abort("stream_eof"),
                retryable=True,
            )
        return ModelResult(
            raw_request=body,
            raw_response=accumulator.raw_response(),
            response=accumulator.build_response(),
            events=list(accumulator.events),
            cost_usd=accumulator.cost_usd(),
        )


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
