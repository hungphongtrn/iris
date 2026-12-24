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
  - HTTP 429/5xx retries use injectable exponential backoff `sleep`;
  - with a `deadline_at`, the whole call (every attempt, every read and every backoff
    sleep) ends before it: a retry that cannot finish in time is not started.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast

import httpx
from pydantic import ValidationError

from iris.core.errors import ModelCallError
from iris.core.protocols import ModelResult
from iris.core.types import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    Choice,
    FunctionCall,
    ModelGenerationAborted,
    ModelTextDelta,
    ToolCall,
    Usage,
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
_HTTP_CLIENT_ERROR = 400
_HTTP_TOO_MANY_REQUESTS = 429
_HTTP_SERVER_ERROR = 500
_HTTP_SERVER_ERROR_MAX = 600


def _is_retryable_status(status_code: int) -> bool:
    """Return True for HTTP 429 and 5xx responses."""
    return (
        status_code == _HTTP_TOO_MANY_REQUESTS
        or _HTTP_SERVER_ERROR <= status_code < _HTTP_SERVER_ERROR_MAX
    )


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


def _int_field(value: object, default: int = 0) -> int:
    """Coerce a usage integer field defensively."""
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return default
    return default


def _float_field(value: object) -> float | None:
    """Coerce an optional usage cost field to float."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _parse_usage(raw: object) -> Usage | None:
    """Parse an OpenRouter usage object including optional cost."""
    if not isinstance(raw, dict):
        return None
    usage_dict = cast("dict[str, object]", raw)
    prompt_tokens = _int_field(usage_dict.get("prompt_tokens"))
    completion_tokens = _int_field(usage_dict.get("completion_tokens"))
    total_raw = usage_dict.get("total_tokens")
    total_tokens = prompt_tokens + completion_tokens if total_raw is None else _int_field(total_raw)
    cost = _float_field(usage_dict.get("cost"))
    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cost=cost,
    )


def _stream_error_retryable(error: object) -> bool:
    """Decide whether an in-stream OpenRouter error is retryable."""
    if isinstance(error, dict):
        error_dict = cast("dict[str, object]", error)
        code = error_dict.get("code")
        if isinstance(code, int) and not isinstance(code, bool):
            return _is_retryable_status(code)
        if isinstance(code, str):
            try:
                return _is_retryable_status(int(code))
            except ValueError:
                lowered = code.lower()
                return not lowered.startswith(("invalid", "auth", "permission", "not_found"))
    return True


def _stream_error_message(error: object) -> str:
    """Extract a message from an in-stream OpenRouter error object."""
    if isinstance(error, dict):
        error_dict = cast("dict[str, object]", error)
        message = error_dict.get("message")
        if isinstance(message, str) and message:
            return f"OpenRouter stream error: {message}"
        code = error_dict.get("code")
        if code is not None:
            return f"OpenRouter stream error code {code}"
    return "OpenRouter stream error"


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


@dataclass(slots=True)
class _ToolCallParts:
    """Accumulated streaming tool-call fragments for one choice index."""

    call_id: str | None = None
    name: str | None = None
    arguments: list[str] = field(default_factory=list)


class _StreamAccumulator:
    """Aggregate OpenRouter SSE chunks into events and a ChatResponse."""

    def __init__(self) -> None:
        """Initialize empty streaming state."""
        self.events: list[ModelEvent] = []
        self.chunks: list[dict[str, object]] = []
        self.text_parts: list[str] = []
        self.tool_calls: dict[int, _ToolCallParts] = {}
        self.response_id: str | None = None
        self.model: str | None = None
        self.created: int | None = None
        self.finish_reason: str | None = None
        self.usage: Usage | None = None
        self.saw_done = False
        self.error_message: str | None = None
        self.error_payload: object = None
        self.error_retryable = True

    def process_line(self, raw_line: str) -> None:
        """Process one SSE line from the upstream response."""
        line = raw_line.rstrip("\r\n")
        if not line.startswith("data:"):
            return
        payload = line[5:].removeprefix(" ").strip()
        if not payload:
            return
        if payload == "[DONE]":
            self.saw_done = True
            return
        self._handle_payload(payload)

    def _handle_payload(self, payload: str) -> None:
        """Parse one SSE data payload as JSON and apply it."""
        try:
            parsed = json.loads(payload)
        except ValueError as exc:
            self._set_error(f"invalid SSE JSON: {exc}", None, retryable=True)
            return
        if not isinstance(parsed, dict):
            self._set_error("invalid SSE chunk: expected JSON object", parsed, retryable=True)
            return
        chunk = cast("dict[str, object]", parsed)
        if "error" in chunk:
            error = chunk.get("error")
            self._set_error(
                _stream_error_message(error),
                error,
                retryable=_stream_error_retryable(error),
            )
            return
        self._apply_chunk(chunk)

    def _set_error(self, message: str, payload: object, *, retryable: bool) -> None:
        """Record an in-stream error and stop consuming chunks."""
        self.error_message = message
        self.error_payload = payload
        self.error_retryable = retryable

    def _apply_chunk(self, chunk: dict[str, object]) -> None:
        """Apply one parsed OpenRouter chat.completion.chunk object."""
        self.chunks.append(chunk)
        chunk_id = chunk.get("id")
        if isinstance(chunk_id, str):
            self.response_id = chunk_id
        model = chunk.get("model")
        if isinstance(model, str):
            self.model = model
        created = chunk.get("created")
        if isinstance(created, int) and not isinstance(created, bool):
            self.created = created
        usage = _parse_usage(chunk.get("usage"))
        if usage is not None:
            self.usage = usage
        choices = chunk.get("choices")
        if isinstance(choices, list) and choices:
            choice = choices[0]
            if isinstance(choice, dict):
                self._apply_choice(cast("dict[str, object]", choice))

    def _apply_choice(self, choice: dict[str, object]) -> None:
        """Apply one choice's delta and finish_reason."""
        delta = choice.get("delta")
        if isinstance(delta, dict):
            self._apply_delta(cast("dict[str, object]", delta))
        finish_reason = choice.get("finish_reason")
        if isinstance(finish_reason, str):
            self.finish_reason = finish_reason

    def _apply_delta(self, delta: dict[str, object]) -> None:
        """Apply assistant text/tool-call fragments from a delta object."""
        content = delta.get("content")
        if isinstance(content, str) and content:
            self.text_parts.append(content)
            self.events.append(ModelTextDelta(text=content))
        raw_calls = delta.get("tool_calls")
        if isinstance(raw_calls, list):
            for position, raw_call in enumerate(raw_calls):
                if isinstance(raw_call, dict):
                    self._apply_tool_call(position, cast("dict[str, object]", raw_call))

    def _apply_tool_call(self, position: int, call: dict[str, object]) -> None:
        """Merge one tool_call delta fragment by its index."""
        index_raw = call.get("index")
        index = (
            index_raw
            if isinstance(index_raw, int) and not isinstance(index_raw, bool)
            else position
        )
        parts = self.tool_calls.setdefault(index, _ToolCallParts())
        call_id = call.get("id")
        if isinstance(call_id, str) and call_id:
            parts.call_id = call_id
        function = call.get("function")
        if isinstance(function, dict):
            function_dict = cast("dict[str, object]", function)
            name = function_dict.get("name")
            if isinstance(name, str) and name:
                parts.name = name
            arguments = function_dict.get("arguments")
            if isinstance(arguments, str):
                parts.arguments.append(arguments)

    def text(self) -> str:
        """Return accumulated assistant text."""
        return "".join(self.text_parts)

    def build_tool_calls(self) -> list[ToolCall]:
        """Return assembled tool calls sorted by streaming index."""
        calls: list[ToolCall] = []
        for index in sorted(self.tool_calls):
            parts = self.tool_calls[index]
            calls.append(
                ToolCall(
                    id=parts.call_id or f"call_{index}",
                    function=FunctionCall(
                        name=parts.name or "",
                        arguments="".join(parts.arguments),
                    ),
                )
            )
        return calls

    def build_response(self) -> ChatResponse:
        """Build the aggregated ChatResponse from streamed chunks."""
        message = ChatMessage(
            role="assistant",
            content=self.text() or None,
            tool_calls=self.build_tool_calls() or None,
        )
        choices = (
            [Choice(index=0, message=message, finish_reason=self.finish_reason)]
            if self.chunks
            else []
        )
        return ChatResponse(
            id=self.response_id,
            model=self.model,
            created=self.created,
            choices=choices,
            usage=self.usage,
        )

    def raw_response(self) -> dict[str, Any]:
        """Build the raw audit JSON for a streamed response."""
        raw = self.build_response().model_dump(mode="json", exclude_none=True)
        if self.chunks:
            raw["stream_chunks"] = list(self.chunks)
        return raw

    def error_response(self) -> dict[str, Any]:
        """Build raw audit JSON for an in-stream error."""
        return {"error": self.error_payload, "stream_chunks": list(self.chunks)}

    def events_for_abort(self, reason: str) -> list[ModelEvent]:
        """Return partial events plus a ModelGenerationAborted notice."""
        return [*self.events, ModelGenerationAborted(reason=reason)]

    def cost_usd(self) -> float | None:
        """Return the upstream-reported cost in USD when available."""
        if self.usage is None:
            return None
        return self.usage.cost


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

    def complete(self, request: ChatRequest, deadline_at: datetime | None = None) -> ModelResult:
        """Send one chat completion request and return raw wire data plus events.

        Args:
            request: Wire-level chat request.
            deadline_at: Aware instant by which the call (retries and backoff included)
                must be over; a call that cannot finish raises a retryable ModelCallError.
        """
        body = self._build_body(request)
        deadline = _Deadline(deadline_at, self._now)
        if request.stream:
            return self._complete_streaming(body, deadline)
        return self._complete_non_streaming(body, deadline)

    def _complete_non_streaming(self, body: dict[str, Any], deadline: _Deadline) -> ModelResult:
        """Execute a non-streaming chat completion with 429/5xx retries."""
        payload = _encode_body(body)
        headers = self._headers(stream=False)
        attempts = self._max_retries + 1
        for attempt_index in range(attempts):
            if deadline.expired():
                raise _deadline_error(body)
            try:
                response = self._http.post(
                    self.endpoint,
                    content=payload,
                    headers=headers,
                    timeout=deadline.timeout(self._http.timeout),
                )
            except httpx.TransportError as exc:
                if attempt_index < self._max_retries and self._backoff(
                    deadline, self._retry_delay(attempt_index, None)
                ):
                    continue
                msg = f"OpenRouter transport error: {exc}"
                raise ModelCallError(msg, raw_request=body, retryable=True) from exc
            status_code = response.status_code
            if _is_retryable_status(status_code):
                raw_error = _parse_json_bytes(response.content, status_code)
                delay = self._retry_delay(attempt_index, response.headers.get("retry-after"))
                if attempt_index < self._max_retries and self._backoff(deadline, delay):
                    continue
                msg = _http_error_message(status_code, raw_error)
                raise ModelCallError(
                    msg,
                    raw_request=body,
                    raw_response=raw_error,
                    retryable=True,
                )
            if status_code >= _HTTP_CLIENT_ERROR:
                raw_error = _parse_json_bytes(response.content, status_code)
                msg = _http_error_message(status_code, raw_error)
                raise ModelCallError(
                    msg,
                    raw_request=body,
                    raw_response=raw_error,
                    retryable=False,
                )
            return self._parse_non_streaming_success(body, response.content)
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
        parsed_usage = _parse_usage(raw_response.get("usage"))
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

    def _backoff(self, deadline: _Deadline, delay_s: float) -> bool:
        """Sleep before a retry; False (no sleep) when the deadline would pass first."""
        if not deadline.fits(delay_s):
            return False
        self._sleep(delay_s)
        return True

    def _complete_streaming(self, body: dict[str, Any], deadline: _Deadline) -> ModelResult:
        """Execute a streaming chat completion, aggregating SSE chunks."""
        payload = _encode_body(body)
        headers = self._headers(stream=True)
        attempts = self._max_retries + 1
        for attempt_index in range(attempts):
            if deadline.expired():
                raise _deadline_error(body)
            accumulator = _StreamAccumulator()
            retry_status = False
            error_status = False
            raw_error: dict[str, Any] = {}
            retry_after: str | None = None
            status_code = 0
            try:
                with self._http.stream(
                    "POST",
                    self.endpoint,
                    content=payload,
                    headers=headers,
                    timeout=deadline.timeout(self._http.timeout),
                ) as response:
                    status_code = response.status_code
                    retry_header = response.headers.get("retry-after")
                    retry_after = retry_header if isinstance(retry_header, str) else None
                    if _is_retryable_status(status_code):
                        raw_error = _parse_json_bytes(response.read(), status_code)
                        retry_status = True
                    elif status_code >= _HTTP_CLIENT_ERROR:
                        raw_error = _parse_json_bytes(response.read(), status_code)
                        error_status = True
                    else:
                        self._consume_sse(response, accumulator, body, deadline)
            except httpx.TransportError as exc:
                if attempt_index < self._max_retries and self._backoff(
                    deadline, self._retry_delay(attempt_index, retry_after)
                ):
                    continue
                msg = f"OpenRouter transport error: {exc}"
                raise ModelCallError(msg, raw_request=body, retryable=True) from exc
            if retry_status:
                if attempt_index < self._max_retries and self._backoff(
                    deadline, self._retry_delay(attempt_index, retry_after)
                ):
                    continue
                msg = _http_error_message(status_code, raw_error)
                raise ModelCallError(
                    msg,
                    raw_request=body,
                    raw_response=raw_error,
                    retryable=True,
                )
            if error_status:
                msg = _http_error_message(status_code, raw_error)
                raise ModelCallError(
                    msg,
                    raw_request=body,
                    raw_response=raw_error,
                    retryable=False,
                )
            return self._finish_stream(body, accumulator)
        msg = "OpenRouter retry loop exhausted unexpectedly"
        raise ModelCallError(msg, raw_request=body, retryable=True)

    def _consume_sse(
        self,
        response: httpx.Response,
        accumulator: _StreamAccumulator,
        body: dict[str, Any],
        deadline: _Deadline,
    ) -> None:
        """Read SSE lines from a response into the accumulator."""
        try:
            for line in response.iter_lines():
                accumulator.process_line(line)
                if accumulator.saw_done or accumulator.error_message is not None:
                    break
                if deadline.expired():
                    raise _deadline_error(body, accumulator.events_for_abort("deadline"))
        except httpx.TransportError as exc:
            raw_partial = accumulator.raw_response()
            msg = f"OpenRouter stream transport error: {exc}"
            raise ModelCallError(
                msg,
                raw_request=body,
                raw_response=raw_partial,
                events=accumulator.events_for_abort("stream_eof"),
                retryable=True,
            ) from exc

    def _finish_stream(self, body: dict[str, Any], accumulator: _StreamAccumulator) -> ModelResult:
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
