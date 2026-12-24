r"""Canned OpenRouter wire-level mock transport for tests.

`MockOpenRouter` implements an `httpx.MockTransport` handler that serves a
scripted sequence of realistic OpenRouter chat-completions responses:

    server = MockOpenRouter([
        ErrorStep(status_code=429),
        TextStep(text="hello"),
        ToolCallStep(tool_calls=[MockToolCall(code="print(1)")]),
        StreamDropStep(partial_text="cut off"),
    ])
    http = httpx.Client(transport=server.transport())
    client = OpenRouterClient(http, api_key="sk-test")

Both non-streaming JSON and streaming SSE (`data: {...}\n\n` + `[DONE]`) are
produced depending on the request body's `stream` flag.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import httpx
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

DEFAULT_MOCK_MODEL = "anthropic/claude-sonnet-4.5"
_MOCK_CREATED_BASE = 1_700_000_000
_HTTP_TOO_MANY_REQUESTS = 429
_HTTP_SERVER_ERROR = 500
_HTTP_SERVER_ERROR_MAX = 600
_TEXT_CHUNK_SIZE = 12
_SSE_DONE = "data: [DONE]\n\n"


class _MockModel(BaseModel):
    """Frozen base model for mock script entries."""

    model_config = ConfigDict(frozen=True, extra="ignore")


class MockUsage(_MockModel):
    """Wire usage object emitted by the mock server."""

    prompt_tokens: int = 100
    completion_tokens: int = 20
    total_tokens: int | None = None
    cost: float = 0.001

    def wire(self) -> dict[str, int | float]:
        """Render the OpenRouter usage JSON object."""
        total = (
            self.total_tokens
            if self.total_tokens is not None
            else self.prompt_tokens + self.completion_tokens
        )
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": total,
            "cost": self.cost,
        }


class MockToolCall(_MockModel):
    """One scripted assistant tool call, optionally built from execute code."""

    id: str = "call_1"
    name: str = "execute"
    arguments: str | None = None
    code: str | None = None

    def wire_arguments(self) -> str:
        """Return the JSON-encoded arguments string for this call."""
        if self.code is not None:
            return json.dumps({"code": self.code}, separators=(",", ":"), ensure_ascii=False)
        return self.arguments or "{}"


class TextStep(_MockModel):
    """Assistant text response; streamed as SSE chunks when requested."""

    text: str = ""
    model: str | None = None
    usage: MockUsage = Field(default_factory=MockUsage)
    finish_reason: str = "stop"
    chunk_size: int = Field(default=_TEXT_CHUNK_SIZE, gt=0)


class ToolCallStep(_MockModel):
    """Assistant tool_call response targeting `execute` (or another tool)."""

    tool_calls: list[MockToolCall] = Field(min_length=1)
    text: str = ""
    model: str | None = None
    usage: MockUsage = Field(default_factory=MockUsage)
    finish_reason: str = "tool_calls"
    arg_chunk_size: int = Field(default=8, gt=0)

    @classmethod
    def for_code(
        cls,
        code: str,
        *,
        call_id: str = "call_1",
        text: str = "",
        model: str | None = None,
        usage: MockUsage | None = None,
    ) -> ToolCallStep:
        """Build a single execute tool_call step from Python source code."""
        return cls(
            tool_calls=[MockToolCall(id=call_id, code=code)],
            text=text,
            model=model,
            usage=usage if usage is not None else MockUsage(),
        )


class StreamDropStep(_MockModel):
    """Partial SSE stream that ends without [DONE] to simulate mid-stream EOF."""

    partial_text: str = "partial"
    model: str | None = None
    chunk_size: int = Field(default=8, gt=0)


class ErrorStep(_MockModel):
    """HTTP error response (429, 5xx, 4xx) with an OpenRouter error body."""

    status_code: int = 500
    message: str = "mock upstream error"
    error_type: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)

    def wire_type(self) -> str:
        """Return an OpenRouter-style error type for this status code."""
        if self.error_type is not None:
            return self.error_type
        if self.status_code == _HTTP_TOO_MANY_REQUESTS:
            return "rate_limit_error"
        if _HTTP_SERVER_ERROR <= self.status_code < _HTTP_SERVER_ERROR_MAX:
            return "server_error"
        return "invalid_request_error"


class RawStep(_MockModel):
    """Arbitrary raw HTTP response for edge-case testing."""

    status_code: int = 200
    body: str | dict[str, Any] = ""
    headers: dict[str, str] = Field(default_factory=dict)


type MockStep = TextStep | ToolCallStep | StreamDropStep | ErrorStep | RawStep
type MockHandler = Callable[[httpx.Request], httpx.Response]
type MockScriptItem = MockStep | MockHandler


@dataclass(frozen=True, slots=True)
class _WireContext:
    """Response identity shared by streamed/non-streamed mock chunks."""

    response_id: str
    model: str
    created: int


def _chunk_text(text: str, chunk_size: int) -> list[str]:
    """Split text into non-empty fixed-size chunks."""
    return [text[index : index + chunk_size] for index in range(0, len(text), chunk_size)]


def _sse_line(chunk: dict[str, Any]) -> str:
    """Serialize one SSE data event line."""
    payload = json.dumps(chunk, separators=(",", ":"), ensure_ascii=False)
    return f"data: {payload}\n\n"


def _sse_response(chunks: list[dict[str, Any]], *, done: bool) -> httpx.Response:
    """Build an httpx response carrying SSE chunk bytes."""
    body = "".join(_sse_line(chunk) for chunk in chunks)
    if done:
        body += _SSE_DONE
    return httpx.Response(
        200,
        content=body.encode("utf-8"),
        headers={"content-type": "text/event-stream"},
    )


def _completion_body(
    ctx: _WireContext,
    *,
    content: str | None,
    tool_calls: list[MockToolCall],
    finish_reason: str,
    usage: MockUsage,
) -> dict[str, Any]:
    """Build a realistic non-streaming OpenRouter chat.completion JSON body."""
    message: dict[str, Any] = {"role": "assistant"}
    if content is not None:
        message["content"] = content
    if tool_calls:
        message["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.wire_arguments()},
            }
            for call in tool_calls
        ]
    return {
        "id": ctx.response_id,
        "object": "chat.completion",
        "created": ctx.created,
        "model": ctx.model,
        "provider": "mock-provider",
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
                "native_finish_reason": finish_reason,
            }
        ],
        "usage": usage.wire(),
    }


def _sse_chunk(
    ctx: _WireContext,
    *,
    delta: dict[str, Any],
    finish_reason: str | None = None,
    usage: MockUsage | None = None,
) -> dict[str, Any]:
    """Build one OpenRouter chat.completion.chunk JSON object."""
    chunk: dict[str, Any] = {
        "id": ctx.response_id,
        "object": "chat.completion.chunk",
        "created": ctx.created,
        "model": ctx.model,
        "provider": "mock-provider",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if usage is not None:
        chunk["usage"] = usage.wire()
    return chunk


def _text_chunks(
    ctx: _WireContext,
    *,
    text: str,
    chunk_size: int,
) -> list[dict[str, Any]]:
    """Build role + content streaming chunks for assistant text."""
    chunks = [
        _sse_chunk(
            ctx,
            delta={"role": "assistant", "content": ""},
        )
    ]
    chunks.extend(
        _sse_chunk(ctx, delta={"content": piece}) for piece in _chunk_text(text, chunk_size)
    )
    return chunks


def _tool_call_chunks(
    ctx: _WireContext,
    *,
    text: str,
    tool_calls: list[MockToolCall],
    arg_chunk_size: int,
) -> list[dict[str, Any]]:
    """Build streaming chunks including fragmented tool_call arguments."""
    chunks = _text_chunks(ctx, text=text, chunk_size=_TEXT_CHUNK_SIZE)
    for index, call in enumerate(tool_calls):
        chunks.append(
            _sse_chunk(
                ctx,
                delta={
                    "tool_calls": [
                        {
                            "index": index,
                            "id": call.id,
                            "type": "function",
                            "function": {"name": call.name, "arguments": ""},
                        }
                    ]
                },
            )
        )
        chunks.extend(
            _sse_chunk(
                ctx,
                delta={"tool_calls": [{"index": index, "function": {"arguments": piece}}]},
            )
            for piece in _chunk_text(call.wire_arguments(), arg_chunk_size)
        )
    return chunks


class MockOpenRouter:
    """Scripted OpenRouter wire-level mock with a record of received requests."""

    def __init__(
        self,
        script: Sequence[MockScriptItem] | None = None,
        *,
        default_model: str = DEFAULT_MOCK_MODEL,
    ) -> None:
        """Create a mock server serving steps from `script` in order."""
        self._script: deque[MockScriptItem] = deque(script or ())
        self._default_model = default_model
        self._count = 0
        self.requests: list[httpx.Request] = []
        self.request_bodies: list[dict[str, Any]] = []

    def push(self, *steps: MockScriptItem) -> None:
        """Append more scripted steps to the queue."""
        self._script.extend(steps)

    @property
    def remaining(self) -> int:
        """Number of scripted steps not yet consumed."""
        return len(self._script)

    def transport(self) -> httpx.MockTransport:
        """Return an httpx.MockTransport bound to this mock server."""
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        """Serve one request from the scripted step queue."""
        self.requests.append(request)
        body = self._parse_request_body(request)
        self.request_bodies.append(body)
        if not self._script:
            msg = "MockOpenRouter script exhausted"
            raise AssertionError(msg)
        step = self._script.popleft()
        self._count += 1
        if isinstance(step, (TextStep, ToolCallStep, StreamDropStep, ErrorStep, RawStep)):
            return self._render(step, body)
        handler = cast("MockHandler", step)
        return handler(request)

    def _parse_request_body(self, request: httpx.Request) -> dict[str, Any]:
        """Parse the recorded request body as JSON, falling back to empty dict."""
        try:
            parsed = json.loads(request.content or b"{}")
        except ValueError:
            return {}
        if isinstance(parsed, dict):
            return cast("dict[str, Any]", parsed)
        return {}

    def _model_for(self, body: dict[str, Any], override: str | None) -> str:
        """Resolve the model id to echo in the response."""
        if override is not None and override != "":
            return override
        requested = body.get("model")
        if isinstance(requested, str) and requested:
            return requested
        return self._default_model

    def _ids(self) -> tuple[str, int]:
        """Return deterministic response id and created timestamp for this step."""
        return f"gen-mock-{self._count:04d}", _MOCK_CREATED_BASE + self._count

    def _render(self, step: MockStep, body: dict[str, Any]) -> httpx.Response:
        """Render one scripted step as an httpx response."""
        stream = bool(body.get("stream"))
        if isinstance(step, TextStep):
            return self._render_text(step, body, stream=stream)
        if isinstance(step, ToolCallStep):
            return self._render_tool_calls(step, body, stream=stream)
        if isinstance(step, StreamDropStep):
            return self._render_drop(step, body)
        if isinstance(step, ErrorStep):
            return self._render_error(step)
        return self._render_raw(step)

    def _render_text(self, step: TextStep, body: dict[str, Any], *, stream: bool) -> httpx.Response:
        """Render a TextStep as JSON or SSE."""
        response_id, created = self._ids()
        ctx = _WireContext(
            response_id=response_id,
            model=self._model_for(body, step.model),
            created=created,
        )
        if not stream:
            payload = _completion_body(
                ctx,
                content=step.text,
                tool_calls=[],
                finish_reason=step.finish_reason,
                usage=step.usage,
            )
            return httpx.Response(200, json=payload)
        chunks = _text_chunks(ctx, text=step.text, chunk_size=step.chunk_size)
        chunks.append(
            _sse_chunk(
                ctx,
                delta={},
                finish_reason=step.finish_reason,
                usage=step.usage,
            )
        )
        return _sse_response(chunks, done=True)

    def _render_tool_calls(
        self,
        step: ToolCallStep,
        body: dict[str, Any],
        *,
        stream: bool,
    ) -> httpx.Response:
        """Render a ToolCallStep as JSON or SSE with fragmented arguments."""
        response_id, created = self._ids()
        ctx = _WireContext(
            response_id=response_id,
            model=self._model_for(body, step.model),
            created=created,
        )
        if not stream:
            payload = _completion_body(
                ctx,
                content=step.text or None,
                tool_calls=step.tool_calls,
                finish_reason=step.finish_reason,
                usage=step.usage,
            )
            return httpx.Response(200, json=payload)
        chunks = _tool_call_chunks(
            ctx,
            text=step.text,
            tool_calls=step.tool_calls,
            arg_chunk_size=step.arg_chunk_size,
        )
        chunks.append(
            _sse_chunk(
                ctx,
                delta={},
                finish_reason=step.finish_reason,
                usage=step.usage,
            )
        )
        return _sse_response(chunks, done=True)

    def _render_drop(self, step: StreamDropStep, body: dict[str, Any]) -> httpx.Response:
        """Render a partial SSE stream without a final [DONE] marker."""
        response_id, created = self._ids()
        ctx = _WireContext(
            response_id=response_id,
            model=self._model_for(body, step.model),
            created=created,
        )
        chunks = _text_chunks(ctx, text=step.partial_text, chunk_size=step.chunk_size)
        return _sse_response(chunks, done=False)

    def _render_error(self, step: ErrorStep) -> httpx.Response:
        """Render an HTTP error response with an OpenRouter error JSON body."""
        payload = {
            "error": {
                "message": step.message,
                "type": step.wire_type(),
                "code": step.status_code,
            }
        }
        headers = {"content-type": "application/json"}
        headers.update(step.headers)
        return httpx.Response(step.status_code, json=payload, headers=headers)

    def _render_raw(self, step: RawStep) -> httpx.Response:
        """Render an arbitrary raw response."""
        headers = {
            "content-type": "application/json" if isinstance(step.body, dict) else "text/plain"
        }
        headers.update(step.headers)
        if isinstance(step.body, dict):
            return httpx.Response(step.status_code, json=step.body, headers=headers)
        return httpx.Response(step.status_code, content=step.body.encode("utf-8"), headers=headers)
