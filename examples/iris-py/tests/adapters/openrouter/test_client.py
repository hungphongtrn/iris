"""Tests for OpenRouterClient wire behavior, streaming, retries and guardrails."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, cast

import httpx
import pytest

from iris.adapters.openrouter import (
    DEFAULT_BASE_URL,
    ErrorStep,
    MockOpenRouter,
    MockToolCall,
    MockUsage,
    OpenRouterClient,
    RawStep,
    StreamDropStep,
    TextStep,
    ToolCallStep,
)
from iris.core.errors import ModelCallError
from iris.core.types import (
    ChatMessage,
    ChatRequest,
    FunctionCall,
    FunctionDef,
    ModelGenerationAborted,
    ModelTextDelta,
    ToolCall,
    ToolDef,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from iris.core.protocols import ModelClient

API_KEY = "test-key"
MODEL = "anthropic/claude-sonnet-4.5"


def _execute_tool() -> ToolDef:
    return ToolDef(
        function=FunctionDef(
            name="execute",
            description="Run Python code with host functions",
            parameters={
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        )
    )


def _request(
    *,
    stream: bool = False,
    model: str = MODEL,
    messages: list[ChatMessage] | None = None,
) -> ChatRequest:
    return ChatRequest(
        model=model,
        messages=messages
        or [
            ChatMessage(role="system", content="You are iris."),
            ChatMessage(role="user", content="Hello"),
        ],
        tools=[_execute_tool()],
        tool_choice="auto",
        temperature=0.2,
        max_tokens=512,
        stream=stream,
    )


def _client(
    transport: httpx.BaseTransport,
    *,
    sleep: Callable[[float], None] | None = None,
    anthropic_cache: bool = False,
    busy_limit_s: float = 300.0,
    retry_base_delay_s: float = 0.25,
) -> OpenRouterClient:
    http = httpx.Client(transport=transport)
    return OpenRouterClient(
        http,
        api_key=API_KEY,
        sleep=sleep,
        anthropic_cache=anthropic_cache,
        random=lambda: 1.0,
        busy_limit_s=busy_limit_s,
        retry_base_delay_s=retry_base_delay_s,
    )


def _completion_payload(text: str, *, model: str = MODEL) -> dict[str, object]:
    return {
        "id": "gen-1",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 3,
            "completion_tokens": 4,
            "total_tokens": 7,
            "cost": 0.01,
        },
    }


def test_client_implements_model_client_protocol() -> None:
    server = MockOpenRouter()
    client: ModelClient = _client(server.transport())
    assert client is not None


def test_non_streaming_request_wire_shape_headers_and_stable_bytes() -> None:
    server = MockOpenRouter([TextStep(text="first"), TextStep(text="second")])
    client = _client(server.transport(), retry_base_delay_s=0.0)
    request = _request()

    first = client.complete(request)
    second = client.complete(request)

    assert len(server.requests) == 2
    recorded = server.requests[0]
    assert recorded.method == "POST"
    assert str(recorded.url) == f"{DEFAULT_BASE_URL}/chat/completions"
    headers = {key.lower(): value for key, value in recorded.headers.items()}
    assert headers["authorization"] == f"Bearer {API_KEY}"
    assert headers["http-referer"] == "https://github.com/iris-agent/iris"
    assert headers["x-title"] == "iris"
    assert headers["content-type"] == "application/json"

    expected = request.model_dump(mode="json", exclude_none=True)
    sent = json.loads(recorded.content)
    assert sent == expected
    expected_bytes = json.dumps(
        expected, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    assert recorded.content == expected_bytes
    assert server.requests[0].content == server.requests[1].content
    assert first.raw_request == expected
    assert second.raw_request == expected


def test_non_streaming_success_parses_response_events_and_cost() -> None:
    payload = _completion_payload("hello there")
    server = MockOpenRouter([RawStep(status_code=200, body=payload)])
    client = _client(server.transport())
    result = client.complete(_request())

    assert result.raw_response == payload
    assert result.response.id == "gen-1"
    assert result.response.model == MODEL
    assert result.response.choices[0].message.content == "hello there"
    assert result.response.choices[0].finish_reason == "stop"
    assert result.events == [ModelTextDelta(text="hello there")]
    assert result.response.usage is not None
    assert result.response.usage.total_tokens == 7
    assert result.response.usage.cost == 0.01
    assert result.cost_usd == 0.01


def test_non_streaming_tool_calls_and_missing_cost() -> None:
    payload = _completion_payload("")
    payload["choices"] = [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "execute",
                            "arguments": '{"code":"print(1)"}',
                        },
                    }
                ],
            },
            "finish_reason": "tool_calls",
        }
    ]
    payload["usage"] = {"prompt_tokens": 5, "completion_tokens": 6}
    server = MockOpenRouter([RawStep(body=payload)])
    result = _client(server.transport()).complete(_request())

    assert result.events == []
    choice = result.response.choices[0]
    assert choice.message.content is None
    assert choice.message.tool_calls == [
        ToolCall(
            id="call_1",
            function=FunctionCall(name="execute", arguments='{"code":"print(1)"}'),
        )
    ]
    assert result.response.usage is not None
    assert result.response.usage.total_tokens == 11
    assert result.response.usage.cost is None
    assert result.cost_usd is None


def test_streaming_text_deltas_and_aggregated_response() -> None:
    usage = MockUsage(prompt_tokens=3, completion_tokens=4, cost=0.12)
    server = MockOpenRouter([TextStep(text="hello streaming world", chunk_size=5, usage=usage)])
    result = _client(server.transport()).complete(_request(stream=True))

    deltas = [event for event in result.events if isinstance(event, ModelTextDelta)]
    assert len(deltas) > 1
    assert "".join(delta.text for delta in deltas) == "hello streaming world"
    assert all(isinstance(event, ModelTextDelta) for event in result.events)
    message = result.response.choices[0].message
    assert message.role == "assistant"
    assert message.content == "hello streaming world"
    assert result.response.choices[0].finish_reason == "stop"
    assert result.response.usage is not None
    assert result.response.usage.cost == 0.12
    assert result.cost_usd == 0.12
    assert "stream_chunks" not in result.raw_response
    assert result.raw_response["choices"][0]["message"]["content"] == "hello streaming world"
    assert server.request_bodies[0]["stream"] is True


@pytest.mark.parametrize("stream", [False, True])
def test_tool_call_arguments_reconstructed_from_fragments(*, stream: bool) -> None:
    code = 'print("hi")'
    server = MockOpenRouter(
        [
            ToolCallStep(
                tool_calls=[MockToolCall(id="call_9", code=code)],
                arg_chunk_size=4,
            )
        ]
    )
    result = _client(server.transport()).complete(_request(stream=stream))

    assert result.events == []
    choice = result.response.choices[0]
    assert choice.finish_reason == "tool_calls"
    tool_calls = choice.message.tool_calls
    assert tool_calls is not None
    assert len(tool_calls) == 1
    call = tool_calls[0]
    assert call.id == "call_9"
    assert call.type == "function"
    assert call.function.name == "execute"
    assert json.loads(call.function.arguments) == {"code": code}


@pytest.mark.parametrize("stream", [False, True])
def test_streaming_tool_calls_with_text_prefix(*, stream: bool) -> None:
    server = MockOpenRouter(
        [
            ToolCallStep(
                text="running code",
                tool_calls=[
                    MockToolCall(id="call_a", code="x = 1"),
                    MockToolCall(id="call_b", name="other", arguments='{"k": 2}'),
                ],
            )
        ]
    )
    result = _client(server.transport()).complete(_request(stream=stream))
    message = result.response.choices[0].message
    assert message.content == "running code"
    assert message.tool_calls is not None
    assert [call.id for call in message.tool_calls] == ["call_a", "call_b"]
    assert json.loads(message.tool_calls[0].function.arguments) == {"code": "x = 1"}
    assert message.tool_calls[1].function.name == "other"
    assert message.tool_calls[1].function.arguments == '{"k": 2}'
    if stream:
        assert [event.text for event in result.events if isinstance(event, ModelTextDelta)] == [
            "running code"
        ]


def test_streaming_mid_stream_eof_aborts_without_retry() -> None:
    server = MockOpenRouter([StreamDropStep(partial_text="partial answer", chunk_size=4)])
    client = _client(server.transport(), sleep=lambda _delay: None)
    with pytest.raises(ModelCallError) as exc_info:
        client.complete(_request(stream=True))

    error = exc_info.value
    assert "before [DONE]" in str(error)
    assert error.retryable is True
    assert len(server.requests) == 1
    assert server.remaining == 0
    assert error.raw_request == _request(stream=True).model_dump(mode="json", exclude_none=True)
    assert error.raw_response is not None
    assert "partial answer" in json.dumps(error.raw_response)
    assert isinstance(error.events[-1], ModelGenerationAborted)
    assert error.events[-1].reason == "stream_eof"
    assert (
        "".join(event.text for event in error.events if isinstance(event, ModelTextDelta))
        == "partial answer"
    )


def test_streaming_in_stream_error_chunk_maps_to_model_call_error() -> None:
    sse = (
        'data: {"id":"gen-1","model":"m","choices":[{"index":0,"delta":{"content":"par"}}]}\n\n'
        'data: {"error":{"message":"upstream exploded","code":502}}\n\n'
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=sse.encode(), headers={"content-type": "text/event-stream"}
        )

    client = _client(httpx.MockTransport(handler))
    with pytest.raises(ModelCallError) as exc_info:
        client.complete(_request(stream=True))

    error = exc_info.value
    assert "upstream exploded" in str(error)
    assert error.retryable is True
    assert isinstance(error.events[-1], ModelGenerationAborted)
    assert error.events[-1].reason == "stream_error"
    assert error.raw_response is not None
    assert error.raw_response["error"] == {"message": "upstream exploded", "code": 502}


def test_streaming_in_stream_client_error_is_not_retryable() -> None:
    sse = 'data: {"error":{"message":"bad request","code":400}}\n\n'

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse.encode())

    client = _client(httpx.MockTransport(handler))
    with pytest.raises(ModelCallError) as exc_info:
        client.complete(_request(stream=True))
    assert exc_info.value.retryable is False


def test_streaming_invalid_sse_json_aborts() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"data: {not-json\n\n")

    client = _client(httpx.MockTransport(handler))
    with pytest.raises(ModelCallError) as exc_info:
        client.complete(_request(stream=True))
    assert "invalid SSE JSON" in str(exc_info.value)
    assert exc_info.value.retryable is True


def test_429_retries_with_retry_after_header() -> None:
    sleeps: list[float] = []
    server = MockOpenRouter(
        [
            ErrorStep(status_code=429, message="slow down", headers={"Retry-After": "0.75"}),
            TextStep(text="recovered"),
        ]
    )
    client = _client(server.transport(), sleep=sleeps.append, retry_base_delay_s=0.1)
    result = client.complete(_request())

    assert result.response.choices[0].message.content == "recovered"
    assert sleeps == [0.5, 0.5, 0.25]
    assert len(server.requests) == 2


def test_5xx_exponential_backoff_then_success() -> None:
    sleeps: list[float] = []
    server = MockOpenRouter(
        [ErrorStep(status_code=500), ErrorStep(status_code=503), TextStep(text="ok")]
    )
    client = _client(server.transport(), sleep=sleeps.append, retry_base_delay_s=0.1)
    result = client.complete(_request())
    assert result.response.choices[0].message.content == "ok"
    assert sleeps == [0.1, 0.2]
    assert len(server.requests) == 3


def test_5xx_past_the_busy_limit_raises_an_error_not_to_be_retried() -> None:
    sleeps: list[float] = []
    server = MockOpenRouter([ErrorStep(status_code=500, message="boom")] * 3)
    client = _client(
        server.transport(), sleep=sleeps.append, retry_base_delay_s=0.1, busy_limit_s=0.35
    )
    # The clock stands still here, so each pause alone is held against the limit.
    with pytest.raises(ModelCallError) as exc_info:
        client.complete(_request())

    error = exc_info.value
    assert error.retryable is False
    assert "500" in str(error)
    assert "boom" in str(error)
    assert sleeps == [0.1, 0.2]
    assert len(server.requests) == 3
    assert error.raw_request == _request().model_dump(mode="json", exclude_none=True)
    assert error.raw_response is not None
    assert error.raw_response["error"]["code"] == 500


def test_400_is_not_retried() -> None:
    sleeps: list[float] = []
    server = MockOpenRouter([ErrorStep(status_code=400, message="invalid model")])
    client = _client(server.transport(), sleep=sleeps.append)
    with pytest.raises(ModelCallError) as exc_info:
        client.complete(_request())
    assert exc_info.value.retryable is False
    assert sleeps == []
    assert len(server.requests) == 1


def test_busy_limit_zero_fails_immediately() -> None:
    sleeps: list[float] = []
    server = MockOpenRouter([ErrorStep(status_code=429)])
    client = _client(server.transport(), sleep=sleeps.append, busy_limit_s=0)
    with pytest.raises(ModelCallError) as exc_info:
        client.complete(_request())
    assert exc_info.value.retryable is True
    assert sleeps == []


def test_transport_error_retries_then_succeeds() -> None:
    sleeps: list[float] = []
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            connect_message = "connection reset"
            raise httpx.ConnectError(connect_message, request=_request)
        return httpx.Response(200, json=_completion_payload("after transport error"))

    client = _client(httpx.MockTransport(handler), sleep=sleeps.append, retry_base_delay_s=0.2)
    result = client.complete(_request())
    assert result.response.choices[0].message.content == "after transport error"
    assert attempts == 2
    assert sleeps == [0.2]


def test_transport_error_past_the_busy_limit_is_not_retried_further() -> None:
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        connect_message = "always down"
        raise httpx.ConnectError(connect_message, request=request)

    client = _client(
        httpx.MockTransport(handler),
        sleep=sleeps.append,
        retry_base_delay_s=0.1,
        busy_limit_s=0.35,
    )
    with pytest.raises(ModelCallError) as exc_info:
        client.complete(_request())
    assert exc_info.value.retryable is False
    assert "transport error" in str(exc_info.value)
    assert sleeps == [0.1, 0.2]


def test_streaming_429_retries_then_succeeds() -> None:
    sleeps: list[float] = []
    server = MockOpenRouter([ErrorStep(status_code=429), TextStep(text="streamed ok")])
    client = _client(server.transport(), sleep=sleeps.append, retry_base_delay_s=0.1)
    result = client.complete(_request(stream=True))
    assert result.response.choices[0].message.content == "streamed ok"
    assert sleeps == [0.1]
    assert len(server.requests) == 2


def test_streaming_400_error_is_not_retried() -> None:
    sleeps: list[float] = []
    server = MockOpenRouter([ErrorStep(status_code=400, message="bad stream")])
    client = _client(server.transport(), sleep=sleeps.append)
    with pytest.raises(ModelCallError) as exc_info:
        client.complete(_request(stream=True))
    assert exc_info.value.retryable is False
    assert sleeps == []
    assert len(server.requests) == 1


def test_non_json_2xx_response_is_rejected() -> None:
    server = MockOpenRouter([RawStep(status_code=200, body="not json")])
    client = _client(server.transport())
    with pytest.raises(ModelCallError) as exc_info:
        client.complete(_request())
    assert exc_info.value.retryable is False
    assert "invalid OpenRouter response" in str(exc_info.value)
    assert exc_info.value.raw_response == {"status_code": 200, "body": "not json"}


def test_invalid_response_schema_is_rejected() -> None:
    server = MockOpenRouter([RawStep(status_code=200, body={"choices": [{"index": 0}]})])
    client = _client(server.transport())
    with pytest.raises(ModelCallError) as exc_info:
        client.complete(_request())
    assert exc_info.value.retryable is False
    assert "invalid OpenRouter response" in str(exc_info.value)


def test_prompt_cache_is_asked_for_by_default_where_needed() -> None:
    server = MockOpenRouter([TextStep(text="a"), TextStep(text="b"), TextStep(text="c")])
    http = httpx.Client(transport=server.transport())
    default_client = OpenRouterClient(http, api_key=API_KEY)

    default_client.complete(_request(model="anthropic/claude-sonnet-4.5"))
    default_client.complete(_request(model="openai/gpt-4o"))
    _client(server.transport(), anthropic_cache=False).complete(_request())

    claude, other, turned_off = server.request_bodies
    assert claude["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in other
    assert "cache_control" not in turned_off
    assert claude["messages"] == other["messages"] == turned_off["messages"]


def test_prompt_cache_keeps_earlier_messages_unchanged() -> None:
    server = MockOpenRouter([TextStep(text="a"), TextStep(text="b")])
    client = _client(server.transport(), anthropic_cache=True)
    first = _request()
    longer = [
        *first.messages,
        ChatMessage(role="assistant", content="a"),
        ChatMessage(role="user", content="More"),
    ]

    client.complete(first)
    client.complete(_request(messages=longer))

    before, after = server.request_bodies
    earlier = cast("list[object]", before["messages"])
    assert cast("list[object]", after["messages"])[: len(earlier)] == earlier
    assert after["tools"] == before["tools"]


@pytest.mark.parametrize(
    ("details", "expected"),
    [({"cached_tokens": 2}, 2), ({"cached_tokens": 0}, 0), ({}, None), (None, None)],
)
def test_cached_input_is_reported_or_left_absent(
    details: dict[str, int] | None, expected: int | None
) -> None:
    payload = _completion_payload("ok")
    cast("dict[str, object]", payload["usage"])["prompt_tokens_details"] = details
    transport = httpx.MockTransport(lambda _request: httpx.Response(200, json=payload))

    usage = _client(transport).complete(_request()).response.usage

    assert usage is not None
    assert usage.cached_tokens == expected


def test_real_transport_refused_unless_network_env_allows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("IRIS_ALLOW_NETWORK", raising=False)
    with httpx.Client() as real_client, pytest.raises(RuntimeError, match="IRIS_ALLOW_NETWORK"):
        OpenRouterClient(real_client, api_key=API_KEY)

    monkeypatch.setenv("IRIS_ALLOW_NETWORK", "1")
    with httpx.Client() as allowed_client:
        client = OpenRouterClient(allowed_client, api_key=API_KEY)
        assert client.endpoint == f"{DEFAULT_BASE_URL}/chat/completions"


def test_constructor_validates_configuration() -> None:
    transport = httpx.MockTransport(lambda _request: httpx.Response(200))
    with pytest.raises(ValueError, match="busy_limit_s"):
        _client(transport, busy_limit_s=-1)
    with pytest.raises(ValueError, match="retry_base_delay_s"):
        _client(transport, retry_base_delay_s=-0.1)
    with pytest.raises(ValueError, match="base_url"):
        OpenRouterClient(httpx.Client(transport=transport), api_key=API_KEY, base_url="")


def test_custom_base_url_is_used() -> None:
    server = MockOpenRouter([TextStep(text="a")])
    client = OpenRouterClient(
        httpx.Client(transport=server.transport()),
        api_key=API_KEY,
        base_url="https://example.invalid/v1/",
    )
    client.complete(_request())
    assert str(server.requests[0].url) == "https://example.invalid/v1/chat/completions"
