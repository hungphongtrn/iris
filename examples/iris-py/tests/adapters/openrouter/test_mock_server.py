"""Tests for the scripted OpenRouter wire-level mock transport."""

from __future__ import annotations

import json
from typing import cast

import httpx
import pytest

from iris.adapters.openrouter import (
    ErrorStep,
    MockOpenRouter,
    MockToolCall,
    RawStep,
    StreamDropStep,
    TextStep,
    ToolCallStep,
)
from iris.adapters.openrouter.mock_server import MockUsage


def _post(
    server: MockOpenRouter,
    body: dict[str, object],
) -> httpx.Response:
    return httpx.Client(transport=server.transport()).post(
        "https://openrouter.ai/api/v1/chat/completions", json=body
    )


def test_text_step_non_streaming_response_shape() -> None:
    server = MockOpenRouter(
        [
            TextStep(
                text="hello world",
                model="openai/gpt-4o",
                usage=MockUsage(prompt_tokens=7, completion_tokens=3, cost=0.02),
            )
        ]
    )
    response = _post(server, {"model": "requested/model", "stream": False})
    assert response.status_code == 200
    payload = response.json()
    assert payload["id"] == "gen-mock-0001"
    assert payload["object"] == "chat.completion"
    assert payload["model"] == "openai/gpt-4o"
    assert payload["provider"] == "mock-provider"
    assert payload["created"] == 1700000001
    assert payload["choices"][0]["message"] == {"role": "assistant", "content": "hello world"}
    assert payload["choices"][0]["finish_reason"] == "stop"
    assert payload["usage"] == {
        "prompt_tokens": 7,
        "completion_tokens": 3,
        "total_tokens": 10,
        "cost": 0.02,
    }
    assert response.headers["content-type"] == "application/json"
    assert "authorization" not in server.requests[0].headers
    assert server.request_bodies == [{"model": "requested/model", "stream": False}]
    assert server.remaining == 0


def test_text_step_streaming_emits_sse_chunks_and_done() -> None:
    server = MockOpenRouter([TextStep(text="abcdefgh", chunk_size=3)])
    response = _post(server, {"model": "m1", "stream": True})
    assert response.headers["content-type"] == "text/event-stream"
    lines = [line for line in response.text.splitlines() if line.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(line.removeprefix("data: ")) for line in lines[:-1]]
    assert all(chunk["object"] == "chat.completion.chunk" for chunk in chunks)
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    contents = [chunk["choices"][0]["delta"].get("content", "") for chunk in chunks]
    assert "".join(contents) == "abcdefgh"
    final = chunks[-1]
    assert final["choices"][0]["finish_reason"] == "stop"
    assert final["usage"]["total_tokens"] == 120
    assert chunks[0]["model"] == "m1"


def test_tool_call_step_streams_fragmented_arguments() -> None:
    server = MockOpenRouter(
        [ToolCallStep(tool_calls=[MockToolCall(id="call_x", code="print('ok')")], arg_chunk_size=3)]
    )
    response = _post(server, {"model": "m1", "stream": True})
    lines = [line for line in response.text.splitlines() if line.startswith("data: ")]
    chunks = [json.loads(line.removeprefix("data: ")) for line in lines[:-1]]
    assert lines[-1] == "data: [DONE]"
    tool_call_deltas = [
        call for chunk in chunks for call in chunk["choices"][0]["delta"].get("tool_calls", [])
    ]
    assert tool_call_deltas[0]["id"] == "call_x"
    assert tool_call_deltas[0]["function"]["name"] == "execute"
    fragments = "".join(call.get("function", {}).get("arguments", "") for call in tool_call_deltas)
    assert json.loads(fragments) == {"code": "print('ok')"}
    assert len(tool_call_deltas) > 1
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_tool_call_step_for_code_builder() -> None:
    step = ToolCallStep.for_code("x = 1", call_id="call_42", text="go")
    assert step.tool_calls[0].id == "call_42"
    assert step.tool_calls[0].code == "x = 1"
    assert step.text == "go"


def test_error_step_wire_body_and_retry_after() -> None:
    server = MockOpenRouter(
        [
            ErrorStep(status_code=429, message="rate limited", headers={"Retry-After": "2"}),
            ErrorStep(status_code=503, message="down"),
            ErrorStep(status_code=401, message="nope"),
        ]
    )
    first = _post(server, {"model": "m"})
    assert first.status_code == 429
    assert first.headers["retry-after"] == "2"
    assert first.json() == {
        "error": {"message": "rate limited", "type": "rate_limit_error", "code": 429}
    }
    second = _post(server, {"model": "m"})
    assert second.status_code == 503
    assert second.json()["error"]["type"] == "server_error"
    third = _post(server, {"model": "m"})
    assert third.status_code == 401
    assert third.json()["error"]["type"] == "invalid_request_error"


def test_stream_drop_ends_without_done() -> None:
    server = MockOpenRouter([StreamDropStep(partial_text="partial text", chunk_size=4)])
    response = _post(server, {"model": "m", "stream": True})
    assert "[DONE]" not in response.text
    lines = [line for line in response.text.splitlines() if line.startswith("data: ")]
    assert len(lines) >= 2
    chunks = [json.loads(line.removeprefix("data: ")) for line in lines]
    pieces: list[str] = []
    for chunk in chunks:
        choices = cast("list[object]", chunk["choices"])
        choice = cast("dict[str, object]", choices[0])
        delta = cast("dict[str, object]", choice["delta"])
        content = delta.get("content")
        if isinstance(content, str):
            pieces.append(content)
    assert "".join(pieces) == "partial text"


def test_raw_step_and_default_model() -> None:
    server = MockOpenRouter(
        [
            RawStep(status_code=418, body="teapot", headers={"x-test": "yes"}),
            RawStep(status_code=200, body={"choices": []}),
        ]
    )
    first = _post(server, {})
    assert first.status_code == 418
    assert first.text == "teapot"
    assert first.headers["x-test"] == "yes"
    second = _post(server, {})
    assert second.json() == {"choices": []}


def test_push_exhausted_and_callable_handler() -> None:
    server = MockOpenRouter([TextStep(text="one")])
    assert server.remaining == 1

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": []})

    server.push(handler, TextStep(text="three"))
    assert server.remaining == 3
    assert _post(server, {"model": "m"}).json()["choices"][0]["message"]["content"] == "one"
    assert _post(server, {"model": "m"}).json() == {"choices": []}
    assert server.remaining == 1
    assert len(server.requests) == 2

    _post(server, {"model": "m"})
    with pytest.raises(AssertionError, match="exhausted"):
        _post(server, {"model": "m"})
