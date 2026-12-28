"""Faults in reading a reply: no ending, a refusal, unusable counts, the customer's own key."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from iris.adapters.openrouter import MockOpenRouter, OpenRouterClient, RawStep, TextStep
from iris.core.errors import ModelCallError
from iris.core.types import ChatMessage, ChatRequest

_DONE = "data: [DONE]\n\n"


def _request(*, stream: bool) -> ChatRequest:
    return ChatRequest(model="m", messages=[ChatMessage(role="user", content="hi")], stream=stream)


def _client(server: MockOpenRouter) -> OpenRouterClient:
    return OpenRouterClient(
        httpx.Client(transport=server.transport()), api_key="k", sleep=lambda _seconds: None
    )


def _sse(*chunks: object) -> RawStep:
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    return RawStep(body=body + _DONE, headers={"content-type": "text/event-stream"})


def _chunk(delta: dict[str, object], finish_reason: str | None = None) -> dict[str, object]:
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}


def _completion(message: dict[str, object], usage: object = None) -> RawStep:
    body = {
        "choices": [
            {"index": 0, "message": {"role": "assistant", **message}, "finish_reason": "stop"}
        ],
        "usage": usage,
    }
    return RawStep(body=json.dumps(body), headers={"content-type": "application/json"})


@pytest.mark.parametrize("unended", [_sse(), _sse(_chunk({"role": "assistant"}))])
def test_a_stream_done_without_a_finish_reason_has_broken_off(unended: RawStep) -> None:
    server = MockOpenRouter([unended, TextStep(text="whole")])

    result = _client(server).complete(_request(stream=True))

    assert result.response.choices[0].message.content == "whole"
    assert len(server.requests) == 2


def test_text_that_never_got_a_finish_reason_is_not_an_answer() -> None:
    server = MockOpenRouter([_sse(_chunk({"content": "half"}))])

    with pytest.raises(ModelCallError, match="finish_reason") as raised:
        _client(server).complete(_request(stream=True))

    assert raised.value.retryable is True
    assert len(server.requests) == 1


@pytest.mark.parametrize("content", [None, ""])
def test_a_streamed_refusal_is_the_reply(content: str | None) -> None:
    server = MockOpenRouter(
        [
            _sse(
                _chunk({"content": content, "refusal": "I will "}),
                _chunk({"refusal": "not."}, "stop"),
            )
        ]
    )
    heard: list[str] = []

    result = _client(server).complete(_request(stream=True), on_text=heard.append)

    assert result.response.choices[0].message.content == "I will not."
    assert "".join(heard) == "I will not."


@pytest.mark.parametrize("content", [None, ""])
def test_a_whole_refusal_is_the_reply(content: str | None) -> None:
    server = MockOpenRouter([_completion({"content": content, "refusal": "I will not."})])

    result = _client(server).complete(_request(stream=False))

    assert result.response.choices[0].message.content == "I will not."
    assert [event.model_dump()["text"] for event in result.events] == ["I will not."]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), -5, "many"])
@pytest.mark.parametrize("stream", [True, False])
def test_a_count_that_cannot_be_one_does_not_fail_the_call(*, stream: bool, bad: object) -> None:
    usage = {
        "prompt_tokens": bad,
        "completion_tokens": 7,
        "total_tokens": bad,
        "prompt_tokens_details": {"cached_tokens": bad},
    }
    step = (
        _sse({**_chunk({"content": "ok"}, "stop"), "usage": usage})
        if stream
        else _completion({"content": "ok"}, usage)
    )

    result = _client(MockOpenRouter([step])).complete(_request(stream=stream))

    used = result.response.usage
    assert used is not None
    assert (used.prompt_tokens, used.completion_tokens, used.total_tokens) == (0, 7, 0)
    assert used.cached_tokens is None


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(("byok", "cost"), [(True, 0.21), (False, 0.01)])
def test_with_the_customers_own_key_the_providers_charge_is_added(
    *, stream: bool, byok: bool, cost: float
) -> None:
    usage: dict[str, Any] = {
        "cost": 0.01,
        "is_byok": byok,
        "cost_details": {"upstream_inference_cost": 0.2},
    }
    step = (
        _sse({**_chunk({"content": "ok"}, "stop"), "usage": usage})
        if stream
        else _completion({"content": "ok"}, usage)
    )

    result = _client(MockOpenRouter([step])).complete(_request(stream=stream))

    assert result.cost_usd == pytest.approx(cost)
