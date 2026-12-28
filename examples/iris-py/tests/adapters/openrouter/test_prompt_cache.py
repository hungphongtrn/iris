"""The prompt cache of a Claude model: two markers on content blocks, one of them moving."""

from __future__ import annotations

import itertools
from dataclasses import replace
from typing import Any

import httpx
import pytest

from iris.adapters.openrouter import (
    MockOpenRouter,
    OpenRouterClient,
    TextStep,
    ToolCallStep,
)
from iris.core.loop import ModelConfig, drive
from iris.core.types import ChatMessage, ChatRequest, TurnDone, UserMessage
from tests.support import DEFAULT_PRINCIPAL, make_harness

CLAUDE = "anthropic/claude-sonnet-4.5"
_MARKER = {"type": "ephemeral"}


def _run(model: str) -> list[dict[str, Any]]:
    """Four turns with tool calls and a tool added between turns; the bodies sent."""
    harness = make_harness()
    harness.add_tool("ping", lambda _args, _ctx: "pong", replay="safe")
    script = []
    for turn in range(4):
        script += [ToolCallStep.for_code("ping {}", call_id=f"call_{turn}"), TextStep(text="ok")]
    server = MockOpenRouter(script)
    client = OpenRouterClient(httpx.Client(transport=server.transport()), api_key="k")
    deps = replace(harness.deps(), model=client, model_config=ModelConfig(model=model))
    for turn in range(4):
        message = UserMessage(principal=DEFAULT_PRINCIPAL, text=f"go {turn}", message_id=f"m{turn}")
        outcome = drive("s1", message, deps)
        assert isinstance(outcome, TurnDone), outcome
        if turn == 1:
            harness.add_tool("pong", lambda _args, _ctx: "ping", replay="safe")
    return server.request_bodies


def _markers(body: dict[str, Any]) -> list[tuple[int, object]]:
    return [
        (index, block["cache_control"])
        for index, message in enumerate(body["messages"])
        if isinstance(message.get("content"), list)
        for block in message["content"]
        if "cache_control" in block
    ]


def _unmarked(body: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            **message,
            "content": [
                {key: value for key, value in block.items() if key != "cache_control"}
                for block in message["content"]
            ],
        }
        if isinstance(message.get("content"), list)
        else message
        for message in body["messages"]
    ]


def test_over_turns_only_the_marker_moves() -> None:
    bodies = _run(CLAUDE)

    assert len(bodies) == 8
    for before, after in itertools.pairwise(bodies):
        assert _unmarked(after)[: len(before["messages"])] == _unmarked(before)
        assert after["tools"] == before["tools"]
        assert _unmarked(after)[0] == _unmarked(before)[0]
    for body in bodies:
        assert "cache_control" not in body
        messages = body["messages"]
        for message in messages:
            content = message.get("content")
            if message["role"] == "assistant":
                assert content is None or isinstance(content, str)
            else:
                assert [block["type"] for block in content] == ["text"]
        last = max(i for i, message in enumerate(messages) if message["role"] != "assistant")
        assert messages[0]["role"] == "system"
        assert _markers(body) == [(0, _MARKER), (last, _MARKER)]


def test_another_model_gets_the_plain_body() -> None:
    for body in _run("openai/gpt-4o"):
        assert "cache_control" not in str(body)
        assert all(not isinstance(message.get("content"), list) for message in body["messages"])


def _sent(model: str, messages: list[ChatMessage], *, cache: bool = True) -> dict[str, Any]:
    server = MockOpenRouter([TextStep(text="ok")])
    client = OpenRouterClient(
        httpx.Client(transport=server.transport()), api_key="k", anthropic_cache=cache
    )
    client.complete(ChatRequest(model=model, messages=messages))
    return server.request_bodies[0]


def test_blank_messages_stay_as_they_are_and_carry_no_marker() -> None:
    messages = [
        ChatMessage(role="system", content="sys"),
        ChatMessage(role="user", content="question"),
        ChatMessage(role="assistant", content="answer"),
        ChatMessage(role="user", content="  "),
    ]
    original = [message.model_copy(deep=True) for message in messages]

    body = _sent(CLAUDE, messages)

    assert [index for index, _ in _markers(body)] == [0, 1]
    assert body["messages"][3] == {"role": "user", "content": "  "}
    assert messages == original


@pytest.mark.parametrize(
    ("model", "claude"),
    [
        ("claude-sonnet-4", True),
        ("vendor/us.claude-3", True),
        ("Anthropic/some-model", True),
        ("vendor/claudette-7b", False),
        ("vendor/preclaude", False),
    ],
)
def test_claude_is_told_by_its_name(*, model: str, claude: bool) -> None:
    body = _sent(model, [ChatMessage(role="user", content="hi")])

    assert bool(_markers(body)) is claude


def test_the_cache_can_be_turned_off() -> None:
    body = _sent(CLAUDE, [ChatMessage(role="user", content="hi")], cache=False)

    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert "cache_control" not in body
