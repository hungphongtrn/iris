"""Compaction wiring: the Lambda runtime has a default policy and summarizer."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from lambda_helpers import drive, make_memory_runtime, user_input

from iris.adapters.lambda_.summarizer import DeterministicSummarizer, ModelSummarizer
from iris.adapters.memory import FixedClock, MockModelClient, chat_response
from iris.core.errors import ModelCallError
from iris.core.loop import TokenThresholdPolicy
from iris.core.types import ChatMessage, ChatRequest, CompactionRecord, FunctionCall, ToolCall

if TYPE_CHECKING:
    from iris.core.protocols import ModelResult


def test_deterministic_summary_is_wire_valid() -> None:
    """Summary messages are system/user/assistant only, non-empty, no tool calls."""
    summarizer = DeterministicSummarizer()
    messages = [
        ChatMessage(role="system", content="sys"),
        ChatMessage(role="user", content="please change order 4711"),
        ChatMessage(
            role="assistant",
            content="",
            tool_calls=[
                ToolCall(
                    id="c1",
                    function=FunctionCall(name="execute", arguments='{"code": "x"}'),
                )
            ],
        ),
        ChatMessage(role="tool", tool_call_id="c1", content="changed"),
        ChatMessage(role="assistant", content="done: order 4711 is quantity 20"),
    ]
    summary = summarizer.summarize(messages)
    assert summary
    for message in summary:
        assert message.role in {"system", "user", "assistant"}
        assert message.tool_calls is None
        assert (message.content or "") != ""


def test_model_summarizer_falls_back_when_the_model_fails() -> None:
    """A summarizer model error must not fail the turn or lose the history."""
    failing = MockModelClient([ModelCallError("model down", retryable=False)])
    summarizer = ModelSummarizer(model=failing, model_id="mock/model")
    summary = summarizer.summarize([ChatMessage(role="user", content="hello")])
    assert summary[0].role == "system"
    assert summary[1:] == [ChatMessage(role="user", content="hello")]


def test_drive_compacts_and_continues_when_the_policy_triggers() -> None:
    """With a low threshold the runtime appends a compaction anchor and keeps going."""
    runtime = make_memory_runtime()
    runtime = replace(
        runtime,
        compaction_policy=TokenThresholdPolicy(threshold=1),
        summarizer=DeterministicSummarizer(),
    )
    for turn in range(2):
        response = drive(runtime, "sess-compact", user_input(f"turn {turn}"))
        assert response["ok"] is True, response
    records = runtime.journal.read("sess-compact").records
    compactions = [record for record in records if isinstance(record, CompactionRecord)]
    assert compactions
    assert compactions[-1].summary_messages
    assert all(message.role == "system" for message in compactions[-1].summary_messages)


class _DeadlineModel:
    """Answers every call and notes the deadline each one was given."""

    def __init__(self) -> None:
        self.deadlines: list[datetime | None] = []

    def complete(self, request: ChatRequest, deadline_at: datetime | None = None) -> ModelResult:
        self.deadlines.append(deadline_at)
        return MockModelClient([chat_response(content="ok")]).complete(request)


def test_the_summary_is_given_half_of_the_time_left() -> None:
    clock = FixedClock(datetime(2026, 12, 23, tzinfo=UTC))
    model = _DeadlineModel()
    runtime = replace(
        make_memory_runtime(clock=clock, model=model),
        compaction_policy=TokenThresholdPolicy(threshold=1),
        summarizer=ModelSummarizer(model=model, model_id="mock/model"),
    )
    for turn in range(2):
        response = drive(runtime, "sess-half", user_input(f"turn {turn}"), remaining_ms=65_000)
        assert response["ok"] is True, response

    # The margin leaves 60 s: half for a summary, all of it for the run's own call.
    half, whole = (clock.now() + timedelta(seconds=seconds) for seconds in (30, 60))
    assert set(model.deadlines) == {half, whole}


def test_the_fallback_keeps_to_the_configured_cap() -> None:
    failing = MockModelClient([ModelCallError("model down", retryable=False)])
    summarizer = ModelSummarizer(model=failing, model_id="mock/model", max_chars=4000)
    history = [ChatMessage(role="assistant", content="x" * 3000) for _ in range(20)]
    summary = summarizer.summarize(history)
    assert len(summary[0].content or "") <= 4000
