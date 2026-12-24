"""R1-RACE: ExecBudget counters are recomputed from the post-compaction tail.

After a compaction anchor, a fresh drive() rehydrates only records after the
anchor, so llm.request/llm.response/turn.parked records of the same run that sit
before the anchor no longer count against max_llm_turns, max_cost_usd or
max_wakeups (SPEC 2.1 ExecBudget, 5.3 budget checks, 5.7 wake bound, 5.8).
"""

from typing import Any

from iris.adapters.memory import chat_response, execute_call
from iris.adapters.memory.model import Step
from iris.core.protocols import ToolContext, ToolHandler
from iris.core.types import (
    ChatMessage,
    ExecBudget,
    LlmRequest,
    LlmResponse,
    Outcome,
    Pending,
    ResumeDelay,
    TurnParkedRecord,
    Usage,
    UserMessage,
)
from tests.support import DEFAULT_PRINCIPAL, Harness, make_harness

WAKE_AT = "2026-12-23T00:00:00Z"


class _AlwaysCompact:
    """Compaction policy that anchors before every LLM turn."""

    def should_compact(self, _records: object, _messages: object) -> bool:
        return True


class _Summarizer:
    """One wire-valid summary message."""

    def summarize(self, _messages: list[ChatMessage]) -> list[ChatMessage]:
        return [ChatMessage(role="assistant", content="summary")]


def _user(text: str = "go") -> UserMessage:
    return UserMessage(principal=DEFAULT_PRINCIPAL, text=text)


def _alternating_pending(calls: dict[str, int]) -> ToolHandler:
    """Tool that parks on odd calls and succeeds on even calls."""

    def tool(_args: dict[str, Any], _ctx: ToolContext) -> object:
        calls["n"] += 1
        return Pending(wake_at=WAKE_AT) if calls["n"] % 2 == 1 else "ok"

    return tool


def _execute_steps(count: int, usage: Usage | None = None) -> list[Step]:
    return [
        chat_response(
            tool_calls=[execute_call(f"c{index}", 'tools.call {"name": "tool", "args": {}}')],
            usage=usage,
        )
        for index in range(count)
    ]


def _drive_until_terminal(harness: Harness, limit: int = 12) -> Outcome:
    outcome = harness.drive("s1", _user())
    for _ in range(limit):
        wake_id = getattr(outcome, "wake_id", None)
        if not wake_id or outcome.type != "turn.parked":
            break
        outcome = harness.drive("s1", ResumeDelay(wake_id=wake_id))
    return outcome


def test_max_llm_turns_bounded_across_compaction() -> None:
    harness = make_harness(
        _execute_steps(10),
        budget=ExecBudget(max_llm_turns=2, max_wakeups=100),
    )
    harness.add_tool("tool", _alternating_pending({"n": 0}))
    harness.compaction_policy = _AlwaysCompact()
    harness.summarizer = _Summarizer()
    _drive_until_terminal(harness)
    assert len(harness.records_of("s1", LlmRequest)) <= 2


def test_max_cost_bounded_across_compaction() -> None:
    usage = Usage(prompt_tokens=10, completion_tokens=10, total_tokens=20, cost=0.4)
    harness = make_harness(
        _execute_steps(10, usage),
        budget=ExecBudget(max_cost_usd=0.5, max_wakeups=100),
    )
    harness.add_tool("tool", _alternating_pending({"n": 0}))
    harness.compaction_policy = _AlwaysCompact()
    harness.summarizer = _Summarizer()
    _drive_until_terminal(harness)
    spent = sum(record.cost_usd for record in harness.records_of("s1", LlmResponse))
    assert spent <= 0.5 + 0.4


def test_max_wakeups_bounded_across_compaction() -> None:
    harness = make_harness(_execute_steps(4), budget=ExecBudget(max_wakeups=2))
    counter = {"n": 0}

    def flaky(_args: dict[str, Any], _ctx: ToolContext) -> object:
        counter["n"] += 1
        return Pending(wake_at=WAKE_AT) if counter["n"] in (1, 3, 4) else "ok"

    harness.add_tool("tool", flaky)
    harness.compaction_policy = _AlwaysCompact()
    harness.summarizer = _Summarizer()
    _drive_until_terminal(harness)
    parks = [
        record for record in harness.records_of("s1", TurnParkedRecord) if record.reason == "delay"
    ]
    assert len(parks) <= 2
