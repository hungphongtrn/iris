"""R2-SCALE findings: the bottlenecks left after the round-1 fixes.

Each test is deterministic (counts of records/messages, never wall-clock
thresholds), marked xfail(strict=True) so the gate stays green until a defender
fixes the defect, and fast enough to run in the normal suite (<30 s each).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast, override

from bench.runtime import RealClock, ThreadSafeIdGen
from bench.scenarios import (
    SYSTEM_PROMPT,
    build_registry,
    model_client,
    principal_for,
    seed_history,
)
from iris.adapters.lambda_.summarizer import DeterministicSummarizer
from iris.adapters.memory import (
    FakeSandbox,
    InMemoryArtifactStore,
    InMemoryJournal,
    MockModelClient,
)
from iris.adapters.memory.model import Step, chat_response, execute_call
from iris.core import loop, projection
from iris.core.loop import (
    CompactionPolicy,
    DriveDeps,
    ModelConfig,
    TokenThresholdPolicy,
    drive,
)
from iris.core.types import ChatMessage, ExecBudget, UserMessage

if TYPE_CHECKING:
    from collections.abc import Iterator

    import pytest

    from iris.core.types import JournalRecord


class _CountingMessages(list[ChatMessage]):
    """List of messages that counts how many elements an iteration consumed."""

    def __init__(self, items: list[ChatMessage]) -> None:
        super().__init__(items)
        self.iterated = 0

    @override
    def __iter__(self) -> Iterator[ChatMessage]:
        for item in super().__iter__():
            self.iterated += 1
            yield item


def _deps(
    journal: InMemoryJournal,
    *,
    model: MockModelClient,
    compaction: bool = False,
) -> DriveDeps:
    clock = RealClock()
    policy = TokenThresholdPolicy(threshold=1) if compaction else None
    return DriveDeps(
        journal=journal,
        sandbox=FakeSandbox(),
        registry=build_registry(),
        model=model,
        artifacts=InMemoryArtifactStore(),
        clock=clock,
        ids=ThreadSafeIdGen(),
        system_prompt=SYSTEM_PROMPT,
        model_config=ModelConfig(model="mock/model"),
        compaction_policy=cast("CompactionPolicy | None", policy),
        summarizer=DeterministicSummarizer() if compaction else None,
    )


def _counting_projection() -> tuple[object, dict[str, int]]:
    """Return a projection wrapper that counts non-empty projections."""
    counts = {"full": 0}
    original = projection.project_to_messages

    def counted(
        records: list[JournalRecord],
        *,
        system_prompt: str | None = None,
        summary_messages: list[ChatMessage] | None = None,
    ) -> list[ChatMessage]:
        if len(records) > 0:
            counts["full"] += 1
        return original(records, system_prompt=system_prompt, summary_messages=summary_messages)

    return counted, counts


def test_a_drive_projects_the_history_once(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = RealClock()
    ids = ThreadSafeIdGen()
    registry = build_registry()
    journal = InMemoryJournal(clock=clock.now)
    seed_history(
        journal,
        "s",
        200,
        clock=clock,
        registry=registry,
        ids=ids,
        principal=principal_for(0),
        system_prompt=SYSTEM_PROMPT,
    )
    counted, counts = _counting_projection()
    monkeypatch.setattr(loop, "project_to_messages", counted)
    monkeypatch.setattr(projection, "project_to_messages", counted)
    steps: list[Step] = [chat_response(content="turn 0: ok")]
    deps = _deps(journal, model=model_client(steps))
    outcome = drive("s", UserMessage(principal=principal_for(0), text="hi"), deps, ExecBudget())
    assert outcome.type == "turn.done"
    assert counts["full"] <= 1


def _run_tool_turns(monkeypatch: pytest.MonkeyPatch, turns: int, *, compaction: bool) -> list[int]:
    """Run one drive with `turns` execute passes and return projected record counts."""
    clock = RealClock()
    journal = InMemoryJournal(clock=clock.now)
    steps: list[Step] = [
        chat_response(
            tool_calls=[execute_call(f"call-{index}", 'tools.call {"name": "echo", "args": {}}')]
        )
        for index in range(turns)
    ]
    steps.append(chat_response(content="done"))
    deps = _deps(journal, model=MockModelClient(steps), compaction=compaction)
    seen: list[int] = []
    original = loop.project_to_messages

    def counted(
        records: list[JournalRecord],
        *,
        system_prompt: str | None = None,
        summary_messages: list[ChatMessage] | None = None,
    ) -> list[ChatMessage]:
        seen.append(len(records))
        return original(records, system_prompt=system_prompt, summary_messages=summary_messages)

    monkeypatch.setattr(loop, "project_to_messages", counted)
    outcome = drive("s", UserMessage(principal=principal_for(0), text="go"), deps, ExecBudget())
    assert outcome.type == "turn.done"
    return seen


def test_compaction_bounds_the_records_projected_per_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _run_tool_turns(monkeypatch, 6, compaction=True)
    assert max(seen) <= 20


def test_compaction_policy_stops_once_the_threshold_is_reached() -> None:
    messages = _CountingMessages(
        [ChatMessage(role="user", content="x" * 100) for _ in range(100_000)]
    )
    policy = TokenThresholdPolicy(threshold=10)
    assert policy.should_compact([], cast("list[ChatMessage]", messages)) is True
    assert messages.iterated <= 100


def test_compaction_summarizer_does_not_walk_the_whole_history() -> None:
    messages = _CountingMessages(
        [ChatMessage(role="assistant", content="y" * 100) for _ in range(100_000)]
    )
    summary = DeterministicSummarizer().summarize(cast("list[ChatMessage]", messages))
    assert len(summary) == 1
    assert messages.iterated <= 1000
