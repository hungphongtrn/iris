"""The Lambda runtime's default compaction policy and its summarizers.

Two implementations keep compaction safe in every mode:

- DeterministicSummarizer: model-free, deterministic and wire-valid. Used in
  mock/local mode and as the fallback when a live model call fails, so compaction
  can never turn a normal turn into a failure.
- ModelSummarizer: asks the configured ModelClient for a short summary in live
  mode (no tools are offered, so the summary can never call execute).
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast, override

from iris.core.errors import ModelCallError
from iris.core.loop import TokenThresholdPolicy
from iris.core.types import (
    AssistantMessage,
    ChatMessage,
    ChatRequest,
    ExecuteResultRecord,
    UserMessageRecord,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from iris.core.protocols import ModelClient, ModelResult
    from iris.core.types import JournalRecord

DEFAULT_MAX_SUMMARY_CHARS = 24_000
"""Cap on a model-written summary."""

DEFAULT_MAX_DIGEST_CHARS = 48_000
"""Cap on the model-free summary. An earlier summary takes at most half of it, about the
length of a model summary."""

_LINE_CHARS = 4000
_SUMMARY_HEADER = "Summary of the earlier conversation"
_LEFT_OUT = "[older lines left out]"
_CUT = "...[truncated]"

_SUMMARY_SYSTEM_PROMPT = (
    "You summarize an agent conversation so it can continue with less context. "
    "Keep decisions, tool outcomes, open tasks and exact identifiers (order ids, "
    "call ids, quantities). Reply with the summary only."
)


def _clip(text: str, limit: int) -> str:
    """Trim text to limit characters with an explicit marker."""
    if len(text) <= limit:
        return text
    return text[:limit] + _CUT


def _newest_lines(message: ChatMessage) -> Iterator[str]:
    """One message's transcript lines, newest first."""
    if message.role == "system":
        return
    if message.role == "assistant":
        for call in reversed(message.tool_calls or []):
            function = call.function
            line = f"assistant called {function.name}({function.arguments})"
            yield _clip(line, _LINE_CHARS)
    if bool(message.content):
        speaker = "tool result" if message.role == "tool" else message.role
        yield _clip(f"{speaker}: {message.content}", _LINE_CHARS)


def _unanswered(messages: list[ChatMessage]) -> list[ChatMessage]:
    """The user messages at the end, which nothing has answered yet."""
    waiting: list[ChatMessage] = []
    for message in reversed(messages):
        if message.role != "user":
            break
        waiting.append(message)
    waiting.reverse()
    return waiting


def _earlier_summary(messages: list[ChatMessage]) -> str:
    """The body of the summary this history already starts with, if any."""
    # It follows the system prompt.
    for message in messages[:2]:
        content = message.content or ""
        if message.role == "system" and content.startswith(_SUMMARY_HEADER):
            return content.partition("\n")[2]
    return ""


def _transcript(messages: list[ChatMessage], waiting: int, max_chars: int) -> str:
    """Render the history before the last `waiting` messages within `max_chars`.

    The newest lines are kept. An earlier summary is always kept, cut in the middle if it
    would take more than half of the room. The walk stops once the room is full, so a
    compaction costs O(kept), not O(history).
    """
    earlier = _earlier_summary(messages)
    half = max_chars // 2
    if len(earlier) > half:
        # Both ends: a model-free summary has its newest facts last.
        kept = max(half - len(_CUT), 0) // 2
        earlier = earlier[:kept] + _CUT + earlier[len(earlier) - kept :]
    room = max_chars - len(earlier)

    def newest_first() -> Iterator[str]:
        for index in range(len(messages) - waiting - 1, -1, -1):
            yield from _newest_lines(messages[index])

    lines: list[str] = []
    for line in newest_first():
        if len(line) + 1 > room:
            if not lines:
                lines.append(line[:room])
            lines.append(_LEFT_OUT)
            break
        lines.append(line)
        room -= len(line) + 1
    if earlier:
        lines.append(earlier)
    lines.reverse()
    return "\n".join(lines)


def _summary_messages(body: str, waiting: list[ChatMessage]) -> list[ChatMessage]:
    """The summary, followed by the words still waiting for an answer."""
    return [ChatMessage(role="system", content=f"{_SUMMARY_HEADER}:\n{body}"), *waiting]


@dataclass(frozen=True, slots=True)
class BetweenRunsPolicy(TokenThresholdPolicy):
    """Compact a long history only when a new run is about to start.

    A summary holds no tool calls, so one taken in the middle of a run would lose
    what was just done.
    """

    @override
    def should_compact(self, _records: list[JournalRecord], messages: list[ChatMessage]) -> bool:
        """True before a run's first request, over the threshold, with work to summarize."""
        turns = (UserMessageRecord, AssistantMessage, ExecuteResultRecord)
        latest = next((r for r in reversed(_records) if isinstance(r, turns)), None)
        return (
            isinstance(latest, UserMessageRecord)
            and messages[-1].role == "user"
            and any(message.role in {"assistant", "tool"} for message in messages)
            and TokenThresholdPolicy.should_compact(self, _records, messages)
        )


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True, slots=True)
class DeterministicSummarizer:
    """Deterministic, model-free summary messages (wire-valid by construction)."""

    max_chars: int = DEFAULT_MAX_DIGEST_CHARS

    def summarize(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        """Summarize projected history as its newest transcript lines."""
        waiting = _unanswered(messages)
        overhead = len(_SUMMARY_HEADER) + len(_LEFT_OUT) + 3
        body = _transcript(messages, len(waiting), max(self.max_chars - overhead, 0))
        return _summary_messages(body or "(no conversational content)", waiting)


@dataclass(frozen=True, slots=True)
class ModelSummarizer:
    """Model-backed summary for live mode, with a deterministic fallback."""

    model: ModelClient
    model_id: str
    max_chars: int = DEFAULT_MAX_SUMMARY_CHARS
    fallback: DeterministicSummarizer | None = None
    """Used when the model gives no summary; by default one with the same `max_chars`."""
    deadline_at: datetime | None = None
    """The invocation's deadline, when it has one."""
    now: Callable[[], datetime] = _utc_now

    def _complete(self, request: ChatRequest) -> ModelResult:
        """Call the model, leaving the run's own call at least half of the time left."""
        complete = self.model.complete
        if self.deadline_at is None or "deadline_at" not in inspect.signature(complete).parameters:
            return complete(request)
        now = self.now()
        halfway = now + (self.deadline_at - now) / 2
        return cast("Callable[..., ModelResult]", complete)(request, deadline_at=halfway)

    def summarize(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        """Ask the model for a summary; fall back deterministically on failure."""
        waiting = _unanswered(messages)
        history = _transcript(messages, len(waiting), self.max_chars * 4)
        request = ChatRequest(
            model=self.model_id,
            messages=[
                ChatMessage(role="system", content=_SUMMARY_SYSTEM_PROMPT),
                ChatMessage(role="user", content=history or "(empty conversation)"),
            ],
        )
        fallback = self.fallback or DeterministicSummarizer(self.max_chars)
        try:
            result = self._complete(request)
        except ModelCallError:
            return fallback.summarize(messages)
        choice = result.response.choices[0] if result.response.choices else None
        content = choice.message.content if choice is not None else None
        if content is None or content == "":
            return fallback.summarize(messages)
        return _summary_messages(_clip(content, self.max_chars), waiting)


__all__ = [
    "DEFAULT_MAX_DIGEST_CHARS",
    "DEFAULT_MAX_SUMMARY_CHARS",
    "BetweenRunsPolicy",
    "DeterministicSummarizer",
    "ModelSummarizer",
]
