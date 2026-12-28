"""Summarizers for the Lambda runtime's default compaction policy.

Two implementations keep compaction safe in every mode:

- DeterministicSummarizer: model-free, deterministic and wire-valid. Used in
  mock/local mode and as the fallback when a live model call fails, so compaction
  can never turn a normal turn into a failure.
- ModelSummarizer: asks the configured ModelClient for a short summary in live
  mode (no tools are offered, so the summary can never call execute).
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast

from iris.core.errors import ModelCallError
from iris.core.types import ChatMessage, ChatRequest

if TYPE_CHECKING:
    from collections.abc import Callable

    from iris.core.protocols import ModelClient, ModelResult

DEFAULT_MAX_SUMMARY_CHARS = 4000
"""Cap on the summary text prepended after compaction."""

_SNIPPET_CHARS = 400
_TOOL_HINT_CHARS = 200
_MAX_HISTORY_LINES = 40

_SUMMARY_SYSTEM_PROMPT = (
    "You summarize an agent conversation so it can continue with less context. "
    "Keep decisions, tool outcomes, open tasks and exact identifiers (order ids, "
    "call ids, quantities). Reply with the summary only."
)


def _clip(text: str, limit: int) -> str:
    """Trim text to limit characters with an explicit marker."""
    if len(text) <= limit:
        return text
    return text[:limit] + "...[truncated]"


def _message_line(message: ChatMessage) -> str:
    """Render one wire message as a compact summary line (never a tool message)."""
    if message.role == "tool":
        return ""
    text = message.content or ""
    tool_calls = message.tool_calls or []
    if message.role == "assistant" and tool_calls:
        names = ", ".join(call.function.name for call in tool_calls)
        text = f"{text} [tool calls: {_clip(names, _TOOL_HINT_CHARS)}]".strip()
    if not text:
        return ""
    return f"{message.role}: {_clip(text, _SNIPPET_CHARS)}"


def _tail_lines(
    messages: list[ChatMessage], *, max_chars: int, max_lines: int | None = None
) -> list[str]:
    """Render only the newest messages needed, in chronological order.

    Walking backwards stops as soon as enough lines/characters are collected, so a
    compaction costs O(kept) instead of O(history) in time and transient memory.
    """
    lines: list[str] = []
    chars = 0
    for message in reversed(messages):
        line = _message_line(message)
        if not line:
            continue
        lines.append(line)
        chars += len(line) + 1
        if chars >= max_chars or (max_lines is not None and len(lines) >= max_lines):
            break
    lines.reverse()
    return lines


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True, slots=True)
class DeterministicSummarizer:
    """Deterministic, model-free summary messages (wire-valid by construction)."""

    max_chars: int = DEFAULT_MAX_SUMMARY_CHARS

    def summarize(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        """Summarize projected history into one non-empty system message."""
        tail = _tail_lines(messages, max_chars=self.max_chars, max_lines=_MAX_HISTORY_LINES)
        body = "\n".join(tail) if tail else "(no conversational content)"
        content = _clip(
            f"Summary of the earlier conversation ({len(messages)} messages):\n{body}",
            self.max_chars,
        )
        return [ChatMessage(role="system", content=content)]


@dataclass(frozen=True, slots=True)
class ModelSummarizer:
    """Model-backed summary for live mode, with a deterministic fallback."""

    model: ModelClient
    model_id: str
    max_chars: int = DEFAULT_MAX_SUMMARY_CHARS
    fallback: DeterministicSummarizer = field(default_factory=DeterministicSummarizer)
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
        history = "\n".join(_tail_lines(messages, max_chars=self.max_chars * 4))
        request = ChatRequest(
            model=self.model_id,
            messages=[
                ChatMessage(role="system", content=_SUMMARY_SYSTEM_PROMPT),
                ChatMessage(
                    role="user",
                    content=_clip(history or "(empty conversation)", self.max_chars * 4),
                ),
            ],
        )
        try:
            result = self._complete(request)
        except ModelCallError:
            return self.fallback.summarize(messages)
        choice = result.response.choices[0] if result.response.choices else None
        content = choice.message.content if choice is not None else None
        if content is None or content == "":
            return self.fallback.summarize(messages)
        return [
            ChatMessage(
                role="system",
                content=_clip(f"Summary of the earlier conversation:\n{content}", self.max_chars),
            )
        ]


__all__ = [
    "DEFAULT_MAX_SUMMARY_CHARS",
    "DeterministicSummarizer",
    "ModelSummarizer",
]
