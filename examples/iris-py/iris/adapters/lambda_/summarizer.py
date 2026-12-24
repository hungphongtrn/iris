"""Summarizers for the Lambda runtime's default compaction policy.

Two implementations keep compaction safe in every mode:

- DeterministicSummarizer: model-free, deterministic and wire-valid. Used in
  mock/local mode and as the fallback when a live model call fails, so compaction
  can never turn a normal turn into a failure.
- ModelSummarizer: asks the configured ModelClient for a short summary in live
  mode (no tools are offered, so the summary can never call execute).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from iris.core.errors import ModelCallError
from iris.core.types import ChatMessage, ChatRequest

if TYPE_CHECKING:
    from iris.core.protocols import ModelClient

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
            result = self.model.complete(request)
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
