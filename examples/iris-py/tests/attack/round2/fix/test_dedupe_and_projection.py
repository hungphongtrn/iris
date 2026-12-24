"""R2-FIX: at-least-once dedupe and tool-result pairing after round-1 changes.

Two independent claims from SPEC 5.2 / 5.9 that the round-1 code does not keep:

* message_id dedupe only scans the rehydrated tail, so once a compaction anchor
  hides the accepted user.message a redelivery starts a second run (and can
  repeat an unsafe side effect).
* projection resets its duplicate-id occurrence counter per assistant message,
  so a later assistant call that reuses an id receives an earlier call's tool
  result (or even a completed result for a call that is still dangling).
"""

from __future__ import annotations

from iris.adapters.memory import chat_response
from iris.core.projection import project_to_messages
from iris.core.types import (
    AssistantMessage,
    ChatMessage,
    CompactionRecord,
    ExecuteResultRecord,
    FunctionCall,
    JournalRecord,
    NoOp,
    ToolCall,
    UserMessage,
)
from tests.support import DEFAULT_PRINCIPAL, Harness, make_harness


class _AlwaysCompact:
    """Compaction policy that anchors before every LLM turn."""

    def should_compact(self, _records: object, _messages: object) -> bool:
        """Always request compaction."""
        return True


class _Summarizer:
    """One wire-valid summary message."""

    def summarize(self, _messages: list[ChatMessage]) -> list[ChatMessage]:
        """Return a single assistant summary."""
        return [ChatMessage(role="assistant", content="summary")]


def test_message_id_dedupe_survives_compaction() -> None:
    """A redelivered user.message id must still be a NoOp after compaction."""
    harness: Harness = make_harness([chat_response(content="ok"), chat_response(content="ok")])
    harness.compaction_policy = _AlwaysCompact()
    harness.summarizer = _Summarizer()
    message = UserMessage(principal=DEFAULT_PRINCIPAL, text="hello", message_id="delivery-1")
    first = harness.drive("s1", message)
    assert first.type == "turn.done"
    assert harness.records_of("s1", CompactionRecord) != []
    second = harness.drive("s1", message)
    assert isinstance(second, NoOp)
    assert second.reason == "duplicate_message"


def _execute_call(call_id: str) -> ToolCall:
    """Assistant tool call with a caller-chosen id."""
    return ToolCall(
        id=call_id,
        function=FunctionCall(name="execute", arguments='{"code": "pass"}'),
    )


def test_duplicate_call_ids_across_turns_keep_their_own_results() -> None:
    """Each assistant call must get its own result; a dangling call is synthesized."""
    records: list[JournalRecord] = [
        AssistantMessage(tool_calls=[_execute_call("call_1")]),
        ExecuteResultRecord(tool_call_id="call_1", content="first-result"),
        AssistantMessage(tool_calls=[_execute_call("call_1")]),
    ]
    messages = project_to_messages(records, system_prompt="sys")
    tool_contents = [message.content for message in messages if message.role == "tool"]
    assert tool_contents == ["first-result", '{"status":"interrupted"}']


def test_duplicate_call_ids_with_two_results_keep_their_order() -> None:
    """Two results for one reused id pair with the calls in journal order."""
    records: list[JournalRecord] = [
        AssistantMessage(tool_calls=[_execute_call("call_1")]),
        ExecuteResultRecord(tool_call_id="call_1", content="first-result"),
        AssistantMessage(tool_calls=[_execute_call("call_1")]),
        ExecuteResultRecord(tool_call_id="call_1", content="second-result"),
    ]
    messages = project_to_messages(records, system_prompt="sys")
    tool_contents = [message.content for message in messages if message.role == "tool"]
    assert tool_contents == ["first-result", "second-result"]
