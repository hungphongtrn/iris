"""R1-ABUSE-04/05: model-supplied tool_call ids are trusted as-is.

Assistant tool calls come straight from the model wire (untrusted). SPEC 5.9
requires every assistant tool call to be followed by exactly one matching tool
message. The loop resolves execute calls by comparing tool_call id sets, so a
duplicated id makes the second call look already resolved (it is never
executed), and an empty id is projected verbatim into the tool message.
"""

from iris.adapters.memory.model import chat_response
from iris.core.projection import project_to_messages
from iris.core.types import (
    AssistantMessage,
    ExecuteResultRecord,
    FunctionCall,
    JournalRecord,
    ToolCall,
    UserMessage,
)
from tests.support import DEFAULT_PRINCIPAL, Harness, make_harness


def test_duplicate_tool_call_ids_execute_once_per_call() -> None:
    """Two execute calls with the same id must still both produce a result."""
    call = ToolCall(id="dup", function=FunctionCall(name="execute", arguments='{"code": ""}'))
    harness: Harness = make_harness(
        [
            chat_response(tool_calls=[call, call]),
            chat_response("done"),
        ]
    )
    harness.drive("s", UserMessage(principal=DEFAULT_PRINCIPAL, text="go"))
    results = harness.records_of("s", ExecuteResultRecord)
    assert len(results) == 2


def test_empty_tool_call_id_never_projects_to_wire() -> None:
    """A projected tool message must always carry a non-empty tool_call_id."""
    call = ToolCall(id="", function=FunctionCall(name="execute", arguments='{"code": ""}'))
    records: list[JournalRecord] = [
        AssistantMessage(generation_id="g", text="", tool_calls=[call]),
        ExecuteResultRecord(tool_call_id="", content='{"output": 1}', status="ok"),
    ]
    messages = project_to_messages(records, system_prompt="system")
    tool_messages = [message for message in messages if message.role == "tool"]
    assert tool_messages
    assert all(message.tool_call_id for message in tool_messages)
