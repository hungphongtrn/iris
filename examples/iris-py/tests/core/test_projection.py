"""Wire validity of project_to_messages across normal and abnormal journals."""

from typing import Any

from iris.core.projection import project_to_messages
from iris.core.types import (
    ApprovalSuperseded,
    AssistantMessage,
    ChatMessage,
    CompactionRecord,
    ExecuteResultRecord,
    FunctionCall,
    JournalRecord,
    Manifest,
    ManifestDiff,
    Principal,
    RuntimeUpdate,
    StepUnconfirmed,
    ToolCall,
    Unconfirmed,
    UserMessageRecord,
)

PRINCIPAL = Principal(tenant_id="t", actor_id="a")


def _call(call_id: str) -> ToolCall:
    return ToolCall(id=call_id, function=FunctionCall(name="execute", arguments="{}"))


def _present(value: object) -> bool:
    """True for a non-empty string/list (None counts as absent)."""
    return value is not None and bool(value)


def _assert_wire_valid(messages: list[ChatMessage]) -> None:
    assert messages, "projection must not be empty"
    assert messages[0].role == "system"
    assert _present(messages[0].content)
    for index, message in enumerate(messages):
        if message.role == "assistant":
            assert _present(message.content) or _present(message.tool_calls)
            for call in message.tool_calls or []:
                following = messages[index + 1]
                assert following.role == "tool"
                assert following.tool_call_id == call.id
                assert _present(following.content)
        if message.role == "tool":
            assert _present(message.content)
            previous = messages[index - 1]
            assert previous.role == "assistant"
            assert message.tool_call_id in {c.id for c in previous.tool_calls or []}


def test_basic_conversation_and_runtime_delta() -> None:
    records: list[JournalRecord] = [
        UserMessageRecord(principal=PRINCIPAL, text="hello"),
        RuntimeUpdate(
            diff=ManifestDiff(added_tools=["x"]),
            announced_manifest=Manifest(),
            rendered_text="<runtime-update>added x</runtime-update>",
        ),
        AssistantMessage(text="calling", tool_calls=[_call("c1")]),
        ExecuteResultRecord(tool_call_id="c1", content='{"output":1}'),
        AssistantMessage(text="done"),
    ]
    messages = project_to_messages(records, system_prompt="SYS")
    assert messages[0] == ChatMessage(role="system", content="SYS")
    assert messages[1] == ChatMessage(role="user", content="hello")
    assert messages[2].role == "user"
    assert "<runtime-update>" in (messages[2].content or "")
    assert messages[3].role == "assistant"
    assert messages[4] == ChatMessage(role="tool", tool_call_id="c1", content='{"output":1}')
    _assert_wire_valid(messages)


def test_dangling_call_is_interrupted() -> None:
    records: list[JournalRecord] = [AssistantMessage(text="", tool_calls=[_call("c1")])]
    messages = project_to_messages(records, system_prompt="SYS")
    assert messages[2] == ChatMessage(
        role="tool", tool_call_id="c1", content='{"status":"interrupted"}'
    )
    _assert_wire_valid(messages)


def test_superseded_and_unconfirmed_dangling_results() -> None:
    records: list[JournalRecord] = [
        AssistantMessage(text="", tool_calls=[_call("c1")]),
        ApprovalSuperseded(call_id="park-1", reason="user_message"),
        AssistantMessage(text="", tool_calls=[_call("c2")]),
        StepUnconfirmed(
            step_key="r.t0.c0",
            tool="t",
            args_hash="h",
            unconfirmed=Unconfirmed(correlation_id="r.t0.c0", verify_with="status"),
        ),
    ]
    messages = project_to_messages(records, system_prompt="SYS")
    tools = [m for m in messages if m.role == "tool"]
    assert tools[0].content == '{"status":"superseded"}'
    assert '"unconfirmed"' in (tools[1].content or "")
    assert '"verify_with":"status"' in (tools[1].content or "")
    _assert_wire_valid(messages)


def test_orphan_tool_result_is_dropped() -> None:
    records: list[JournalRecord] = [ExecuteResultRecord(tool_call_id="ghost", content="{}")]
    messages = project_to_messages(records, system_prompt="SYS")
    assert messages == [ChatMessage(role="system", content="SYS")]


def test_empty_user_text_gets_placeholder() -> None:
    records: list[JournalRecord] = [UserMessageRecord(principal=PRINCIPAL, text="")]
    messages = project_to_messages(records, system_prompt="SYS")
    assert messages[1].content == "(empty message)"


def test_empty_assistant_message_is_skipped() -> None:
    records: list[JournalRecord] = [AssistantMessage(text="")]
    messages = project_to_messages(records, system_prompt="SYS")
    assert [m.role for m in messages] == ["system"]


def test_compaction_resets_projection() -> None:
    records: list[JournalRecord] = [
        UserMessageRecord(principal=PRINCIPAL, text="before"),
        AssistantMessage(text="reply before"),
        CompactionRecord(
            compacted_up_to_offset=2,
            summary_messages=[ChatMessage(role="system", content="summary")],
            manifest_snapshot=Manifest(),
        ),
        UserMessageRecord(principal=PRINCIPAL, text="after"),
    ]
    messages = project_to_messages(records, system_prompt="SYS")
    assert [m.content for m in messages] == ["SYS", "summary", "after"]


def test_summary_messages_are_sanitized() -> None:
    summary: list[Any] = [
        ChatMessage(role="system", content="ok"),
        ChatMessage(role="tool", content="bad", tool_call_id="x"),
        ChatMessage(role="assistant", content=""),
        ChatMessage(role="user", content="fine"),
    ]
    messages = project_to_messages([], system_prompt="SYS", summary_messages=summary)
    assert [m.content for m in messages] == ["SYS", "ok", "fine"]
