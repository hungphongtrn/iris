"""Runtime updates, compaction, artifact spill, aborted generations, replay completeness."""

import json

from iris.adapters.memory import MockModelClient, chat_response, execute_call
from iris.core.loop import TokenThresholdPolicy, _principal
from iris.core.projection import reconstruct_request_messages
from iris.core.protocols import ModelResult
from iris.core.types import (
    AssistantMessage,
    ChatMessage,
    CompactionRecord,
    ExecBudget,
    ExecuteResultRecord,
    FunctionCall,
    JournalRecord,
    LlmRequest,
    LlmResponse,
    ModelGenerationAborted,
    ModelTextDelta,
    Principal,
    RuntimeUpdate,
    SessionCreated,
    StepStarted,
    ToolCall,
    ToolSpec,
    TurnDoneRecord,
    UserMessage,
    UserMessageRecord,
)
from tests.support import DEFAULT_PRINCIPAL, Harness, make_harness

PRINCIPAL = DEFAULT_PRINCIPAL


def user(text: str = "go") -> UserMessage:
    """A user message from the default principal."""
    return UserMessage(principal=PRINCIPAL, text=text)


def _messages(harness: Harness, request: LlmRequest) -> list[ChatMessage]:
    """Reconstruct the full wire messages of a stored llm.request."""
    return reconstruct_request_messages(
        harness.records("s1"), request, system_prompt=harness.system_prompt
    )


def test_runtime_update_announced_before_next_llm_call() -> None:
    def spawn(_args: object, _ctx: object) -> object:
        harness.registry.add_tool(ToolSpec(name="spawned"), lambda args, _ctx: args)
        return {"spawned": True}

    harness = make_harness(
        [
            chat_response(
                tool_calls=[execute_call("c1", 'tools.call {"name": "spawn", "args": {}}')]
            ),
            chat_response(content="done"),
        ]
    )
    harness.add_tool("spawn", spawn)
    harness.drive("s1", user())
    updates = harness.records_of("s1", RuntimeUpdate)
    assert len(updates) == 1
    assert updates[0].diff.added_tools == ["spawned"]
    second_request = harness.records_of("s1", LlmRequest)[1]
    contents = [m.content for m in _messages(harness, second_request)]
    assert any(c and "<runtime-update>" in c for c in contents)
    assert updates[0].offset is not None
    assert second_request.offset is not None
    assert updates[0].offset < second_request.offset


class _OncePolicy:
    """Compact exactly once (keeps projection assertions simple)."""

    def __init__(self) -> None:
        self.used = False

    def should_compact(self, _records: object, _messages: object) -> bool:
        if self.used:
            return False
        self.used = True
        return True


class _Summarizer:
    """Return one wire-valid summary message and remember its input."""

    def __init__(self) -> None:
        self.inputs: list[list[ChatMessage]] = []

    def summarize(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        self.inputs.append(messages)
        return [ChatMessage(role="assistant", content="earlier conversation summary")]


def test_compaction_policy_and_summarizer() -> None:
    summarizer = _Summarizer()
    harness = make_harness(
        [
            chat_response(
                tool_calls=[execute_call("c1", 'tools.call {"name": "echo", "args": {}}')]
            ),
            chat_response(content="done"),
        ]
    )
    harness.add_tool("echo", lambda args, _ctx: args)
    harness.compaction_policy = _OncePolicy()
    harness.summarizer = summarizer
    harness.drive("s1", user())
    compactions = harness.records_of("s1", CompactionRecord)
    assert len(compactions) == 1
    assert summarizer.inputs
    second_request = harness.records_of("s1", LlmRequest)[1]
    messages = _messages(harness, second_request)
    assert messages[0].role == "system"
    assert messages[1].content == "earlier conversation summary"


def test_token_threshold_policy_counts_projected_characters() -> None:
    assert TokenThresholdPolicy(threshold=0).should_compact([], [])
    assert not TokenThresholdPolicy(threshold=1_000_000).should_compact(
        [], [ChatMessage(role="user", content="hi")]
    )


def test_output_cap_spills_to_artifact_store() -> None:
    harness = make_harness(
        [
            chat_response(
                tool_calls=[execute_call("c1", 'tools.call {"name": "big", "args": {}}')]
            ),
            chat_response(content="done"),
        ],
        budget=ExecBudget(max_output_bytes=20),
    )
    harness.add_tool("big", lambda _args, _ctx: "x" * 200)
    harness.drive("s1", user())
    result = harness.records_of("s1", ExecuteResultRecord)[0]
    assert result.artifact is not None
    content = json.loads(result.content)
    assert content["truncated"] is True
    assert content["original_bytes"] > 20
    stored = harness.artifacts.get(content["artifact"]["artifact_id"])
    assert b'"stdout":""' in stored


def test_artifacts_read_host_function_inside_drive() -> None:
    harness = make_harness(
        [
            chat_response(content="first"),
        ]
    )
    harness.drive("s1", user())
    ref = harness.artifacts.put(b"hello artifact", "text/plain")
    harness.model = MockModelClient(
        [
            chat_response(
                tool_calls=[
                    execute_call("c1", f'artifacts.read {{"artifact_id": "{ref.artifact_id}"}}')
                ]
            ),
            chat_response(content="done"),
        ]
    )
    harness.drive("s1", user("again"))
    results = harness.records_of("s1", ExecuteResultRecord)
    assert "hello artifact" in results[-1].content


def test_generation_aborted_event_is_streamed() -> None:
    response = chat_response(content="partial")
    result = ModelResult(
        raw_request={"model": "mock/model"},
        raw_response={"choices": []},
        response=response,
        events=[ModelTextDelta(text="partial"), ModelGenerationAborted(reason="reset")],
    )
    harness = make_harness([result])
    harness.drive("s1", user())
    assert harness.stream_types("s1") == [
        "turn.started",
        "text.delta",
        "generation.aborted",
        "turn.done",
    ]


def test_non_execute_tool_name_is_rejected() -> None:
    other = ToolCall(id="c1", function=FunctionCall(name="other", arguments="{}"))
    harness = make_harness([chat_response(tool_calls=[other]), chat_response(content="done")])
    harness.drive("s1", user())
    result = harness.records_of("s1", ExecuteResultRecord)[0]
    assert '"unknown_tool"' in result.content


def test_replay_completeness_fails_closed_when_script_skips_a_step() -> None:
    harness = make_harness([chat_response(content="done")])
    harness.add_tool("echo", lambda args, _ctx: args, replay="safe")
    token = harness.journal.acquire_lease("s1", 60, harness.clock.now())
    session_created = SessionCreated(session_id="s1", manifest=harness.registry.manifest())
    seed: list[JournalRecord] = [
        session_created,
        UserMessageRecord(principal=PRINCIPAL, text="go", message_id="m1", run_id="run-1"),
        LlmRequest(
            generation_id="gen-1",
            request={},
            message_count=1,
            messages_sha256="0" * 64,
            turn=0,
            attempt=1,
            run_id="run-1",
        ),
        LlmResponse(generation_id="gen-1", response={}, run_id="run-1"),
        AssistantMessage(
            generation_id="gen-1",
            tool_calls=[execute_call("c1", 'tools.call {"name": "echo", "args": {}}')],
            run_id="run-1",
        ),
        StepStarted(
            step_key="run-1.t0.c5",
            tool="echo",
            args_hash="0" * 64,
            run_id="run-1",
        ).model_copy(update={"pass_id": "c1"}),
    ]
    harness.journal.append("s1", 0, token, "seed", seed)
    harness.journal.release_lease("s1", token)
    harness.drive("s1", UserMessage(principal=PRINCIPAL, text="go", message_id="m1"))
    result = harness.records_of("s1", ExecuteResultRecord)[0]
    assert result.status == "replay_diverged"
    assert '"run-1.t0.c5"' in result.content


def test_two_user_turns_see_prior_history() -> None:
    harness = make_harness(
        [chat_response(content="first reply"), chat_response(content="second reply")]
    )
    harness.drive("s1", user("first"))
    harness.drive("s1", user("second"))
    second_request = harness.records_of("s1", LlmRequest)[1]
    roles = [m.role for m in _messages(harness, second_request)]
    assert roles == ["system", "user", "assistant", "user"]
    assert [r.type for r in harness.records_of("s1", TurnDoneRecord)] == ["turn.done", "turn.done"]


def test_principal_helper_defaults_when_run_message_missing() -> None:
    fallback = _principal([], "run-x")
    assert fallback == Principal(tenant_id="unknown", actor_id="unknown")
