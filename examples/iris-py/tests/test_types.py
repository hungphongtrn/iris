"""Round-trip, tolerance and immutability tests for every iris.core.types variant."""

from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError

from iris.core.types import (
    INPUT_ADAPTER,
    JOURNAL_RECORD_ADAPTER,
    MODEL_EVENT_ADAPTER,
    OUTCOME_ADAPTER,
    SANDBOX_RESULT_ADAPTER,
    STREAM_EVENT_ADAPTER,
    ApprovalDecided,
    ApprovalDecision,
    ApprovalRequestedEvent,
    ApprovalSuperseded,
    ArtifactRef,
    AssistantMessage,
    Cancel,
    CancelRequested,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    Choice,
    ClientStreamEvent,
    CompactionRecord,
    Completed,
    ExecBudget,
    ExecuteResultRecord,
    Failed,
    FunctionCall,
    FunctionDef,
    GenerationAborted,
    Input,
    InputRejected,
    JournalRecord,
    LlmRequest,
    LlmResponse,
    Manifest,
    ManifestDiff,
    ModelEvent,
    ModelGenerationAborted,
    ModelTextDelta,
    NoOp,
    Outcome,
    Parked,
    Pending,
    PendingHostCall,
    Principal,
    ReplayDiverged,
    ResumeDelay,
    RuntimeUpdate,
    SandboxResult,
    SessionBusy,
    SessionCreated,
    SkillSpec,
    StepCompleted,
    StepPending,
    StepStarted,
    StepUnconfirmed,
    TextDelta,
    ToolCall,
    ToolCompletedEvent,
    ToolDef,
    ToolParked,
    ToolParkedEvent,
    ToolPolicy,
    ToolSpec,
    ToolStartedEvent,
    TurnDone,
    TurnDoneEvent,
    TurnDoneRecord,
    TurnFailed,
    TurnFailedEvent,
    TurnFailedRecord,
    TurnParked,
    TurnParkedEvent,
    TurnParkedRecord,
    TurnPaused,
    Unconfirmed,
    Usage,
    UserMessage,
    UserMessageRecord,
    WaitLimitExceeded,
    WakeConsumed,
    format_timestamp,
    parse_chat_message,
    parse_chat_request,
    parse_chat_response,
    parse_input,
    parse_manifest,
    parse_model_event,
    parse_outcome,
    parse_record,
    parse_sandbox_result,
    parse_stream_event,
)

PRINCIPAL = Principal(tenant_id="tenant-1", actor_id="user-1", scopes=["sap:approve"])
MANIFEST = Manifest(
    tools=[
        ToolSpec(
            name="sap.change_order",
            description="Change an order",
            input_schema={"type": "object"},
            policy=ToolPolicy(replay="unsafe", approval="required", required_scope="sap:approve"),
            verify_with="sap.get_order_status",
            reconcile_note="Check status before retrying.",
        ),
        ToolSpec(name="sap.get_order", policy=ToolPolicy(replay="safe")),
    ],
    skills=[SkillSpec(name="sap_order_change", description="SOP", content="# steps")],
)
ARTIFACT = ArtifactRef(
    artifact_id="art-1", mime_type="application/json", size_bytes=1234, sha256="a" * 64
)
TOOL_CALL = ToolCall(
    id="call_llm_1",
    function=FunctionCall(name="execute", arguments='{"code": "print(1)"}'),
)
USAGE = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15, cost=0.002)

INPUT_SAMPLES: list[Input] = [
    UserMessage(principal=PRINCIPAL, text="hello", attachments=[ARTIFACT]),
    ApprovalDecision(call_id="call-1", approved=True, approver=PRINCIPAL, reason="looks good"),
    ResumeDelay(wake_id="wake-delay-1"),
    Cancel(principal=PRINCIPAL, reason="user pressed stop"),
]

OUTCOME_SAMPLES: list[Outcome] = [
    InputRejected(code="forbidden", error="approver lacks required scope", session_id="s1"),
    TurnDone(session_id="s-1", stop_reason="assistant"),
    TurnParked(
        reason="approval",
        wake_id="wake-1",
        wake_at="2026-12-23T01:00:00Z",
        call_id="call-1",
        session_id="s-1",
    ),
    TurnParked(reason="delay", wake_id="wake-2", wake_at="2026-12-23T00:05:00Z"),
    TurnParked(reason="deadline", wake_id="wake-3"),
    TurnFailed(error="boom", code="internal", session_id="s-1"),
    SessionBusy(session_id="s-1", reason="lease held"),
    NoOp(session_id="s-1", reason="stale_wake"),
]

REHYDRATION_RECORD_SAMPLES: list[JournalRecord] = [
    SessionCreated(
        session_id="s-1",
        manifest=MANIFEST,
        system_prompt="You are a helpful agent.",
        principal=PRINCIPAL,
        model="mock/model",
        agent_id="sap-agent",
        offset=0,
        ts="2026-12-23T00:00:00Z",
    ),
    UserMessageRecord(
        principal=PRINCIPAL,
        text="change order 1",
        attachments=[ARTIFACT],
        offset=1,
        ts="2026-12-23T00:00:01Z",
        run_id="run-1",
    ),
    RuntimeUpdate(
        diff=ManifestDiff(
            added_tools=["sap.get_order"],
            removed_tools=["old.tool"],
            changed_tools=["sap.change_order"],
            added_skills=["sap_order_change"],
            removed_skills=["old_skill"],
            changed_skills=["sap_order_change"],
        ),
        announced_manifest=MANIFEST,
        rendered_text="<runtime-update>added sap.get_order</runtime-update>",
        offset=2,
    ),
    LlmRequest(
        generation_id="gen-1",
        request={"model": "mock/model"},
        message_count=1,
        messages_sha256="0" * 64,
        turn=0,
        attempt=1,
        run_id="run-1",
    ),
    LlmResponse(
        generation_id="gen-1",
        response={"id": "resp-1", "choices": []},
        usage=USAGE,
        cost_usd=0.002,
        model="mock/model",
        finish_reason="tool_calls",
    ),
    AssistantMessage(generation_id="gen-1", text="calling execute", tool_calls=[TOOL_CALL]),
    StepStarted(step_key="run-1.t0.c0", tool="sap.get_order", args_hash="f" * 64, attempt=1),
    StepCompleted(step_key="run-1.t0.c0", result={"status": "ok", "order_id": "1"}),
    StepCompleted(step_key="run-1.t0.c1", artifact=ARTIFACT),
    StepPending(
        step_key="run-1.t0.c2",
        tool="sap.change_order",
        wake_at="2026-12-23T00:05:00Z",
        note="waiting for SAP update task",
        attempt=1,
    ),
    StepUnconfirmed(
        step_key="run-1.t0.c3",
        tool="sap.change_order",
        args_hash="e" * 64,
        unconfirmed=Unconfirmed(
            correlation_id="run-1.t0.c3",
            verify_with="sap.get_order_status",
            reconcile_note="Check order status before retrying.",
        ),
        reason="timeout",
    ),
    ToolParked(
        call_id="call-1",
        step_key="run-1.t0.c0",
        tool="sap.change_order",
        args={"order_id": "1", "qty": 5},
        state_blob="AAEC",
        expires_at="2026-12-23T01:00:00Z",
        required_scope="sap:approve",
        wake_id="wake-1",
    ),
    ApprovalDecided(
        call_id="call-1",
        decision="approved",
        decided_at="2026-12-23T00:10:00Z",
        approver=PRINCIPAL,
        reason="ok",
    ),
    ApprovalDecided(
        call_id="call-2",
        decision="rejected",
        decided_at="2026-12-23T00:20:00Z",
        reason="expired",
    ),
    ApprovalSuperseded(call_id="call-1", reason="user_message"),
    TurnParkedRecord(
        reason="approval", wake_id="wake-1", wake_at="2026-12-23T01:00:00Z", call_id="call-1"
    ),
    TurnParkedRecord(reason="delay", wake_id="wake-2", wake_at="2026-12-23T00:05:00Z"),
    TurnPaused(wake_id="wake-d", deadline_at="2026-12-23T00:00:00Z"),
    WakeConsumed(wake_id="wake-2", reason="delay"),
    TurnDoneRecord(stop_reason="cancelled"),
    TurnFailedRecord(error="boom", code="internal"),
    CancelRequested(principal=PRINCIPAL, reason="stop"),
    CompactionRecord(
        compacted_up_to_offset=10,
        summary_messages=[
            ChatMessage(role="system", content="Earlier conversation summary."),
            ChatMessage(role="assistant", content="Order was checked."),
        ],
        manifest_snapshot=MANIFEST,
    ),
    ExecuteResultRecord(
        tool_call_id="call_llm_1",
        content='{"status": "ok"}',
        status="ok",
        artifact=ARTIFACT,
    ),
]

STREAM_SAMPLES: list[ClientStreamEvent] = [
    TextDelta(generation_id="gen-1", delta="Hel"),
    GenerationAborted(generation_id="gen-1", reason="http_502"),
    ToolStartedEvent(step_key="run-1.t0.c0", tool="sap.get_order"),
    ToolCompletedEvent(step_key="run-1.t0.c0", tool="sap.get_order", status="unconfirmed"),
    ToolParkedEvent(
        call_id="call-1",
        step_key="run-1.t0.c0",
        tool="sap.change_order",
        wake_id="wake-1",
        expires_at="2026-12-23T01:00:00Z",
    ),
    ApprovalRequestedEvent(
        call_id="call-1",
        step_key="run-1.t0.c0",
        tool="sap.change_order",
        args={"order_id": "1"},
        required_scope="sap:approve",
        expires_at="2026-12-23T01:00:00Z",
        wake_id="wake-1",
    ),
    TurnDoneEvent(stop_reason="assistant"),
    TurnParkedEvent(reason="delay", wake_id="wake-2", wake_at="2026-12-23T00:05:00Z"),
    TurnFailedEvent(error="boom", code="internal"),
]

MODEL_EVENT_SAMPLES: list[ModelEvent] = [
    ModelTextDelta(text="Hello"),
    ModelGenerationAborted(reason="connection_reset"),
]

SANDBOX_SAMPLES: list[SandboxResult] = [
    Completed(output={"rows": [1, 2]}, stdout="printed", new_state_blob=b"\x00\xffstate"),
    Parked(
        pending_call=PendingHostCall(
            fn="tools.call", args={"name": "sap.get_order", "args": {}}, step_key="run-1.t0.c0"
        ),
        state_blob=b"\x01\x02\x03",
    ),
    Failed(error="NameError: x", stdout="log", state_blob=b""),
]


def _assert_union_round_trip[T: BaseModel](adapter: TypeAdapter[T], sample: T) -> None:
    json_text = adapter.dump_json(sample).decode("utf-8")
    parsed = adapter.validate_json(json_text)
    assert parsed == sample
    assert type(parsed) is type(sample)
    payload = sample.model_dump(mode="json")
    payload["unknown_future_field"] = {"added_in": "v1.1"}
    parsed_tolerant = adapter.validate_python(payload)
    assert parsed_tolerant == sample
    assert not hasattr(parsed_tolerant, "unknown_future_field")


@pytest.mark.parametrize("sample", INPUT_SAMPLES, ids=[s.type for s in INPUT_SAMPLES])
def test_input_round_trip(sample: Input) -> None:
    _assert_union_round_trip(INPUT_ADAPTER, sample)


@pytest.mark.parametrize("sample", OUTCOME_SAMPLES, ids=[s.type for s in OUTCOME_SAMPLES])
def test_outcome_round_trip(sample: Outcome) -> None:
    _assert_union_round_trip(OUTCOME_ADAPTER, sample)


@pytest.mark.parametrize(
    "sample", REHYDRATION_RECORD_SAMPLES, ids=[s.type for s in REHYDRATION_RECORD_SAMPLES]
)
def test_record_round_trip(sample: JournalRecord) -> None:
    _assert_union_round_trip(JOURNAL_RECORD_ADAPTER, sample)


@pytest.mark.parametrize("sample", STREAM_SAMPLES, ids=[s.type for s in STREAM_SAMPLES])
def test_stream_event_round_trip(sample: ClientStreamEvent) -> None:
    _assert_union_round_trip(STREAM_EVENT_ADAPTER, sample)


@pytest.mark.parametrize("sample", MODEL_EVENT_SAMPLES, ids=[s.type for s in MODEL_EVENT_SAMPLES])
def test_model_event_round_trip(sample: ModelEvent) -> None:
    _assert_union_round_trip(MODEL_EVENT_ADAPTER, sample)


@pytest.mark.parametrize("sample", SANDBOX_SAMPLES, ids=[s.type for s in SANDBOX_SAMPLES])
def test_sandbox_result_round_trip(sample: SandboxResult) -> None:
    _assert_union_round_trip(SANDBOX_RESULT_ADAPTER, sample)


def test_every_journal_record_type_is_covered() -> None:
    types_covered = {sample.type for sample in REHYDRATION_RECORD_SAMPLES}
    assert len(types_covered) == 21
    assert types_covered == {
        "session.created",
        "user.message",
        "runtime.update",
        "llm.request",
        "llm.response",
        "assistant.message",
        "step.started",
        "step.completed",
        "step.pending",
        "step.unconfirmed",
        "tool.parked",
        "approval.decided",
        "approval.superseded",
        "turn.parked",
        "turn.paused",
        "wake.consumed",
        "turn.done",
        "turn.failed",
        "cancel.requested",
        "compaction",
        "execute.result",
    }


def test_every_stream_event_type_is_covered() -> None:
    assert {sample.type for sample in STREAM_SAMPLES} == {
        "text.delta",
        "generation.aborted",
        "tool.started",
        "tool.completed",
        "tool.parked",
        "approval.requested",
        "turn.done",
        "turn.parked",
        "turn.failed",
    }


def test_tagged_models_carry_version_1() -> None:
    for sample in [*INPUT_SAMPLES, *OUTCOME_SAMPLES, *STREAM_SAMPLES, *MODEL_EVENT_SAMPLES]:
        assert sample.v == 1
        assert isinstance(sample.type, str)
    for sample in [*REHYDRATION_RECORD_SAMPLES, *SANDBOX_SAMPLES]:
        assert sample.v == 1


def test_unknown_fields_are_ignored_everywhere() -> None:
    payload = {
        "type": "user.message",
        "v": 1,
        "future_top_level": True,
        "text": "hello",
        "principal": {
            "tenant_id": "t",
            "actor_id": "a",
            "scopes": ["x"],
            "future_identity_field": "ignored",
        },
    }
    message = UserMessage.model_validate(payload)
    assert message.principal == Principal(tenant_id="t", actor_id="a", scopes=["x"])
    policy = ToolPolicy.model_validate({"replay": "safe", "future_flag": 1})
    assert policy == ToolPolicy(replay="safe")
    budget = ExecBudget.model_validate({"max_llm_turns": 3, "future_budget": 99})
    assert budget.max_llm_turns == 3


def test_models_are_frozen() -> None:
    message = UserMessage(principal=PRINCIPAL, text="hello")
    with pytest.raises(ValidationError):
        setattr(message, "text", "changed")  # noqa: B010  # frozen model rejects setattr
    with pytest.raises(ValidationError):
        delattr(message, "text")
    record = StepStarted(step_key="k", tool="t", args_hash="h")
    with pytest.raises(ValidationError):
        setattr(record, "attempt", 2)  # noqa: B010  # frozen model rejects setattr
    policy = ToolPolicy()
    with pytest.raises(ValidationError):
        setattr(policy, "replay", "safe")  # noqa: B010  # frozen model rejects setattr


def test_defaults() -> None:
    policy = ToolPolicy()
    assert policy.replay == "unsafe"
    assert policy.approval == "none"
    assert policy.required_scope is None
    budget = ExecBudget()
    assert budget.max_output_bytes == 32768
    assert budget.restart_limit == 3
    assert budget.max_wakeups == 3
    assert budget.max_llm_turns > 0
    assert budget.max_tool_calls_per_turn > 0
    assert budget.max_cost_usd > 0
    assert Pending(wake_at="2026-12-23T00:00:00Z").status == "pending"
    unconfirmed = Unconfirmed(correlation_id="run-1.t0.c0")
    assert unconfirmed.status == "unconfirmed"
    assert unconfirmed.verify_with is None
    assert ReplayDiverged(step_key="k").status == "replay_diverged"
    assert WaitLimitExceeded().status == "wait_limit_exceeded"


def test_sandbox_blob_bytes_round_trip() -> None:
    sample = Completed(output=None, stdout="", new_state_blob=b"\x00\x01\xfe\xff")
    text = SANDBOX_RESULT_ADAPTER.dump_json(sample).decode("utf-8")
    parsed = SANDBOX_RESULT_ADAPTER.validate_json(text)
    assert isinstance(parsed, Completed)
    assert parsed.new_state_blob == b"\x00\x01\xfe\xff"


def test_chat_wire_models_round_trip() -> None:
    request = ChatRequest(
        model="openrouter/mock",
        messages=[
            ChatMessage(role="system", content="You are iris."),
            ChatMessage(role="user", content="hi"),
            ChatMessage(role="assistant", content=None, tool_calls=[TOOL_CALL]),
            ChatMessage(role="tool", tool_call_id="call_llm_1", content='{"output": 1}'),
        ],
        tools=[
            ToolDef(
                function=FunctionDef(
                    name="execute",
                    description="Run Python",
                    parameters={"type": "object", "properties": {"code": {"type": "string"}}},
                )
            )
        ],
        tool_choice="auto",
        temperature=0.0,
        max_tokens=1024,
    )
    parsed_request = parse_chat_request(request.model_dump_json(exclude_none=True))
    assert parsed_request == request
    response = ChatResponse(
        id="resp-1",
        model="openrouter/mock",
        created=1766448000,
        choices=[Choice(index=0, message=ChatMessage(role="assistant", content="done"))],
        usage=USAGE,
    )
    raw = response.model_dump(mode="json")
    raw["provider"] = "MockProvider"
    parsed_response = parse_chat_response(raw)
    assert parsed_response == response
    assert parse_chat_message({"role": "user", "content": "hello", "extra": 1}) == ChatMessage(
        role="user", content="hello"
    )


def test_parse_helpers_accept_json_text_bytes_and_mappings() -> None:
    sample_input = INPUT_SAMPLES[0]
    as_text = INPUT_ADAPTER.dump_json(sample_input).decode("utf-8")
    assert parse_input(as_text) == sample_input
    assert parse_input(as_text.encode("utf-8")) == sample_input
    assert parse_input(sample_input.model_dump(mode="json")) == sample_input
    assert parse_outcome(OUTCOME_SAMPLES[0].model_dump(mode="json")) == OUTCOME_SAMPLES[0]
    assert (
        parse_record(REHYDRATION_RECORD_SAMPLES[0].model_dump_json())
        == (REHYDRATION_RECORD_SAMPLES[0])
    )
    assert parse_stream_event(STREAM_SAMPLES[0]) == STREAM_SAMPLES[0]
    assert parse_model_event(MODEL_EVENT_SAMPLES[0]) == MODEL_EVENT_SAMPLES[0]
    assert parse_sandbox_result(SANDBOX_SAMPLES[0]) == SANDBOX_SAMPLES[0]
    assert parse_manifest(MANIFEST) == MANIFEST
    with pytest.raises(ValidationError):
        parse_input({"type": "not.a.real.input"})
    with pytest.raises(ValidationError):
        parse_record({"type": "user.message", "v": 99, "principal": PRINCIPAL, "text": "x"})


def test_format_timestamp() -> None:
    moment = datetime(2026, 12, 23, 1, 2, 3, tzinfo=UTC)
    assert format_timestamp(moment) == "2026-12-23T01:02:03Z"
    offset = timezone(timedelta(hours=7))
    assert format_timestamp(moment.astimezone(offset)) == "2026-12-23T01:02:03Z"
    with pytest.raises(ValueError, match="timezone-aware"):
        format_timestamp(datetime(2026, 12, 23, 1, 2, 3))  # noqa: DTZ001  # testing naive rejection
