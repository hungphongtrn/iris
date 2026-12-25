"""Unit tests for the in-memory adapters (no network, no Monty)."""

from datetime import UTC, datetime

import pytest

from iris.adapters.memory import (
    FakeSandbox,
    FixedClock,
    InMemoryArtifactStore,
    InMemoryJournal,
    InMemoryScheduler,
    InMemoryStreamSink,
    InMemoryToolRegistry,
    MockModelClient,
    SeqIdGen,
    SnapshotFakeSandbox,
    chat_response,
    execute_call,
)
from iris.core.errors import (
    AbortPassError,
    ArtifactNotFoundError,
    ModelCallError,
    ParkExecutionError,
    StreamPositionGoneError,
)
from iris.core.protocols import ModelResult
from iris.core.types import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    Completed,
    Failed,
    Parked,
    PendingHostCall,
    SandboxContext,
    SkillSpec,
    TextDelta,
    ToolCall,
    ToolPolicy,
    ToolSpec,
)


def test_fixed_clock_and_seq_ids() -> None:
    clock = FixedClock(datetime(2026, 1, 1, tzinfo=UTC))
    assert clock.now().year == 2026
    clock.advance(90)
    assert clock.now().minute == 1
    clock.set(datetime(2027, 5, 5, tzinfo=UTC))
    assert clock.now().year == 2027
    ids = SeqIdGen()
    assert ids.new_id("run") == "run-1"
    assert ids.new_id("run") == "run-2"
    assert ids.new_id("wake") == "wake-1"


def test_artifact_store_is_content_addressed() -> None:
    store = InMemoryArtifactStore()
    first = store.put(b"hello", "text/plain")
    second = store.put(b"hello", "text/plain")
    assert first == second
    assert first.size_bytes == 5
    assert len(first.sha256) == 64
    assert store.get(first.artifact_id) == b"hello"
    assert store.mime_type(first.artifact_id) == "text/plain"
    with pytest.raises(ArtifactNotFoundError):
        store.get("missing")


def test_stream_sink_reads_outbox() -> None:
    journal = InMemoryJournal()
    sink = InMemoryStreamSink(journal)
    token = journal.acquire_lease("s1", 60, datetime.now(UTC))
    journal.append("s1", 0, token, "k", [], [TextDelta(generation_id="g", delta="a")])
    page = sink.read("s1", 0)
    assert [e.type for e in page.events] == ["text.delta"]
    assert page.next_offset == 1
    assert page.up_to_date is True
    assert sink.read("s1", 1).events == []
    with pytest.raises(ValueError, match="non-negative"):
        sink.read("s1", -1)
    journal.delete_stream_events("s1", 5)
    assert journal.stream_length("s1") == 1
    with pytest.raises(StreamPositionGoneError) as gone:
        sink.read("s1", 0)
    assert (gone.value.offset, gone.value.earliest_offset) == (0, 1)


def test_tool_registry_manifest_search_and_skills() -> None:
    registry = InMemoryToolRegistry()
    spec = ToolSpec(
        name="sap.get_order", description="Fetch an order", policy=ToolPolicy(replay="safe")
    )
    registry.add_tool(spec, lambda args, _ctx: args)
    registry.add_skill(SkillSpec(name="guide", description="SOP", content="# steps"))
    assert registry.manifest().tools == [spec]
    assert registry.get_tool("sap.get_order") is spec
    assert registry.get_handler("sap.get_order") is not None
    assert registry.search_tools("FETCH") == [spec]
    assert registry.search_tools("zzz") == []
    assert registry.list_skills()[0].name == "guide"
    skill = registry.get_skill("guide")
    assert skill is not None
    assert skill.content == "# steps"
    registry.remove_tool("sap.get_order")
    assert registry.manifest().tools == []
    assert registry.get_tool("sap.get_order") is None


def test_scheduler_records_wakes() -> None:
    scheduler = InMemoryScheduler()
    scheduler.schedule_wake("s1", "w1", "2026-12-23T00:00:00Z")
    assert scheduler.wakes == [("s1", "w1", "2026-12-23T00:00:00Z")]


def _request() -> ChatRequest:
    return ChatRequest(
        model="mock/model",
        messages=[ChatMessage(role="user", content="hi")],
    )


def test_mock_model_client_scripts_responses_and_records_requests() -> None:
    response = chat_response(content="hello")
    client = MockModelClient([response])
    result = client.complete(_request())
    assert result.response == response
    assert [e.type for e in result.events] == ["model.text_delta"]
    assert len(client.requests) == 1
    with pytest.raises(ModelCallError):
        client.complete(_request())


def test_mock_model_client_supports_errors_callables_and_results() -> None:
    error = ModelCallError("nope", retryable=False)

    def callable_step(request: ChatRequest) -> ChatResponse:
        return chat_response(content=f"echo:{request.model}")

    full = ModelResult(
        raw_request={},
        raw_response={},
        response=chat_response(content="full"),
        events=[],
        cost_usd=0.25,
    )
    client = MockModelClient([error, callable_step, full])
    with pytest.raises(ModelCallError):
        client.complete(_request())
    assert client.complete(_request()).response.choices[0].message.content == "echo:mock/model"
    assert client.complete(_request()).cost_usd == 0.25


def test_mock_model_client_repeat_last_and_aborted_finish() -> None:
    aborted = chat_response(content="partial", finish_reason="aborted")
    client = MockModelClient([aborted], repeat_last=True)
    result = client.complete(_request())
    assert [e.type for e in result.events] == ["model.text_delta", "model.generation_aborted"]
    assert client.complete(_request()).response == aborted


def test_execute_call_helper() -> None:
    call = execute_call("c1", "print(1)")
    assert isinstance(call, ToolCall)
    assert call.function.name == "execute"
    assert '"code"' in call.function.arguments
    explicit = execute_call("c2", "x", arguments="raw")
    assert explicit.function.arguments == "raw"


class _RecordingBridge:
    """Minimal bridge that records calls and can raise control exceptions."""

    def __init__(self, raises: Exception | None = None, raise_on: str | None = None) -> None:
        self.calls: list[tuple[str, dict[str, object]]] = []
        self._raises = raises
        self._raise_on = raise_on

    def call(self, fn_name: str, args: dict[str, object]) -> object:
        self.calls.append((fn_name, args))
        if self._raises is not None and (self._raise_on is None or fn_name == self._raise_on):
            raise self._raises
        return {"fn": fn_name, "args": args}


def test_fake_sandbox_runs_program_and_reports_stdout() -> None:
    sandbox = FakeSandbox()
    assert sandbox.supports_snapshot is False
    bridge = _RecordingBridge()
    code = (
        '# comment\ntools.search {"query": "x"}\nstdout hello\ntools.call {"name": "t", "args": {}}'
    )
    with sandbox.open(SandboxContext(session_id="s1")) as session:
        result = session.execute(code, bridge)
    assert isinstance(result, Completed)
    assert len(result.output) == 2
    assert result.stdout == "hello"
    assert [c[0] for c in bridge.calls] == ["tools.search", "tools.call"]


def test_fake_sandbox_parks_and_propagates_abort() -> None:
    sandbox = FakeSandbox()
    pending = PendingHostCall(fn="tools.call", args={"name": "t", "args": {}}, step_key="r.t0.c0")
    with sandbox.open(SandboxContext(session_id="s1")) as session:
        parked = session.execute(
            'tools.call {"name": "t", "args": {}}', _RecordingBridge(ParkExecutionError(pending))
        )
        with pytest.raises(AbortPassError):
            session.execute(
                'tools.call {"name": "t", "args": {}}',
                _RecordingBridge(AbortPassError("unconfirmed")),
            )
    assert isinstance(parked, Parked)
    assert parked.pending_call == pending
    assert parked.state_blob is None


def test_fake_sandbox_raise_line_fails() -> None:
    sandbox = FakeSandbox()
    with sandbox.open(SandboxContext(session_id="s1")) as session:
        result = session.execute("raise NameError: nope", _RecordingBridge())
    assert isinstance(result, Failed)
    assert result.error == "NameError: nope"


def test_snapshot_fake_sandbox_resumes_at_parked_line() -> None:
    sandbox = SnapshotFakeSandbox()
    assert sandbox.supports_snapshot is True
    pending = PendingHostCall(fn="tools.call", args={"name": "t", "args": {}}, step_key="r.t0.c0")
    code = (
        'tools.search {"query": "a"}\n'
        'tools.call {"name": "t", "args": {}}\n'
        'tools.search {"query": "b"}'
    )
    context = SandboxContext(session_id="s1")
    with sandbox.open(context) as session:
        parked = session.execute(
            code, _RecordingBridge(ParkExecutionError(pending), raise_on="tools.call")
        )
        assert isinstance(parked, Parked)
        assert parked.state_blob == b"1"
        bridge = _RecordingBridge()
        completed = session.execute(code, bridge, parked.state_blob)
    assert isinstance(completed, Completed)
    # only the parked line and the line after it run on resume
    assert [c[0] for c in bridge.calls] == ["tools.call", "tools.search"]
