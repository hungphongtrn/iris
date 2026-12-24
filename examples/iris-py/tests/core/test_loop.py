"""drive() state machine tests: turns, budgets, retries and basic tool calls."""

from iris.adapters.memory import chat_response, execute_call
from iris.core.errors import ModelCallError
from iris.core.types import (
    ExecBudget,
    ExecuteResultRecord,
    LlmRequest,
    NoOp,
    Principal,
    ResumeDelay,
    SessionCreated,
    StepStarted,
    TurnDone,
    TurnFailed,
    TurnParked,
    Usage,
    UserMessage,
)
from tests.support import DEFAULT_PRINCIPAL, make_harness


def user(text: str = "go") -> UserMessage:
    """A user message from the default principal."""
    return UserMessage(principal=DEFAULT_PRINCIPAL, text=text)


def echo(args: dict[str, object], _ctx: object) -> object:
    """Echo tool handler."""
    return {"echo": args}


def test_end_to_end_tool_call_and_final_answer() -> None:
    harness = make_harness(
        [
            chat_response(
                tool_calls=[execute_call("c1", 'tools.call {"name": "echo", "args": {"x": 1}}')]
            ),
            chat_response(content="done"),
        ]
    )
    harness.add_tool("echo", echo, replay="safe")
    outcome = harness.drive("s1", user())
    assert isinstance(outcome, TurnDone)
    assert outcome.stop_reason == "assistant"
    assert harness.call_counts == {"echo": 1}
    types = harness.record_types("s1")
    assert types.index("step.started") < types.index("step.completed")
    assert types.index("step.completed") < types.index("execute.result")
    results = harness.records_of("s1", ExecuteResultRecord)
    assert results[0].status == "ok"
    assert harness.stream_types("s1") == [
        "turn.started",
        "tool.started",
        "tool.completed",
        "text.delta",
        "turn.done",
    ]


def test_non_user_input_on_empty_session_is_noop() -> None:
    harness = make_harness()
    outcome = harness.drive("s1", ResumeDelay(wake_id="w1"))
    assert isinstance(outcome, NoOp)
    assert outcome.reason == "unknown_session"
    assert harness.records("s1") == []


def test_unknown_tool_returns_error_without_step_records() -> None:
    harness = make_harness(
        [
            chat_response(
                tool_calls=[execute_call("c1", 'tools.call {"name": "ghost", "args": {}}')]
            ),
            chat_response(content="done"),
        ]
    )
    outcome = harness.drive("s1", user())
    assert isinstance(outcome, TurnDone)
    assert harness.records_of("s1", StepStarted) == []
    result = harness.records_of("s1", ExecuteResultRecord)[0]
    assert '"unknown_tool"' in result.content


def test_invalid_execute_arguments() -> None:
    harness = make_harness(
        [
            chat_response(tool_calls=[execute_call("c1", "x", arguments="not json")]),
            chat_response(content="done"),
        ]
    )
    outcome = harness.drive("s1", user())
    assert isinstance(outcome, TurnDone)
    result = harness.records_of("s1", ExecuteResultRecord)[0]
    assert '"invalid_arguments"' in result.content
    assert result.status == "error"


def test_model_error_retries_with_generation_aborted() -> None:
    harness = make_harness(
        [ModelCallError("transient", retryable=True), chat_response(content="done")]
    )
    outcome = harness.drive("s1", user())
    assert isinstance(outcome, TurnDone)
    requests = harness.records_of("s1", LlmRequest)
    assert [r.attempt for r in requests] == [1, 2]
    assert harness.stream_types("s1") == [
        "turn.started",
        "generation.aborted",
        "text.delta",
        "turn.done",
    ]


def test_model_error_terminal_fails_turn() -> None:
    harness = make_harness([ModelCallError("fatal", retryable=False)])
    outcome = harness.drive("s1", user())
    assert isinstance(outcome, TurnFailed)
    assert outcome.code == "llm_error"
    assert harness.record_types("s1")[-1] == "turn.failed"
    assert harness.stream_types("s1") == ["turn.started", "generation.aborted", "turn.failed"]


def test_llm_restart_limit_terminates_retries() -> None:
    harness = make_harness(
        [ModelCallError("boom", retryable=True), ModelCallError("boom", retryable=True)],
        budget=ExecBudget(restart_limit=2),
    )
    outcome = harness.drive("s1", user())
    assert isinstance(outcome, TurnFailed)
    assert outcome.code == "llm_error"


def test_budget_max_llm_turns() -> None:
    harness = make_harness(
        [
            chat_response(
                tool_calls=[execute_call("c1", 'tools.call {"name": "echo", "args": {}}')]
            ),
            chat_response(content="never used"),
        ],
        budget=ExecBudget(max_llm_turns=1),
    )
    harness.add_tool("echo", echo)
    outcome = harness.drive("s1", user())
    assert isinstance(outcome, TurnDone)
    assert outcome.stop_reason == "budget_exhausted"


def test_budget_max_cost() -> None:
    harness = make_harness(
        [
            chat_response(
                tool_calls=[execute_call("c1", 'tools.call {"name": "echo", "args": {}}')],
                usage=Usage(total_tokens=10, cost=0.5),
            ),
            chat_response(content="never used"),
        ],
        budget=ExecBudget(max_cost_usd=0.1),
    )
    harness.add_tool("echo", echo)
    outcome = harness.drive("s1", user())
    assert isinstance(outcome, TurnDone)
    assert outcome.stop_reason == "budget_exhausted"


def test_deadline_pauses_then_resumes() -> None:
    harness = make_harness([chat_response(content="done")])
    harness.deadline_at = harness.clock.now()
    paused = harness.drive("s1", user())
    assert isinstance(paused, TurnParked)
    assert paused.reason == "deadline"
    assert paused.wake_at is None
    assert harness.record_types("s1")[-1] == "turn.paused"
    harness.deadline_at = None
    resumed = harness.drive("s1", ResumeDelay(wake_id=paused.wake_id))
    assert isinstance(resumed, TurnDone)
    assert "wake.consumed" in harness.record_types("s1")


def test_sandbox_failure_becomes_error_result() -> None:
    harness = make_harness(
        [
            chat_response(tool_calls=[execute_call("c1", "raise kaboom")]),
            chat_response(content="done"),
        ]
    )
    outcome = harness.drive("s1", user())
    assert isinstance(outcome, TurnDone)
    result = harness.records_of("s1", ExecuteResultRecord)[0]
    assert result.status == "error"
    assert "kaboom" in result.content


def test_principal_is_journaled_not_streamed() -> None:
    harness = make_harness([chat_response(content="done")])
    harness.drive("s1", user())
    created = harness.records_of("s1", SessionCreated)[0]
    assert created.principal == DEFAULT_PRINCIPAL
    stream_text = "".join(str(event.model_dump()) for event in harness.stream("s1"))
    assert "tenant-1" not in stream_text
    assert Principal(tenant_id="tenant-1", actor_id="user-1", scopes=["sap:approve"])
