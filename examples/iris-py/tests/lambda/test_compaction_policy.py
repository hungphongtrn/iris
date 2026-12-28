"""The Lambda host compacts between runs, and its summaries keep what matters."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from lambda_helpers import drive, make_memory_runtime, user_input

from iris.adapters.lambda_.runtime import build_runtime
from iris.adapters.lambda_.summarizer import DeterministicSummarizer, ModelSummarizer
from iris.adapters.memory import MockModelClient, chat_response
from iris.core.types import (
    AssistantMessage,
    ChatMessage,
    ExecuteResultRecord,
    FunctionCall,
    Principal,
    ToolCall,
    UserMessageRecord,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from iris.adapters.lambda_.runtime import Runtime
    from iris.core.protocols import ModelResult, Summarizer
    from iris.core.types import ChatRequest, JournalRecord

_HEADER = "Summary of the earlier conversation:\n"
_PRINCIPAL = Principal(tenant_id="acme", scopes=[], actor_id="a")
_ALWAYS = {"IRIS_COMPACT_TOKEN_THRESHOLD": "1"}


def _env(tmp_path: Path, **knobs: str) -> dict[str, str]:
    return {
        "IRIS_PG_DSN": "postgresql://iris:iris@127.0.0.1:1/iris",
        "IRIS_MODEL_MODE": "mock",
        "IRIS_ARTIFACT_DIR": str(tmp_path / "artifacts"),
        **knobs,
    }


def _host(tmp_path: Path, model: MockModelClient, **knobs: str) -> Runtime:
    """An in-memory runtime with the compaction the host builds from its environment."""
    built = build_runtime(_env(tmp_path, **knobs))
    built.close()
    return replace(
        make_memory_runtime(model=model),
        compaction_policy=built.compaction_policy,
        summarizer=built.summarizer,
    )


def test_the_first_request_of_a_session_keeps_the_instruction(tmp_path: Path) -> None:
    model = MockModelClient([chat_response(content="done")])
    runtime = _host(tmp_path, model, **_ALWAYS)
    instruction = "check every order " * 1000 + "and end with the total"
    assert drive(runtime, "s", user_input(instruction))["ok"] is True
    messages = model.requests[0].messages
    assert [message.role for message in messages] == ["system", "user"]
    assert messages[-1].content == instruction


def test_a_new_run_compacts_and_keeps_the_new_words_as_a_user_message(tmp_path: Path) -> None:
    model = MockModelClient([chat_response(content="first"), chat_response(content="second")])
    runtime = _host(tmp_path, model, **_ALWAYS)
    for text in ("turn one", "turn two"):
        assert drive(runtime, "s", user_input(text))["ok"] is True
    messages = model.requests[1].messages
    assert [message.role for message in messages] == ["system", "system", "user"]
    assert messages[-1].content == "turn two"
    assert "first" in (messages[1].content or "")


def test_the_default_threshold_leaves_the_prompt_cache_alone(tmp_path: Path) -> None:
    runtime = build_runtime(_env(tmp_path))
    runtime.close()
    assert runtime.compaction_policy is not None
    history = [
        ChatMessage(role="user", content="x" * 40_000),
        ChatMessage(role="assistant", content="ok"),
        ChatMessage(role="user", content="go on"),
    ]
    records: list[JournalRecord] = [UserMessageRecord(principal=_PRINCIPAL, text="go on")]
    assert not runtime.compaction_policy.should_compact(records, history)


@pytest.mark.parametrize("last", ["tool result", "runtime update"])
def test_nothing_is_compacted_in_the_middle_of_a_run(tmp_path: Path, last: str) -> None:
    runtime = build_runtime(_env(tmp_path, **_ALWAYS))
    runtime.close()
    assert runtime.compaction_policy is not None
    records: list[JournalRecord] = [
        UserMessageRecord(principal=_PRINCIPAL, text="go"),
        AssistantMessage(generation_id="g", tool_calls=[_call("c1")]),
        ExecuteResultRecord(tool_call_id="c1", status="ok", content="changed"),
    ]
    messages = [
        ChatMessage(role="user", content="go"),
        ChatMessage(role="assistant", tool_calls=[_call("c1")]),
        ChatMessage(role="tool", tool_call_id="c1", content="changed"),
    ]
    if last == "runtime update":
        # A changed tool list is announced as a user message.
        messages.append(ChatMessage(role="user", content="tools changed"))
    assert not runtime.compaction_policy.should_compact(records, messages)


def _call(call_id: str, arguments: str = '{"code": "x"}') -> ToolCall:
    return ToolCall(id=call_id, function=FunctionCall(name="execute", arguments=arguments))


class _Recorder:
    """Answers every summary request with `reply`."""

    def __init__(self, reply: str = "ok") -> None:
        self.reply = reply
        self.transcripts: list[str] = []

    def complete(self, request: ChatRequest) -> ModelResult:
        self.transcripts.append(request.messages[-1].content or "")
        return MockModelClient([chat_response(content=self.reply)]).complete(request)


def _by_model(messages: list[ChatMessage], max_chars: int) -> tuple[str, list[ChatMessage]]:
    """What the model is asked to summarize, and the messages it becomes."""
    recorder = _Recorder()
    summarizer = ModelSummarizer(model=recorder, model_id="mock/model", max_chars=max_chars)
    summary = summarizer.summarize(messages)
    return recorder.transcripts[0], summary


def _by_rule(messages: list[ChatMessage], max_chars: int) -> tuple[str, list[ChatMessage]]:
    """The model-free summary, which is its own transcript."""
    summarizer: Summarizer = DeterministicSummarizer(max_chars=max_chars)
    summary = summarizer.summarize(messages)
    return summary[0].content or "", summary


both = pytest.mark.parametrize("summarize", [_by_model, _by_rule], ids=["model", "rule"])


@both
def test_tool_calls_and_their_results_reach_the_summary(
    summarize: Callable[[list[ChatMessage], int], tuple[str, list[ChatMessage]]],
) -> None:
    transcript, _ = summarize(
        [
            ChatMessage(role="user", content="change it"),
            ChatMessage(role="assistant", tool_calls=[_call("c1", '{"code": "set(4711)"}')]),
            ChatMessage(role="tool", tool_call_id="c1", content="quantity is now 20"),
        ],
        4000,
    )
    assert 'execute({"code": "set(4711)"})' in transcript
    assert "quantity is now 20" in transcript


@both
def test_a_long_history_loses_its_oldest_lines_and_says_so(
    summarize: Callable[[list[ChatMessage], int], tuple[str, list[ChatMessage]]],
) -> None:
    history = [
        ChatMessage(role="assistant", content=f"step-{number:03d} " + "x" * 300)
        for number in range(100)
    ]
    transcript, _ = summarize(history, 2000)
    assert "step-099" in transcript
    assert "step-000" not in transcript
    assert "left out" in transcript


@both
def test_an_earlier_summary_is_kept_whole_and_the_system_prompt_left_out(
    summarize: Callable[[list[ChatMessage], int], tuple[str, list[ChatMessage]]],
) -> None:
    transcript, _ = summarize(
        [
            ChatMessage(role="system", content="SYSTEM-PROMPT-TEXT"),
            ChatMessage(role="system", content=_HEADER + "a fact. " * 150 + "LAST-FACT"),
            ChatMessage(role="assistant", content="noted"),
        ],
        4000,
    )
    assert "LAST-FACT" in transcript
    assert "noted" in transcript
    assert "SYSTEM-PROMPT-TEXT" not in transcript


@both
def test_an_earlier_summary_over_half_of_the_room_is_cut_not_dropped(
    summarize: Callable[[list[ChatMessage], int], tuple[str, list[ChatMessage]]],
) -> None:
    earlier = "FIRST-FACT\n" + "a fact. " * 2000 + "LAST-FACT"
    transcript, _ = summarize(
        [
            ChatMessage(role="system", content=_HEADER + earlier),
            *[ChatMessage(role="assistant", content="y" * 1000) for _ in range(20)],
            ChatMessage(role="assistant", content="noted"),
        ],
        4000,
    )
    assert "FIRST-FACT" in transcript
    assert "...[truncated]" in transcript
    assert "LAST-FACT" in transcript
    assert "noted" in transcript


@both
def test_unanswered_words_stay_user_messages(
    summarize: Callable[[list[ChatMessage], int], tuple[str, list[ChatMessage]]],
) -> None:
    waiting = [
        ChatMessage(role="user", content="now ship it " + "please " * 200),
        ChatMessage(role="user", content="and tell me"),
    ]
    _, summary = summarize([ChatMessage(role="assistant", content="ready"), *waiting], 4000)
    assert summary[0].role == "system"
    assert summary[1:] == waiting


def test_a_long_model_summary_is_not_cut_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = _Recorder("fact " * 2000 + "LAST-FACT")
    monkeypatch.setattr("iris.adapters.lambda_.runtime._build_model", lambda *_: recorder)
    runtime = build_runtime(_env(tmp_path, IRIS_MODEL_MODE="live"))
    runtime.close()
    summarizer = runtime.summarizer
    assert isinstance(summarizer, ModelSummarizer)
    summary = summarizer.summarize([ChatMessage(role="assistant", content="ready")])
    assert (summary[0].content or "").endswith("LAST-FACT")
