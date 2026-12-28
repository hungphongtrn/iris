"""A system prompt changed between runs is taken up by the next message that starts one."""

from typing import override

import pytest

from bench.invariants import check_session
from iris.adapters.memory import InMemoryJournal, MockModelClient, chat_response, execute_call
from iris.core.canonical import sha256_hex
from iris.core.loop import TokenThresholdPolicy
from iris.core.projection import project_to_messages, reconstruct_request_messages
from iris.core.protocols import LeaseToken, ModelResult
from iris.core.types import (
    AppendResult,
    ApprovalDecision,
    ChatMessage,
    ChatRequest,
    ClientStreamEvent,
    CompactionRecord,
    JournalRecord,
    LlmRequest,
    Pending,
    ResumeDelay,
    RuntimeUpdate,
    SessionCreated,
    TurnDone,
    TurnParked,
    UserMessage,
)
from tests.support import DEFAULT_PRINCIPAL, Harness, SimulatedCrashError, Step, make_harness


class RecordingJournal(InMemoryJournal):
    """Journal that keeps each append's record types, and can die right after one."""

    die_after: str | None = None
    appends: list[list[str]]

    @override
    def append(
        self,
        session_id: str,
        expected_offset: int,
        lease_token: LeaseToken,
        idempotency_key: str,
        records: list[JournalRecord],
        stream_events: list[ClientStreamEvent] | None = None,
    ) -> AppendResult:
        result = super().append(
            session_id, expected_offset, lease_token, idempotency_key, records, stream_events
        )
        types = [str(record.type) for record in records]
        self.appends.append(types)
        if self.die_after in types:
            self.die_after = None
            raise SimulatedCrashError
        return result


class DyingModel(MockModelClient):
    """Model client that kills the worker on the request numbered `die_on`."""

    die_on = 0
    seen = 0

    @override
    def complete(self, request: ChatRequest) -> ModelResult:
        self.seen += 1
        if self.seen == self.die_on:
            raise SimulatedCrashError
        return super().complete(request)


class _Summarizer:
    def summarize(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        del messages
        return [ChatMessage(role="assistant", content="(summary)")]


def _harness(*contents: str, model: MockModelClient | None = None) -> Harness:
    steps: list[Step] = [chat_response(content=content) for content in contents]
    harness = make_harness(steps, model=model)
    harness.system_prompt = "v1"
    return harness


def message(text: str, message_id: str | None = None) -> UserMessage:
    """A user message from the default principal."""
    return UserMessage(principal=DEFAULT_PRINCIPAL, text=text, message_id=message_id)


def _system(harness: Harness) -> str | None:
    return harness.model.requests[-1].messages[0].content


def _users(harness: Harness) -> list[str | None]:
    return [m.content for m in harness.model.requests[-1].messages if m.role == "user"]


def _updates(harness: Harness, session: str = "s1") -> list[RuntimeUpdate]:
    return harness.records_of(session, RuntimeUpdate)


def _assert_requests_rebuild(harness: Harness, session: str = "s1") -> None:
    records = harness.records(session)
    seed = harness.records_of(session, SessionCreated)[0].system_prompt
    requests = harness.records_of(session, LlmRequest)
    for request in requests:
        sent = reconstruct_request_messages(records, request, system_prompt=seed)
        digest = sha256_hex([m.model_dump(mode="json", exclude_none=True) for m in sent])
        assert (len(sent), digest) == (request.message_count, request.messages_sha256)
    assert check_session(harness.journal, session) == []


def test_a_changed_prompt_is_recorded_with_the_message_that_starts_the_next_run() -> None:
    harness = _harness("a", "b", "c")
    journal = RecordingJournal(clock=harness.clock.now)
    journal.appends = []
    harness.journal = journal
    harness.drive("s1", message("one"))
    harness.system_prompt = "v2"
    harness.drive("s1", message("two"))
    assert _system(harness) == "v2"
    assert _users(harness) == ["one", "two"]
    assert ["user.message", "runtime.update"] in journal.appends
    harness.drive("s1", message("three"))
    assert _system(harness) == "v2"
    assert _users(harness) == ["one", "two", "three"]
    [update] = _updates(harness)
    assert (update.system_prompt, update.rendered_text) == ("v2", "")
    assert all("system_prompt" not in event.model_dump_json() for event in harness.stream("s1"))
    _assert_requests_rebuild(harness)


def test_the_prompt_and_a_manifest_change_share_one_record() -> None:
    harness = _harness("a", "b")
    harness.drive("s1", message("one"))
    harness.system_prompt = "v2"
    harness.add_tool("fresh", lambda _args, _ctx: {})
    harness.drive("s1", message("two"))
    assert _system(harness) == "v2"
    [update] = _updates(harness)
    assert update.system_prompt == "v2"
    assert update.diff.added_tools == ["fresh"]
    assert _users(harness) == ["one", "two", update.rendered_text]
    _assert_requests_rebuild(harness)


def _parking_harness(*, approval: bool) -> Harness:
    steps: list[Step] = [
        chat_response(tool_calls=[execute_call("c1", 'tools.call {"name": "act", "args": {}}')]),
        chat_response(content="done"),
        chat_response(content="again"),
    ]
    harness = make_harness(steps)
    harness.system_prompt = "v1"
    if approval:
        harness.add_tool("act", lambda _args, _ctx: {}, approval="required")
    else:
        harness.add_tool("act", lambda _args, _ctx: Pending(wake_at="2026-12-23T00:05:00Z"))
    return harness


@pytest.mark.parametrize("approval", [True, False], ids=["approval", "wake"])
def test_a_parked_run_keeps_its_prompt_and_the_next_message_takes_the_new_one(
    approval: bool,  # noqa: FBT001  # pytest passes parameters by position
) -> None:
    harness = _parking_harness(approval=approval)
    parked = harness.drive("s1", message("one"))
    assert isinstance(parked, TurnParked)
    harness.system_prompt = "v2"
    if approval:
        assert parked.call_id is not None
        resume = ApprovalDecision(call_id=parked.call_id, approved=True, approver=DEFAULT_PRINCIPAL)
    else:
        harness.advance(600)
        resume = ResumeDelay(wake_id=parked.wake_id)
    harness.drive("s1", resume)
    assert _system(harness) == "v1"
    assert _updates(harness) == []
    assert isinstance(harness.drive("s1", message("two")), TurnDone)
    assert _system(harness) == "v2"
    _assert_requests_rebuild(harness)


def test_a_redelivered_message_resumes_its_run_with_the_prompt_it_started_with() -> None:
    model = DyingModel([chat_response(content="a"), chat_response(content="b")])
    model.die_on = 1
    harness = _harness(model=model)
    with pytest.raises(SimulatedCrashError):
        harness.drive("s1", message("one", "m1"))
    harness.system_prompt = "v2"
    harness.drive("s1", message("one", "m1"))
    assert _system(harness) == "v1"
    assert _updates(harness) == []
    harness.drive("s1", message("two"))
    assert _system(harness) == "v2"


def test_a_superseding_message_takes_the_new_prompt() -> None:
    harness = _parking_harness(approval=True)
    harness.drive("s1", message("one"))
    harness.system_prompt = "v2"
    harness.drive("s1", message("never mind"))
    assert _system(harness) == "v2"
    assert [update.system_prompt for update in _updates(harness)] == ["v2"]
    _assert_requests_rebuild(harness)


def test_the_prompt_survives_compaction() -> None:
    harness = _harness("a", "b", "c", "d")
    harness.compaction_policy = TokenThresholdPolicy(threshold=1)
    harness.summarizer = _Summarizer()
    harness.drive("s1", message("one"))
    harness.system_prompt = "v2"
    harness.drive("s1", message("two"))
    assert _system(harness) == "v2"
    harness.drive("s1", message("three"))
    assert _system(harness) == "v2"
    harness.compaction_policy = None
    harness.drive("s1", message("four"))
    assert _system(harness) == "v2"
    anchors = [anchor.system_prompt for anchor in harness.records_of("s1", CompactionRecord)]
    assert anchors[0] == "v1"
    assert set(anchors[1:]) == {"v2"}
    assert len(_updates(harness)) == 1
    _assert_requests_rebuild(harness)


@pytest.mark.parametrize("deployed", ["v1", "v3"])
def test_a_fork_reads_the_prompt_from_the_records_it_sees(deployed: str) -> None:
    harness = _harness("a", "b", "c", "d")
    harness.drive("s1", message("one"))
    before = harness.journal.read("s1").tail_offset
    harness.system_prompt = "v2"
    harness.drive("s1", message("two"))
    harness.journal.fork("s1", before, "early")
    harness.journal.fork("s1", harness.journal.read("s1").tail_offset, "late")
    harness.system_prompt = deployed
    assert project_to_messages(harness.records("early"), system_prompt="v1")[0].content == "v1"
    harness.drive("early", message("on"))
    assert _system(harness) == deployed
    assert [u.system_prompt for u in _updates(harness, "early")] == (
        [] if deployed == "v1" else ["v3"]
    )
    harness.drive("late", message("on"))
    assert _system(harness) == deployed
    assert [u.system_prompt for u in _updates(harness, "late")] == ["v2", deployed]


def test_a_crash_right_after_the_record_keeps_the_prompt_and_appends_nothing_twice() -> None:
    harness = _harness("a", "b")
    journal = RecordingJournal(clock=harness.clock.now)
    journal.appends = []
    harness.journal = journal
    harness.drive("s1", message("one", "m1"))
    harness.system_prompt = "v2"
    journal.die_after = "runtime.update"
    with pytest.raises(SimulatedCrashError):
        harness.drive("s1", message("two", "m2"))
    harness.system_prompt = "v3"
    assert isinstance(harness.drive("s1", message("two", "m2")), TurnDone)
    assert _system(harness) == "v2"
    assert _users(harness) == ["one", "two"]
    assert [update.system_prompt for update in _updates(harness)] == ["v2"]
    _assert_requests_rebuild(harness)


def test_a_host_that_names_no_prompt_changes_nothing() -> None:
    harness = _harness("a", "b", "c")
    harness.drive("s1", message("one"))
    harness.system_prompt = None
    harness.drive("s1", message("two"))
    assert _system(harness) == "v1"
    assert _updates(harness) == []
    harness.drive("new", message("hello"))
    assert harness.records_of("new", SessionCreated)[0].system_prompt == ""


def test_an_empty_prompt_is_a_prompt() -> None:
    harness = _harness("a", "b")
    harness.drive("s1", message("one"))
    harness.system_prompt = ""
    harness.drive("s1", message("two"))
    assert _system(harness) == "(empty)"
    assert [update.system_prompt for update in _updates(harness)] == [""]
    _assert_requests_rebuild(harness)


def test_a_change_back_is_a_change() -> None:
    harness = _harness("a", "b", "c")
    for prompt in ["v1", "v2", "v1"]:
        harness.system_prompt = prompt
        harness.drive("s1", message(prompt))
        assert _system(harness) == prompt
    assert [update.system_prompt for update in _updates(harness)] == ["v2", "v1"]
    _assert_requests_rebuild(harness)


def test_the_frozen_setting_keeps_the_prompt_of_the_session() -> None:
    harness = _harness("a", "b")
    harness.frozen_system_prompt = True
    harness.drive("s1", message("one"))
    harness.system_prompt = "v2"
    harness.drive("s1", message("two"))
    assert _system(harness) == "v1"
    assert _updates(harness) == []
