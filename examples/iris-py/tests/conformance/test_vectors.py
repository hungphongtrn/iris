"""Data-driven conformance vectors from spec/conformance/vectors.json.

Each vector scripts the model, the sandbox program, tool behaviours (including
injected worker crashes) and the sequence of drive() inputs, then asserts the
outcomes, appended record/stream event types and tool call counts. The runner
also enforces two cross-cutting invariants after every step: every projected LLM
request is wire-valid, and no private data leaks into the client stream.
"""

import base64
import json
import math
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, cast, override

import pytest

from iris.adapters.memory import (
    FakeSandbox,
    InMemoryArtifactStore,
    MockModelClient,
    SnapshotFakeSandbox,
    chat_response,
    execute_call,
)
from iris.adapters.memory.model import Step
from iris.adapters.postgres.journal import PgJournal
from iris.core.canonical import sha256_hex
from iris.core.errors import (
    IdempotentReplayError,
    JournalIntegrityError,
    ModelCallError,
    UnsupportedAnchorError,
)
from iris.core.loop import TokenThresholdPolicy
from iris.core.projection import project_to_messages, reconstruct_request_messages
from iris.core.protocols import HostBridge, Journal, ModelResult, ToolContext, ToolHandler
from iris.core.types import (
    AppendResult,
    ApprovalDecision,
    ArtifactRef,
    AssistantMessage,
    Cancel,
    ChatMessage,
    ChatRequest,
    ClientStreamEvent,
    CompactionRecord,
    ExecBudget,
    ExecuteResultRecord,
    FunctionCall,
    Input,
    JournalRead,
    JournalRecord,
    LeaseToken,
    LlmRequest,
    ModelGenerationAborted,
    ModelTextDelta,
    Outcome,
    Pending,
    Principal,
    Rehydration,
    ResumeDelay,
    SandboxContext,
    SandboxResult,
    SessionCreated,
    SkillSpec,
    StepCompleted,
    StepStarted,
    StreamPage,
    ToolCall,
    TurnParked,
    Usage,
    UserMessage,
    UserMessageRecord,
    parse_sandbox_result,
)
from tests.support import DEFAULT_PRINCIPAL, Harness, SimulatedCrashError, crash_once, make_harness

CONFORMANCE_DIR = Path(__file__).resolve().parents[4] / "spec" / "conformance"
VECTORS_PATH = CONFORMANCE_DIR / "vectors.json"
README_PATH = CONFORMANCE_DIR / "README.md"

ERROR_CODES: dict[type[BaseException], str] = {
    SimulatedCrashError: "simulated_crash",
    UnsupportedAnchorError: "unsupported_anchor",
    JournalIntegrityError: "journal_integrity",
}
"""Portable `expect_raise` codes for the exceptions a drive() step may raise."""

VECTOR_KEYS = frozenset(
    {
        "name",
        "description",
        "tools",
        "skills",
        "model",
        "steps",
        "compaction_threshold",
        "budget",
        "deadline_after_s",
        "approval_ttl_s",
        "sandbox",
        "sandbox_result",
        "expect_final_record_types",
        "inline_limit_bytes",
        "max_snapshot_bytes",
        "frozen_system_prompt",
    }
)
STEP_KEYS = frozenset(
    {
        "input",
        "session",
        "fork_to",
        "advance_s",
        "deadline_after_s",
        "clear_deadline",
        "pre_lease",
        "set_system_prompt",
        "stop_compacting",
        "add_tools",
        "remove_tools",
        "sandbox_result",
        "crash_at",
        "crash_after_record",
        "replay_append_of",
        "conflicting_replay_of",
        "tamper_step_key",
        "tamper_anchor_version",
        "save_wake_as",
        "expect_raise",
        "expect_outcome",
        "expect_records",
        "expect_records_contain",
        "expect_no_records",
        "expect_stream",
        "expect_stream_contain",
        "expect_tool_calls",
        "expect_projection",
        "expect_execute_contents",
        "expect_execute_content_fields",
        "expect_execute_statuses",
        "expect_step_keys",
        "expect_step_result",
        "expect_system_prompt",
        "expect_unique_call_ids",
        "expect_artifact_spill",
        "expect_sanitized",
        "expect_record_fields",
        "expect_stream_fields",
        "request_cancel",
    }
)
TOOL_KEYS = frozenset(
    {
        "name",
        "replay",
        "approval",
        "required_scope",
        "verify_with",
        "reconcile_note",
        "description",
        "behaviour",
    }
)
BEHAVIOURS = frozenset(
    {"echo", "constant", "principal", "not_json", "raise", "pending", "artifact", "sequence"}
)
MODEL_KINDS = frozenset({"tool_calls", "text", "error", "aborted", "stream"})
STREAM_INTERRUPTIONS = frozenset({"request_cancel_after", "error_after", "crash_after"})
STREAM_KEYS = STREAM_INTERRUPTIONS | frozenset(
    {"kind", "pieces", "cost", "calls", "content", "message", "retryable"}
)

_current: dict[str, str] = {}
"""The session the running step drives, for behaviours that set its cancel flag."""


def _load_vectors() -> list[dict[str, Any]]:
    raw = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))
    vectors: list[dict[str, Any]] = raw["vectors"]
    return vectors


VECTORS = _load_vectors()
VECTOR_IDS = [str(vector["name"]) for vector in VECTORS]


class _Summarizer:
    """Deterministic summary message (no model call)."""

    def summarize(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        del messages
        return [ChatMessage(role="assistant", content="(summary of earlier turns)")]


def _non_json(value: object) -> object:
    """Replace `{"$nonjson": "nan"}` markers with a value no JSON text can carry."""
    if isinstance(value, dict):
        if set(value) == {"$nonjson"}:
            return math.nan
        return {key: _non_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_non_json(item) for item in value]
    return value


class _ScriptedSandbox(FakeSandbox):
    """Returns the vector's declared sandbox result, whatever the script says."""

    def __init__(self, result: dict[str, Any]) -> None:
        self.result = result

    @override
    def open(self, context: SandboxContext) -> AbstractContextManager[Any]:
        return nullcontext(self)

    def execute(
        self, code: str, bridge: HostBridge, state_blob: bytes | None = None
    ) -> SandboxResult:
        del code, bridge, state_blob
        return parse_sandbox_result(_non_json(self.result))


class _JournalProxy(Journal):
    """Delegates every Journal call to `inner`; subclasses override `append`."""

    def __init__(self, inner: Journal, record_type: str) -> None:
        self.inner = inner
        self.record_type: str | None = record_type

    def _holds(self, records: list[JournalRecord]) -> bool:
        """True once, for the first append holding a record of the armed type."""
        if self.record_type is not None and any(r.type == self.record_type for r in records):
            self.record_type = None
            return True
        return False

    @override
    def request_cancel(self, session_id: str, run_id: str) -> None:
        self.inner.request_cancel(session_id, run_id)

    @override
    def cancel_requested(self, session_id: str, run_id: str) -> bool:
        return self.inner.cancel_requested(session_id, run_id)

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
        return self.inner.append(
            session_id, expected_offset, lease_token, idempotency_key, records, stream_events
        )

    @override
    def read(self, session_id: str, from_offset: int = 0) -> JournalRead:
        return self.inner.read(session_id, from_offset)

    @override
    def acquire_lease(self, session_id: str, ttl_s: float, now: datetime) -> LeaseToken:
        return self.inner.acquire_lease(session_id, ttl_s, now)

    @override
    def release_lease(self, session_id: str, lease_token: LeaseToken) -> None:
        self.inner.release_lease(session_id, lease_token)

    @override
    def fork(self, source_session_id: str, at_offset: int, new_session_id: str) -> None:
        self.inner.fork(source_session_id, at_offset, new_session_id)

    @override
    def read_from_latest_compaction(self, session_id: str) -> Rehydration:
        return self.inner.read_from_latest_compaction(session_id)

    @override
    def read_stream(self, session_id: str, offset: int, limit: int = 100) -> StreamPage:
        return self.inner.read_stream(session_id, offset, limit)


class _CrashAfter(_JournalProxy):
    """The worker dies once, right after committing an append holding `record_type`."""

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
        result = self.inner.append(
            session_id, expected_offset, lease_token, idempotency_key, records, stream_events
        )
        if self._holds(records):
            raise SimulatedCrashError
        return result


class _ReplayAnswer(_JournalProxy):
    """Once, answers an append holding `record_type` as a replay and commits nothing."""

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
        if self._holds(records):
            return AppendResult(next_offset=expected_offset, offsets=[], replayed=True)
        return self.inner.append(
            session_id, expected_offset, lease_token, idempotency_key, records, stream_events
        )


class _ConflictingReplay(_JournalProxy):
    """Once, rejects an append holding `record_type` as a key reused with another payload."""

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
        if self._holds(records):
            raise IdempotentReplayError(session_id, idempotency_key)
        return self.inner.append(
            session_id, expected_offset, lease_token, idempotency_key, records, stream_events
        )


class _VectorModel(MockModelClient):
    """MockModelClient that also plays `stream` steps through the core's hooks."""

    def __init__(self, script: list[dict[str, Any]], flag: Callable[[], None]) -> None:
        super().__init__(_model_steps(script))
        self._flag = flag

    @override
    def complete(
        self,
        request: ChatRequest,
        *,
        on_text: Callable[[str], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> ModelResult:
        result = super().complete(request)
        if not isinstance(result, _StreamResult):
            return result
        assert on_text is not None
        assert cancelled is not None
        spec = result.spec
        pieces = cast("list[str]", spec["pieces"])
        for count in range(len(pieces) + 1):
            if count > 0:
                on_text(pieces[count - 1])
            if spec.get("crash_after") == count:
                raise SimulatedCrashError
            if spec.get("error_after") == count:
                raise ModelCallError(spec["message"], retryable=spec.get("retryable", True))
            if spec.get("request_cancel_after") == count:
                self._flag()
            if cancelled():
                msg = "cancelled by the caller"
                raise ModelCallError(msg)
        return result


@dataclass(frozen=True)
class _StreamResult(ModelResult):
    """The reply a `stream` step ends with, carrying the step for `_VectorModel`."""

    spec: dict[str, Any] = field(default_factory=dict)


def _stream_step(item: dict[str, Any]) -> ModelResult:
    assert set(item) <= STREAM_KEYS, set(item) - STREAM_KEYS
    assert len(set(item) & STREAM_INTERRUPTIONS) <= 1, item
    content = item.get("content", "".join(item["pieces"]))
    calls = [_model_call(call) for call in item.get("calls", [])]
    response = chat_response(content=content, tool_calls=calls or None, usage=_usage(item))
    return _StreamResult(
        raw_request={},
        raw_response={},
        response=response,
        events=[],
        cost_usd=item.get("cost"),
        spec=item,
    )


def _flag_open_run(harness: Harness) -> None:
    """Request a cancel of the run the current step drives."""
    run_id = harness.records_of(_current["session"], UserMessageRecord)[-1].run_id
    assert run_id is not None
    harness.journal.request_cancel(_current["session"], run_id)


def _flagging(harness: Harness, handler: ToolHandler) -> ToolHandler:
    """Set the open run's cancel flag while `handler` runs."""

    def flagged(args: dict[str, Any], ctx: ToolContext) -> object:
        _flag_open_run(harness)
        return handler(args, ctx)

    return flagged


def _tool_handler(behaviour: dict[str, Any], artifacts: InMemoryArtifactStore) -> ToolHandler:
    """Build a tool handler from a declarative behaviour."""
    kind = behaviour["type"]
    if kind == "echo":
        return lambda args, ctx: {"echo": args, "correlation_id": ctx.correlation_id}
    if kind in ("constant", "principal", "not_json"):
        value = math.nan if kind == "not_json" else behaviour.get("value")
        return lambda _args, ctx: (
            ctx.principal.model_dump(mode="json") if kind == "principal" else value
        )
    if kind == "raise":
        message = behaviour.get("message", "tool exploded")

        def boom(_args: dict[str, Any], _ctx: ToolContext) -> object:
            raise RuntimeError(message)

        return boom
    if kind == "pending":
        wake_at = behaviour["wake_at"]
        note = behaviour.get("note")
        return lambda _args, _ctx: Pending(wake_at=wake_at, note=note)
    if kind == "artifact":
        data = (
            base64.b64decode(behaviour["data_base64"])
            if "data_base64" in behaviour
            else str(behaviour["data"]).encode("utf-8")
        )
        ref = artifacts.put(data, behaviour.get("mime_type", "text/plain"))
        return lambda _args, _ctx: ref
    if kind == "sequence":
        handlers = [_tool_handler(item, artifacts) for item in behaviour["values"]]
        state = {"index": 0}

        def next_handler(args: dict[str, Any], ctx: ToolContext) -> object:
            index = min(state["index"], len(handlers) - 1)
            state["index"] += 1
            return handlers[index](args, ctx)

        return next_handler
    msg = f"unknown behaviour {kind}"
    raise ValueError(msg)


def _build_harness(vector: dict[str, Any]) -> Harness:
    """Build a memory-adapter harness from one vector definition."""
    sandbox = SnapshotFakeSandbox() if vector.get("sandbox") == "snapshot" else FakeSandbox()
    if "sandbox_result" in vector:
        sandbox = _ScriptedSandbox(vector["sandbox_result"])
    harness = make_harness(
        sandbox=sandbox,
        budget=ExecBudget(**vector.get("budget", {})),
        approval_ttl_s=vector.get("approval_ttl_s", 3600.0),
    )
    harness.inline_limit_bytes = vector.get("inline_limit_bytes", harness.inline_limit_bytes)
    harness.max_snapshot_bytes = vector.get("max_snapshot_bytes")
    harness.frozen_system_prompt = vector.get("frozen_system_prompt", False)
    if vector.get("deadline_after_s") is not None:
        harness.deadline_at = harness.clock.now() + timedelta(seconds=vector["deadline_after_s"])
    for tool in vector.get("tools", []):
        _register_tool(harness, tool)
    for skill in vector.get("skills", []):
        harness.registry.add_skill(SkillSpec(**skill))
    if vector.get("compaction_threshold") is not None:
        harness.compaction_policy = TokenThresholdPolicy(threshold=vector["compaction_threshold"])
        harness.summarizer = _Summarizer()
    harness.model = _VectorModel(vector["model"], lambda: _flag_open_run(harness))
    return harness


def _register_tool(harness: Harness, tool: dict[str, Any]) -> None:
    """Register one declarative tool (replacing any tool of the same name)."""
    harness.add_tool(
        tool["name"],
        _tool_handler(tool["behaviour"], harness.artifacts),
        replay=tool.get("replay", "unsafe"),
        approval=tool.get("approval", "none"),
        required_scope=tool.get("required_scope"),
        verify_with=tool.get("verify_with"),
        reconcile_note=tool.get("reconcile_note"),
        description=tool.get("description", ""),
    )
    if "advance_s" in tool["behaviour"]:
        _advance_on_call(harness, tool["name"], tool["behaviour"]["advance_s"])
    if tool["behaviour"].get("request_cancel"):
        handler = harness.registry.get_handler(tool["name"])
        spec = harness.registry.get_tool(tool["name"])
        assert handler is not None
        assert spec is not None
        harness.registry.add_tool(spec, _flagging(harness, handler))


def _advance_on_call(harness: Harness, name: str, seconds: float) -> None:
    """Make every dispatch of one tool take `seconds` of clock time."""
    handler = harness.registry.get_handler(name)
    spec = harness.registry.get_tool(name)
    assert handler is not None
    assert spec is not None

    def slow(args: dict[str, Any], ctx: ToolContext) -> object:
        harness.advance(seconds)
        return handler(args, ctx)

    harness.registry.add_tool(spec, slow)


def _usage(item: dict[str, Any]) -> Usage | None:
    """Reported usage of a scripted model step that declares a cost."""
    return Usage(cost=item["cost"]) if "cost" in item else None


def _model_call(call: dict[str, Any]) -> ToolCall:
    """One scripted tool call: an `execute` call from `code`, or a raw name/arguments call."""
    if "code" in call:
        return execute_call(call["id"], call["code"])
    function = FunctionCall(name=call.get("name", "execute"), arguments=call["arguments"])
    return ToolCall(id=call["id"], function=function)


def _model_steps(script: list[dict[str, Any]]) -> list[Step]:
    """Turn the vector's model script into mock client steps."""
    steps: list[Step] = []
    for item in script:
        kind = item["kind"]
        if kind == "tool_calls":
            calls = [_model_call(call) for call in item["calls"]]
            steps.append(chat_response(tool_calls=calls, usage=_usage(item)))
        elif kind == "text":
            steps.append(chat_response(content=item["content"], usage=_usage(item)))
        elif kind == "error":
            steps.append(ModelCallError(item["message"], retryable=item.get("retryable", True)))
        elif kind == "aborted":
            response = chat_response(content=item["content"])
            steps.append(
                ModelResult(
                    raw_request={},
                    raw_response={},
                    response=response,
                    events=[
                        ModelTextDelta(text=item["content"]),
                        ModelGenerationAborted(reason=item.get("reason")),
                    ],
                )
            )
        elif kind == "stream":
            steps.append(_stream_step(item))
        else:
            msg = f"unknown model step {kind}"
            raise ValueError(msg)
    return steps


def _resolve(value: object, env: dict[str, str]) -> object:
    """Substitute ``$name`` placeholders from the step environment."""
    if isinstance(value, str) and value.startswith("$"):
        return env[value[1:]]
    if isinstance(value, dict):
        return {key: _resolve(item, env) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve(item, env) for item in value]
    return value


def _input(payload: dict[str, Any], env: dict[str, str]) -> Input:
    """Build a drive() input from a vector step payload."""
    resolved = cast("dict[str, Any]", _resolve(payload, env))
    kind = resolved["type"]
    if kind == "user.message":
        return UserMessage(
            principal=DEFAULT_PRINCIPAL,
            text=resolved["text"],
            message_id=resolved.get("message_id"),
            attachments=[ArtifactRef(**item) for item in resolved.get("attachments", [])],
        )
    if kind == "approval.decision":
        approver = Principal(
            tenant_id=resolved.get("approver_tenant", "tenant-1"),
            actor_id="user-1",
            scopes=resolved.get("approver_scopes", ["sap:approve"]),
        )
        return ApprovalDecision(
            call_id=resolved["call_id"],
            approved=resolved.get("approved", True),
            approver=approver,
            reason=resolved.get("reason"),
        )
    if kind == "resume.delay":
        return ResumeDelay(wake_id=resolved["wake_id"])
    if kind == "cancel":
        return Cancel(
            principal=DEFAULT_PRINCIPAL,
            reason=resolved.get("reason"),
            run_id=resolved.get("run_id"),
        )
    msg = f"unknown input {kind}"
    raise ValueError(msg)


def _assert_wire_valid(messages: list[dict[str, Any]]) -> None:
    """Every projected request must be a valid chat-completions message list."""
    assert messages, "request must contain messages"
    assert messages[0]["role"] == "system"
    assert messages[0].get("content")
    for index, message in enumerate(messages):
        role = message["role"]
        if role == "assistant":
            calls = message.get("tool_calls") or []
            assert message.get("content") or calls
            for call_index, call in enumerate(calls):
                following = messages[index + 1 + call_index]
                assert following["role"] == "tool"
                assert following["tool_call_id"] == call["id"]
                assert following.get("content")
        elif role == "tool":
            # Tool results for one assistant message are consecutive; walk back
            # over them to the owning assistant message.
            owner = index - 1
            while owner >= 0 and messages[owner]["role"] == "tool":
                owner -= 1
            assert owner >= 0
            previous = messages[owner]
            assert previous["role"] == "assistant"
            assert message["tool_call_id"] in {c["id"] for c in previous.get("tool_calls") or []}
        else:
            assert message.get("content")


def _assert_private_free(events: list[ClientStreamEvent]) -> None:
    """The client stream must never leak journaled private data."""
    dumped = " ".join(str(event.model_dump(mode="json")) for event in events)
    for needle in ("tenant-1", "user-1", "state_blob", "raw_response", "system_prompt"):
        assert needle not in dumped


def _assert_outcome(outcome: Outcome, expected: dict[str, Any]) -> None:
    """Compare an Outcome against the expected type plus selected fields."""
    assert outcome.type == expected["type"], outcome
    for key, value in expected.items():
        if key == "type":
            continue
        assert getattr(outcome, key) == value, f"{key}: {getattr(outcome, key)!r} != {value!r}"
    if isinstance(outcome, TurnParked):
        assert outcome.wake_id


def _tamper_step(harness: Harness, session: str) -> None:
    """Rewrite the last step.started so replay sees a diverging args hash."""
    last = next(r for r in reversed(harness.records(session)) if isinstance(r, StepStarted))
    token = harness.journal.acquire_lease(session, 60, harness.clock.now())
    harness.journal.append(
        session,
        harness.journal.read(session).tail_offset,
        token,
        "tamper",
        [
            StepStarted(
                step_key=last.step_key,
                tool=last.tool,
                args_hash="f" * 64,
                attempt=2,
                pass_id=last.pass_id,
                run_id=last.run_id,
            )
        ],
    )
    harness.journal.release_lease(session, token)


def _tamper_anchor(harness: Harness, session: str, version: int | None) -> None:
    """Append a copy of the last compaction anchor carrying another version."""
    anchor = harness.records_of(session, CompactionRecord)[-1]
    token = harness.journal.acquire_lease(session, 60, harness.clock.now())
    harness.journal.append(
        session,
        harness.journal.read(session).tail_offset,
        token,
        "tamper-anchor",
        [anchor.model_copy(update={"anchor_version": version, "offset": None})],
    )
    harness.journal.release_lease(session, token)


def _rewire(harness: Harness, session: str, step: dict[str, Any]) -> None:
    """Apply a step's changes to the deployment or the stored journal before driving."""
    if "set_system_prompt" in step:
        harness.system_prompt = step["set_system_prompt"]
    for tool in step.get("add_tools", []):
        _register_tool(harness, tool)
    for name in step.get("remove_tools", []):
        harness.registry.remove_tool(name)
    if step.get("stop_compacting"):
        harness.compaction_policy = None
    if "sandbox_result" in step:
        harness.sandbox = _ScriptedSandbox(step["sandbox_result"])
    if "crash_after_record" in step:
        harness.journal = _CrashAfter(harness.journal, step["crash_after_record"])
    if "replay_append_of" in step:
        harness.journal = _ReplayAnswer(harness.journal, step["replay_append_of"])
    if "conflicting_replay_of" in step:
        harness.journal = _ConflictingReplay(harness.journal, step["conflicting_replay_of"])
    if "tamper_anchor_version" in step:
        _tamper_anchor(harness, session, step["tamper_anchor_version"])


def _run_step(
    harness: Harness, session: str, step: dict[str, Any], env: dict[str, str]
) -> tuple[Outcome | None, int, int]:
    """Advance the clock, invoke drive() (tolerating an expected crash), tamper if asked."""
    if step.get("advance_s"):
        harness.advance(step["advance_s"])
    if step.get("clear_deadline"):
        harness.deadline_at = None
    if step.get("deadline_after_s") is not None:
        harness.deadline_at = harness.clock.now() + timedelta(seconds=step["deadline_after_s"])
    _rewire(harness, session, step)
    record_start = len(harness.records(session))
    stream_start = len(harness.stream(session))
    hook = crash_once(step["crash_at"]) if step.get("crash_at") else None
    input_value = _input(step["input"], env)
    _current["session"] = session
    if "request_cancel" in step:
        harness.journal.request_cancel(session, step["request_cancel"])
    held = (
        harness.journal.acquire_lease(session, 60, harness.clock.now())
        if step.get("pre_lease")
        else None
    )
    try:
        outcome: Outcome | None = harness.drive(session, input_value, crash_hook=hook)
    except (SimulatedCrashError, UnsupportedAnchorError, JournalIntegrityError) as exc:
        if step.get("expect_raise") != ERROR_CODES[type(exc)]:
            raise
        outcome = None
    else:
        assert "expect_raise" not in step, outcome
    finally:
        if held is not None:
            harness.journal.release_lease(session, held)
    if step.get("tamper_step_key"):
        _tamper_step(harness, session)
    return outcome, record_start, stream_start


def _assert_sequences(
    step: dict[str, Any],
    index: int,
    appended_records: Sequence[str],
    appended_stream: Sequence[str],
) -> None:
    """Exact and containment assertions on the newly appended records/events."""
    if "expect_records" in step:
        assert appended_records == step["expect_records"], (
            f"step {index}: {appended_records} != {step['expect_records']}"
        )
    if "expect_stream" in step:
        assert appended_stream == step["expect_stream"], (
            f"step {index}: {appended_stream} != {step['expect_stream']}"
        )
    for kind in step.get("expect_records_contain", []):
        assert kind in appended_records, f"step {index}: missing {kind} in {appended_records}"
    for kind in step.get("expect_no_records", []):
        assert kind not in appended_records, f"step {index}: unexpected {kind}"
    for kind in step.get("expect_stream_contain", []):
        assert kind in appended_stream, f"step {index}: missing {kind} in {appended_stream}"


def _assert_invariants(harness: Harness, session: str) -> None:
    """Cross-cutting invariants: wire-valid requests and a private-free stream."""
    requests = harness.records_of(session, LlmRequest)
    records = harness.records(session)
    frozen = next((r.system_prompt for r in records if isinstance(r, SessionCreated)), None)
    for request in requests:
        messages = reconstruct_request_messages(records, request, system_prompt=frozen)
        wire = [message.model_dump(mode="json", exclude_none=True) for message in messages]
        _assert_wire_valid(wire)
        assert (request.message_count, request.messages_sha256) == (len(wire), sha256_hex(wire))
    _assert_private_free(harness.stream(session))


def _assert_frozen(harness: Harness, session: str, step: dict[str, Any]) -> None:
    """Values that stay fixed for a session, and exact execute results."""
    if "expect_projection" in step:
        wire = project_to_messages(harness.records(session))
        dumped = [message.model_dump(mode="json", exclude_none=True) for message in wire]
        assert dumped == step["expect_projection"], dumped
    if "expect_system_prompt" in step:
        prompt = harness.model.requests[-1].messages[0].content
        assert prompt == step["expect_system_prompt"]
    if step.get("expect_unique_call_ids"):
        messages = harness.records_of(session, AssistantMessage)
        ids = [call.id for message in messages for call in message.tool_calls]
        assert len(ids) == len(set(ids)), ids
    if "expect_execute_contents" in step:
        contents = [r.content for r in harness.records_of(session, ExecuteResultRecord)]
        assert contents == step["expect_execute_contents"]


def _assert_journal(harness: Harness, session: str, step: dict[str, Any]) -> None:
    """Step keys, execute statuses and sanitized marks of the whole journal."""
    if "expect_step_keys" in step:
        started = [r.step_key for r in harness.records_of(session, StepStarted)]
        assert started == step["expect_step_keys"]
    if "expect_execute_statuses" in step:
        statuses = [r.status for r in harness.records_of(session, ExecuteResultRecord)]
        assert statuses == step["expect_execute_statuses"]
    if "expect_sanitized" in step:
        marked = [r.type for r in harness.records(session) if getattr(r, "sanitized", False)]
        assert marked == step["expect_sanitized"]


def _lookup(value: object, path: str) -> object:
    """Follow a dotted path through dicts (by key) and lists (by index); missing is null."""
    for segment in path.split("."):
        if isinstance(value, dict):
            value = value.get(segment)
        elif isinstance(value, list) and segment.isdigit() and int(segment) < len(value):
            value = value[int(segment)]
        else:
            return None
    return value


def _check_fields(
    items: Sequence[JournalRecord | ClientStreamEvent], check: dict[str, Any]
) -> None:
    """Selected fields of one chosen record or stream event."""
    matches = [item for item in items if item.type == check["type"]]
    index = check.get("index", 0)
    assert -len(matches) <= index < len(matches), f"{check['type']}[{index}] of {len(matches)}"
    dumped = matches[index].model_dump(mode="json")
    for path, expected in check["fields"].items():
        actual = _lookup(dumped, path)
        assert actual == expected, f"{check['type']}[{index}].{path}: {actual!r} != {expected!r}"


def _assert_fields(
    harness: Harness, session: str, step: dict[str, Any], env: dict[str, str]
) -> None:
    """Selected fields of chosen records and of execute.result contents."""
    for check in cast("list[dict[str, Any]]", _resolve(step.get("expect_record_fields", []), env)):
        _check_fields(harness.records(session), check)
    for check in cast("list[dict[str, Any]]", _resolve(step.get("expect_stream_fields", []), env)):
        _check_fields(harness.stream(session), check)
    if "expect_execute_content_fields" in step:
        results = harness.records_of(session, ExecuteResultRecord)
        expected_fields = step["expect_execute_content_fields"]
        assert len(results) == len(expected_fields), [r.content for r in results]
        for result, wanted in zip(results, expected_fields, strict=True):
            if wanted is None:
                continue
            content = json.loads(result.content)
            for path, expected in wanted.items():
                assert _lookup(content, path) == expected, f"{path}: {result.content}"


def _assert_step(  # noqa: PLR0913, PLR0917  # one step carries many assertion channels
    harness: Harness,
    session: str,
    step: dict[str, Any],
    outcome: Outcome | None,
    record_start: int,
    stream_start: int,
    env: dict[str, str],
    index: int,
) -> None:
    """All assertions for one vector step."""
    appended_records = [r.type for r in harness.records(session)[record_start:]]
    appended_stream = [e.type for e in harness.stream(session)[stream_start:]]
    if step.get("expect_artifact_spill"):
        results = harness.records_of(session, ExecuteResultRecord)
        assert results[-1].artifact is not None
    _assert_sequences(step, index, appended_records, appended_stream)
    _assert_frozen(harness, session, step)
    if "expect_step_result" in step:
        completed = harness.records_of(session, StepCompleted)
        assert completed[-1].result == step["expect_step_result"]
    _assert_fields(harness, session, step, env)
    if "expect_outcome" in step and outcome is not None:
        _assert_outcome(outcome, cast("dict[str, Any]", _resolve(step["expect_outcome"], env)))
    if isinstance(outcome, TurnParked):
        env["park.wake_id"] = outcome.wake_id
        env["park.call_id"] = outcome.call_id or ""
        if "save_wake_as" in step:
            env[step["save_wake_as"]] = outcome.wake_id
    _assert_journal(harness, session, step)
    if "expect_tool_calls" in step:
        for name, count in step["expect_tool_calls"].items():
            assert harness.call_counts.get(name, 0) == count, harness.call_counts
    _assert_invariants(harness, session)


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("memory", id="memory"),
        pytest.param("pg", id="pg", marks=pytest.mark.pg),
    ],
)
@pytest.mark.parametrize("vector", VECTORS, ids=VECTOR_IDS)
def test_conformance_vector(
    vector: dict[str, Any], backend: str, request: pytest.FixtureRequest
) -> None:
    """Run one declarative conformance scenario against each Journal backend."""
    assert set(vector) <= VECTOR_KEYS, set(vector) - VECTOR_KEYS
    for index, step in enumerate(vector["steps"]):
        assert set(step) <= STEP_KEYS, f"step {index}: {set(step) - STEP_KEYS}"
    harness = _build_harness(vector)
    if backend == "pg":
        connect = request.getfixturevalue("connect")
        harness.journal = PgJournal(connect, clock=harness.clock.now)
    session = "conf-session"
    env: dict[str, str] = {}
    for index, step in enumerate(vector["steps"]):
        if "fork_to" in step:
            tail = harness.journal.read(session).tail_offset
            harness.journal.fork(session, tail, step["fork_to"])
        session = step.get("fork_to", step.get("session", session))
        outcome, record_start, stream_start = _run_step(harness, session, step, env)
        _assert_step(harness, session, step, outcome, record_start, stream_start, env, index)
    for expected in vector.get("expect_final_record_types", []):
        assert expected in harness.record_types(session)


def test_readme_documents_every_runner_key() -> None:
    """The runner contract in README.md names every key, behaviour, kind and error code."""
    readme = README_PATH.read_text(encoding="utf-8")
    names = {*VECTOR_KEYS, *STEP_KEYS, *TOOL_KEYS, *BEHAVIOURS, *MODEL_KINDS, *ERROR_CODES.values()}
    missing = sorted(name for name in names if f"`{name}`" not in readme)
    assert not missing, missing


def test_vectors_use_only_known_tool_shapes() -> None:
    """Typos in tool, behaviour or model-script keys fail loudly instead of being ignored."""
    for vector in VECTORS:
        for tool in vector.get("tools", []):
            assert set(tool) <= TOOL_KEYS, (vector["name"], set(tool) - TOOL_KEYS)
            assert tool["behaviour"]["type"] in BEHAVIOURS, vector["name"]
        for item in vector["model"]:
            assert item["kind"] in MODEL_KINDS, vector["name"]
