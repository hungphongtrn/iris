"""Black-box helpers: crash injection at the Journal and Sandbox ports."""

from contextlib import AbstractContextManager
from datetime import datetime
from typing import Self, override

from iris.adapters.memory import FakeSandbox, chat_response, execute_call
from iris.adapters.memory.sandbox import FakeSandboxSession
from iris.core.protocols import HostBridge, Journal
from iris.core.types import (
    AppendResult,
    ApprovalDecision,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ClientStreamEvent,
    JournalRead,
    JournalRecord,
    LeaseToken,
    Rehydration,
    SandboxContext,
    SandboxResult,
    StreamPage,
    UserMessage,
)
from tests.support import DEFAULT_PRINCIPAL, SimulatedCrashError


def message(text: str = "go", message_id: str | None = None) -> UserMessage:
    """A user message from the default principal."""
    return UserMessage(principal=DEFAULT_PRINCIPAL, text=text, message_id=message_id)


def approve(call_id: str | None) -> ApprovalDecision:
    """An approving decision for `call_id`."""
    assert call_id is not None
    return ApprovalDecision(call_id=call_id, approved=True, approver=DEFAULT_PRINCIPAL)


def call(name: str, args: str = "{}") -> str:
    """One FakeSandbox tools.call line."""
    return f'tools.call {{"name": "{name}", "args": {args}}}'


def run_code(code: str, call_id: str = "c1") -> ChatResponse:
    """A model response with one execute call."""
    return chat_response(tool_calls=[execute_call(call_id, code)])


def die(_request: ChatRequest) -> ChatResponse:
    """A scripted model step during which the worker dies."""
    raise SimulatedCrashError


class Summarizer:
    """Fixed one-line summary."""

    def summarize(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        del messages
        return [ChatMessage(role="assistant", content="(summary)")]


class CrashAfter(Journal):
    """Delegating journal: the worker dies once, right after committing `record_type`."""

    def __init__(self, inner: Journal, record_type: str) -> None:
        self.inner = inner
        self.record_type: str | None = record_type

    @override
    def request_cancel(self, session_id: str, run_id: str) -> None:
        self.inner.request_cancel(session_id, run_id)

    @override
    def cancel_requested(self, session_id: str, run_id: str) -> bool:
        return self.inner.cancel_requested(session_id, run_id)

    @override
    def read(self, session_id: str, from_offset: int = 0) -> JournalRead:
        return self.inner.read(session_id, from_offset)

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
        if any(record.type == self.record_type for record in records):
            self.record_type = None
            raise SimulatedCrashError
        return result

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


class DeadSandbox(FakeSandbox):
    """The worker dies as the execute pass starts."""

    @override
    def open(self, context: SandboxContext) -> AbstractContextManager[FakeSandboxSession]:
        raise SimulatedCrashError


class RecordingSession(FakeSandboxSession):
    """Snapshot fake session that records every state_blob it is given."""

    def __init__(self, context: SandboxContext, blobs: list[bytes | None]) -> None:
        super().__init__(context, supports_snapshot=True)
        self.blobs = blobs

    @override
    def execute(
        self, code: str, bridge: HostBridge, state_blob: bytes | None = None
    ) -> SandboxResult:
        self.blobs.append(state_blob)
        return super().execute(code, bridge, state_blob)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class RecordingSandbox(FakeSandbox):
    """Snapshot-capable sandbox exposing the blobs drive() passed to execute()."""

    supports_snapshot = True

    def __init__(self) -> None:
        self.blobs: list[bytes | None] = []

    @override
    def open(self, context: SandboxContext) -> AbstractContextManager[FakeSandboxSession]:
        return RecordingSession(context, self.blobs)
