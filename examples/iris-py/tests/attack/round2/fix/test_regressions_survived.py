"""R2-FIX regressions: attacks that iris survived after the round-1 fixes.

Each test exercises one of the round-2 target areas and asserts the intended
behaviour (no xfail): request-delta reconstruction across tool turns, an approval
resume and a compaction; re-entrant bounded pooled checkouts; and caller-identity
resolution edge cases at the Lambda edge.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, cast

from iris.adapters.lambda_.principal import IamPrincipalRule, RequestContextPrincipalResolver
from iris.adapters.memory import chat_response, execute_call
from iris.adapters.postgres.pool import ConnectionPool
from iris.core.projection import reconstruct_request_messages
from iris.core.types import (
    ApprovalDecision,
    ChatMessage,
    LlmRequest,
    ToolParked,
    UserMessage,
)
from tests.support import DEFAULT_PRINCIPAL, Harness, make_harness

if TYPE_CHECKING:
    from iris.adapters.postgres.stream import PgConnection


class _OnceAfter:
    """Compaction policy that asks for one compaction after N records."""

    def __init__(self, threshold: int) -> None:
        self.threshold = threshold
        self.done = False

    def should_compact(self, records: list[object], _messages: object) -> bool:
        """Compact exactly once, once the journal is long enough."""
        if self.done or len(records) < self.threshold:
            return False
        self.done = True
        return True


class _Summarizer:
    """One wire-valid summary message."""

    def summarize(self, _messages: list[ChatMessage]) -> list[ChatMessage]:
        """Return a single assistant summary."""
        return [ChatMessage(role="assistant", content="summary")]


def test_request_delta_reconstruction_matches_every_sent_request() -> None:
    """Every stored llm.request rebuilds to the exact wire messages that were sent."""
    harness: Harness = make_harness(
        [
            chat_response(
                tool_calls=[execute_call("c1", 'tools.call {"name": "echo", "args": {"x": 1}}')]
            ),
            chat_response(
                tool_calls=[execute_call("c2", 'tools.call {"name": "gate", "args": {}}')]
            ),
            chat_response(content="done"),
        ]
    )
    harness.add_tool("echo", lambda args, _ctx: {"echo": args}, replay="safe")
    harness.add_tool("gate", lambda _args, _ctx: "gated", approval="required", replay="unsafe")
    harness.compaction_policy = _OnceAfter(threshold=6)
    harness.summarizer = _Summarizer()
    harness.drive("s1", UserMessage(principal=DEFAULT_PRINCIPAL, text="go"))
    parked: ToolParked = harness.records_of("s1", ToolParked)[0]
    harness.drive(
        "s1",
        ApprovalDecision(
            call_id=parked.call_id,
            approved=True,
            approver=DEFAULT_PRINCIPAL,
        ),
    )
    requests = harness.model.requests
    stored = harness.records_of("s1", LlmRequest)
    assert len(stored) == len(requests) >= 3
    records = harness.records("s1")
    for record, sent in zip(stored, requests, strict=True):
        rebuilt = reconstruct_request_messages(
            records,
            record,
            system_prompt=harness.system_prompt,
        )
        assert rebuilt == sent.messages


class _FakeConnection:
    """Minimal stand-in for a psycopg connection (no database is contacted)."""

    def __init__(self) -> None:
        self.closed = False
        self.broken = False

    def close(self) -> None:
        """Mark the fake connection closed."""
        self.closed = True


def _fake_connect() -> PgConnection:
    """Open a fake connection (kept alive by the caller's local reference)."""
    return cast("PgConnection", _FakeConnection())


def test_pool_checkouts_are_reentrant_per_thread() -> None:
    """A nested checkout on the same thread reuses the connection instead of deadlocking."""
    pool = ConnectionPool(_fake_connect, max_size=1)
    with pool.connection() as outer, pool.connection() as inner:
        assert outer is inner


def test_pool_bounds_concurrent_connections() -> None:
    """At most max_size connections exist at once across many threads."""
    state = {"open": 0, "peak": 0}
    guard = threading.Lock()

    def connect() -> PgConnection:
        with guard:
            state["open"] += 1
            state["peak"] = max(state["peak"], state["open"])
        return cast("PgConnection", _FakeConnection())

    pool = ConnectionPool(connect, max_size=2)
    barrier = threading.Barrier(8)

    def worker() -> None:
        barrier.wait()
        for _ in range(5):
            with pool.connection():
                pass

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not any(thread.is_alive() for thread in threads)
    assert state["peak"] <= 2


def test_principal_resolver_fails_closed_for_unknown_iam_caller() -> None:
    """An IAM ARN that matches no configured rule resolves to None (never a default tenant)."""
    resolver = RequestContextPrincipalResolver(
        iam_rules={
            "arn:aws:iam::111111111111:role/trusted": IamPrincipalRule(tenant_id="tenant-a"),
        }
    )
    event = {
        "requestContext": {
            "authorizer": {
                "iam": {"callerArn": "arn:aws:iam::222222222222:role/untrusted"},
            }
        }
    }
    assert resolver.resolve(event) is None


def test_principal_resolver_ignores_non_string_jwt_claims() -> None:
    """A non-string tenant claim is not coerced into a tenant."""
    resolver = RequestContextPrincipalResolver()
    event = {
        "requestContext": {
            "authorizer": {"jwt": {"claims": {"tenant_id": {"nested": "tenant-b"}, "sub": "x"}}}
        }
    }
    assert resolver.resolve(event) is None


def test_principal_resolver_requires_request_context() -> None:
    """A body-only event carries no identity."""
    assert RequestContextPrincipalResolver().resolve({"body": '{"tenant_id": "x"}'}) is None
