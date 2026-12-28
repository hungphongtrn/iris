"""A replay sees the values the first pass saw, though jsonb rewrites what it stores."""

from __future__ import annotations

from datetime import UTC, datetime

import psycopg
import pytest

from iris.adapters.memory import chat_response, execute_call
from iris.adapters.monty.sandbox import MontySandbox
from iris.adapters.postgres.journal import PgJournal
from iris.core.types import (
    ApprovalDecision,
    ExecuteResultRecord,
    RuntimeUpdate,
    ToolSpec,
    TurnDone,
    TurnParked,
    UserMessage,
)
from tests.conftest import PG_DSN
from tests.support import DEFAULT_PRINCIPAL, make_harness


@pytest.fixture
def journal(pg_schema: str) -> PgJournal:
    now = datetime(2026, 12, 23, tzinfo=UTC)
    return PgJournal(
        lambda: psycopg.connect(PG_DSN, options=f"-c search_path={pg_schema}"), clock=lambda: now
    )


class _Replaying(MontySandbox):
    """Monty without snapshots, so that a resumed script replays from its first line."""

    supports_snapshot = False


def _user(message_id: str = "m1") -> UserMessage:
    return UserMessage(principal=DEFAULT_PRINCIPAL, text="go", message_id=message_id)


def _approved(
    journal: PgJournal, code: str, *, inline_limit: int = 262_144, **tools: object
) -> list[object]:
    """Run `code` to its approval park, approve, and return what the gated tool got."""
    harness = make_harness(
        [chat_response(tool_calls=[execute_call("c1", code)]), chat_response(content="done")],
        journal=journal,
        sandbox=_Replaying(),
    )
    harness.inline_limit_bytes = inline_limit
    received: list[object] = []
    harness.add_tool("guarded", lambda args, _ctx: received.append(args), approval="required")
    for name, value in tools.items():
        harness.add_tool(name, lambda _args, _ctx, value=value: value)
    parked = harness.drive("s", _user())
    assert isinstance(parked, TurnParked), parked
    assert parked.call_id is not None
    decision = ApprovalDecision(call_id=parked.call_id, approved=True, approver=DEFAULT_PRINCIPAL)

    outcome = harness.drive("s", decision)

    assert isinstance(outcome, TurnDone), outcome
    [result] = harness.records_of("s", ExecuteResultRecord)
    assert result.status == "ok", result.content
    return received


@pytest.mark.parametrize("number", [1e21, -2.5e300])
def test_a_large_double_in_approved_arguments_still_runs(journal: PgJournal, number: float) -> None:
    received = _approved(journal, f'tools.call("guarded", {{"n": {number!r}}})')

    assert received == [{"n": number}]


def test_a_stored_large_double_is_still_a_double_on_replay(journal: PgJournal) -> None:
    code = 'r = tools.call("echo", {})\ntools.call("guarded", {"s": str(r["x"])})'

    received = _approved(journal, code, echo={"x": 1e20})

    assert received == [{"s": "1e+20"}]


@pytest.mark.parametrize("inline_limit", [262_144, 8])
def test_a_result_has_the_same_key_order_on_replay(journal: PgJournal, inline_limit: int) -> None:
    code = (
        'r = tools.call("echo", {})\n'
        'tools.call("guarded", {"keys": list(r), "inner": list(r["bb"][0])})'
    )
    value = {
        "ccc": 1,
        "bb": [{"zz": 1, "y": -0.0}],
        "a": "\U0001f600",
        "\uffff": 2,
        "\U00010000": 3,
    }
    received = _approved(journal, code, inline_limit=inline_limit, echo=value)

    assert received == [{"keys": ["a", "bb", "ccc", "\U00010000", "\uffff"], "inner": ["y", "zz"]}]


def test_minus_zero_reads_the_same_on_replay(journal: PgJournal) -> None:
    code = 'r = tools.call("echo", {})\ntools.call("guarded", {"s": str(r["x"])})'

    received = _approved(journal, code, echo={"x": -0.0})

    assert received == [{"s": "0.0"}]


def test_a_large_double_in_a_schema_does_not_look_like_a_new_tool(journal: PgJournal) -> None:
    harness = make_harness(
        [chat_response(content="one"), chat_response(content="two")], journal=journal
    )
    spec = ToolSpec(name="big", input_schema={"type": "number", "maximum": 1e21})
    harness.registry.add_tool(spec, lambda _args, _ctx: None)

    harness.drive("s", _user("m1"))
    harness.drive("s", _user("m2"))

    assert harness.records_of("s", RuntimeUpdate) == []
