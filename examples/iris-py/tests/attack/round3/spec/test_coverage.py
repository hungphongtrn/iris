"""SPEC statements that had no direct test and hold today."""

import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import get_args, override

import pytest

from iris.adapters.memory import InMemoryJournal, MockModelClient, chat_response
from iris.adapters.postgres.journal import PgJournal
from iris.core.errors import ModelCallError
from iris.core.loop import TokenThresholdPolicy
from iris.core.types import (
    ApprovalDecided,
    ClientStreamEvent,
    ExecuteResultRecord,
    Input,
    JournalRecord,
    LeaseToken,
    LlmRequest,
    NoOp,
    Outcome,
    Pending,
    ResumeDelay,
    TurnDone,
    TurnParked,
    Usage,
)
from tests.attack.round3.spec.helpers import Summarizer, approve, call, message, run_code
from tests.support import Harness, make_harness

SPEC = Path(__file__).resolve().parents[6] / "spec" / "SPEC.md"

UNDOCUMENTED: dict[str, set[str]] = {}
"""Model fields missing from the SPEC 2.5 table (schema drift, see the report)."""


def _table(heading: str) -> dict[str, set[str]]:
    """type -> field names from the first table under a SPEC heading."""
    section = SPEC.read_text(encoding="utf-8").split(heading, 1)[1].split("\n### ", 1)[0]
    rows: dict[str, set[str]] = {}
    for line in section.splitlines():
        cells = [cell.strip() for cell in line.split("|")[1:-1]]
        if len(cells) < 2 or not cells[0].startswith("`") or cells[0] == "`type`":
            continue
        fields = re.sub(r'"[^"]*"|\([^)]*\)|\{[^}]*\}|`', "", cells[1])
        names = (re.match(r"\s*([a-z_0-9]+)", part) for part in fields.split(","))
        rows[cells[0].strip("`")] = {name.group(1) for name in names if name}
    return rows


@pytest.mark.parametrize(
    ("heading", "union", "common"),
    [
        ("### 2.3 Inputs", Input, {"v", "type"}),
        ("### 2.4 Outcomes", Outcome, {"v", "type"}),
        ("### 2.5 Journal records", JournalRecord, {"v", "type", "offset", "ts", "run_id"}),
        ("### 2.6 Client stream events", ClientStreamEvent, {"v", "type", "offset"}),
    ],
)
def test_model_fields_match_the_spec_tables(heading: str, union: object, common: set[str]) -> None:
    table = _table(heading)
    models = get_args(get_args(getattr(union, "__value__", union))[0])
    seen = set()
    for model in models:
        kind = model.model_fields["type"].default
        seen.add(kind)
        fields = set(model.model_fields) - common - UNDOCUMENTED.get(kind, set())
        documented = table[kind]
        if kind == "noop":
            documented = documented | {"park_reason", "wake_id", "wake_at"}
        assert fields == documented, kind
    assert seen == set(table)


def _expect_noop(outcome: Outcome, reason: str, parked: TurnParked) -> None:
    assert isinstance(outcome, NoOp)
    assert outcome.park_reason == reason
    assert outcome.wake_id == parked.wake_id
    assert outcome.wake_at == parked.wake_at


@pytest.mark.parametrize("reason", ["approval", "delay", "deadline"])
def test_noop_carries_the_active_park_and_appends_nothing(harness: Harness, reason: str) -> None:
    harness.model = MockModelClient([run_code(call("t"))])
    harness.add_tool(
        "t",
        lambda _args, _ctx: Pending(wake_at="2026-12-23T01:00:00Z"),
        approval="required" if reason == "approval" else "none",
    )
    if reason == "deadline":
        harness.deadline_at = harness.clock.now()
    parked = harness.drive("s1", message())
    assert isinstance(parked, TurnParked)
    assert parked.reason == reason
    before = harness.record_types("s1")
    _expect_noop(harness.drive("s1", ResumeDelay(wake_id="other")), reason, parked)
    _expect_noop(harness.drive("s1", approve("other-call")), reason, parked)
    assert harness.record_types("s1") == before


def test_wake_of_an_earlier_pause_never_attaches_to_a_later_park(harness: Harness) -> None:
    harness.model = MockModelClient([run_code(call("t"))])
    harness.add_tool("t", lambda _args, _ctx: {}, approval="required")
    harness.deadline_at = harness.clock.now()
    paused = harness.drive("s1", message())
    assert isinstance(paused, TurnParked)
    harness.deadline_at = None
    parked = harness.drive("s1", ResumeDelay(wake_id=paused.wake_id))
    assert isinstance(parked, TurnParked)
    _expect_noop(harness.drive("s1", ResumeDelay(wake_id=paused.wake_id)), "approval", parked)


def test_stream_follows_the_mapping_table(harness: Harness) -> None:
    harness.model = MockModelClient(
        [
            ModelCallError("upstream", retryable=True),
            run_code(call("busy")),
            chat_response(content="done"),
        ]
    )

    def busy(_args: object, _ctx: object) -> object:
        if harness.call_counts["busy"] == 1:
            return Pending(wake_at="2026-12-23T00:00:01Z")
        return {"secret": "internal"}

    harness.add_tool("busy", busy, replay="safe")
    parked = harness.drive("s1", message())
    assert isinstance(parked, TurnParked)
    harness.advance(10)
    assert isinstance(harness.drive("s1", ResumeDelay(wake_id=parked.wake_id)), TurnDone)
    assert harness.stream_types("s1") == [
        "turn.started",
        "generation.aborted",
        "tool.started",
        "turn.parked",
        "tool.started",
        "tool.completed",
        "text.delta",
        "turn.done",
    ]
    assert "secret" not in "".join(e.model_dump_json() for e in harness.stream("s1"))
    attempts = harness.records_of("s1", LlmRequest)[:2]
    assert [(r.turn, r.attempt) for r in attempts] == [(0, 1), (0, 2)]
    assert attempts[0].generation_id != attempts[1].generation_id


def test_expired_approval_is_recorded_without_an_approver(harness: Harness) -> None:
    harness.model = MockModelClient([run_code(call("t")), chat_response(content="done")])
    harness.add_tool("t", lambda _args, _ctx: {}, approval="required")
    parked = harness.drive("s1", message())
    assert isinstance(parked, TurnParked)
    harness.advance(harness.approval_ttl_s)
    assert isinstance(harness.drive("s1", approve(parked.call_id)), TurnDone)
    decided = harness.records_of("s1", ApprovalDecided)[0]
    assert (decided.decision, decided.approver, decided.reason) == ("rejected", None, "expired")
    assert harness.call_counts == {}
    assert '"status":"rejected"' in harness.records_of("s1", ExecuteResultRecord)[0].content


def test_cost_budget_overshoots_by_at_most_one_call() -> None:
    reply = chat_response(
        tool_calls=run_code("stdout a").choices[0].message.tool_calls, usage=Usage(cost=0.6)
    )
    harness = make_harness([reply, reply, reply])
    outcome = harness.drive("s1", message())
    assert isinstance(outcome, TurnDone)
    assert outcome.stop_reason == "budget_exhausted"
    assert len(harness.model.requests) == 2


class _TtlSpy(InMemoryJournal):
    ttl_s: float | None = None

    @override
    def acquire_lease(self, session_id: str, ttl_s: float, now: datetime) -> LeaseToken:
        self.ttl_s = ttl_s
        return super().acquire_lease(session_id, ttl_s, now)


@pytest.mark.parametrize(("remaining", "ttl"), [(30, 35), (-30, 5)])
def test_lease_ttl_is_remaining_time_plus_five_seconds(remaining: int, ttl: int) -> None:
    harness = make_harness([chat_response(content="done")])
    spy = _TtlSpy(clock=harness.clock.now)
    harness.journal = spy
    harness.deadline_at = harness.clock.now() + timedelta(seconds=remaining)
    harness.drive("s1", message())
    assert spy.ttl_s == ttl


@pytest.mark.pg
def test_stored_anchor_has_version_and_an_explicit_null_message_id(
    request: pytest.FixtureRequest,
) -> None:
    connect = request.getfixturevalue("connect")
    harness = make_harness([chat_response(content="done")])
    harness.journal = PgJournal(connect, clock=harness.clock.now)
    harness.compaction_policy = TokenThresholdPolicy(threshold=1)
    harness.summarizer = Summarizer()
    harness.drive("s1", message())
    with connect() as conn:
        row = conn.execute(
            "SELECT payload ? 'open_run_message_id', payload->'open_run_message_id' = 'null', "
            "payload->>'anchor_version' FROM journal_records WHERE type = 'compaction'"
        ).fetchone()
    assert row == (True, True, "2")
