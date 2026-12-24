"""R1-SCALE performance/scalability findings as strict-xfail regression tests.

Each test fails on the baseline commit and is marked xfail(strict=True) so the
gate stays green until a defender fixes the underlying defect; a fix flips the
test to XPASS(strict) and forces removal of the marker. Heavy Postgres tests are
marked pg and skip when Postgres is unreachable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest

from iris.adapters.lambda_.handler import handler
from iris.adapters.lambda_.runtime import build_runtime
from iris.adapters.memory import (
    FakeSandbox,
    InMemoryArtifactStore,
    InMemoryToolRegistry,
    MockModelClient,
    SeqIdGen,
)
from iris.adapters.memory.model import chat_response
from iris.adapters.postgres.journal import PgJournal
from iris.adapters.postgres.stream import PgStreamSink
from iris.core.canonical import canonical_json
from iris.core.loop import DriveDeps, ModelConfig, drive
from iris.core.projection import project_to_messages
from iris.core.types import (
    AssistantMessage,
    ExecBudget,
    JournalRecord,
    LlmRequest,
    Principal,
    TextDelta,
    UserMessage,
    UserMessageRecord,
)
from tests.attack.round1.scale.scripts.instrument import CountingConnect
from tests.support import DEFAULT_PRINCIPAL, make_harness

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from iris.adapters.postgres.stream import PgConnection
    from tests.pg.helpers import FakeClock

PRINCIPAL = Principal(tenant_id="tenant-scale", actor_id="actor-scale")


class _CountingRecords:
    """List-like view that counts elements copied by slicing (for O(n^2) checks)."""

    def __init__(self, records: list[JournalRecord]) -> None:
        self._records = records
        self.sliced_elements = 0

    def __iter__(self) -> Iterator[JournalRecord]:
        return iter(self._records)

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, key: slice) -> list[JournalRecord]:
        result = self._records[key]
        self.sliced_elements += len(result)
        return result


def _history_records(units: int) -> list[JournalRecord]:
    records: list[JournalRecord] = []
    for unit in range(units):
        records.append(UserMessageRecord(principal=PRINCIPAL, text=f"history {unit}"))
        records.append(AssistantMessage(text=f"reply {unit}"))
    return records


def test_projection_does_not_copy_the_remaining_records_per_entry() -> None:
    records = _CountingRecords(_history_records(1000))
    messages = project_to_messages(cast("list[JournalRecord]", records), system_prompt="sys")
    assert len(messages) == 2001
    assert records.sliced_elements <= 10 * len(records)


def test_lambda_runtime_wires_a_default_compaction_policy(tmp_path: Path) -> None:
    runtime = build_runtime(
        {
            "IRIS_PG_DSN": "postgresql://iris:iris@127.0.0.1:1/iris",
            "IRIS_MODEL_MODE": "mock",
            "IRIS_AGENT": "examples.sap_agent",
            "IRIS_ARTIFACT_DIR": str(tmp_path / "artifacts"),
            "IRIS_SCHEDULER_MODE": "recording",
        }
    )
    try:
        deps = runtime.drive_deps()
        assert deps.compaction_policy is not None
        assert deps.summarizer is not None
    finally:
        runtime.close()


def test_llm_request_storage_growth_is_not_quadratic() -> None:
    harness = make_harness()
    for turn in range(20):
        harness.model = MockModelClient([chat_response(content=f"reply {turn}")])
        text = f"turn {turn} " + "abcdefghij" * 20
        harness.drive("s", UserMessage(principal=DEFAULT_PRINCIPAL, text=text))
    requests = harness.records_of("s", LlmRequest)
    assert len(requests) == 20
    first_ten = sum(len(canonical_json(record.request)) for record in requests[:10])
    all_twenty = sum(len(canonical_json(record.request)) for record in requests)
    assert all_twenty < 2.5 * first_ten


@pytest.mark.pg
def test_pg_journal_and_stream_reuse_connections(
    connect: Callable[[], PgConnection],
    clock: FakeClock,
) -> None:
    counter = CountingConnect(connect)
    journal = PgJournal(counter, clock=clock.now)
    deps = DriveDeps(
        journal=journal,
        sandbox=FakeSandbox(),
        registry=InMemoryToolRegistry(),
        model=MockModelClient([chat_response(content="ok")]),
        artifacts=InMemoryArtifactStore(),
        clock=clock,
        ids=SeqIdGen(),
        system_prompt="sys",
        model_config=ModelConfig(model="mock/model"),
    )
    outcome = drive(
        "s",
        UserMessage(principal=PRINCIPAL, text="hello"),
        deps,
        ExecBudget(),
    )
    assert outcome.type == "turn.done"
    assert counter.opens <= 2
    stream_counter = CountingConnect(connect)
    sink = PgStreamSink(stream_counter)
    for _ in range(3):
        sink.read("s", 0)
    assert stream_counter.opens <= 1


@pytest.mark.pg
def test_pg_lease_and_append_do_not_amplify_sql_round_trips(
    connect: Callable[[], PgConnection],
    clock: FakeClock,
) -> None:
    counter = CountingConnect(connect)
    journal = PgJournal(counter, clock=clock.now)
    token = journal.acquire_lease("s", 60.0, clock.now())
    acquire_statements = len(counter.log.statements)
    counter.log.clear()
    result = journal.append(
        "s",
        0,
        token,
        "append-1",
        [UserMessageRecord(principal=PRINCIPAL, text="hi")],
        [TextDelta(generation_id="g1", delta="x")],
    )
    append_statements = len(counter.log.statements)
    assert result.offsets == [0]
    assert acquire_statements <= 1
    assert append_statements <= 3


class _LambdaContext:
    """Minimal Lambda context with enough remaining time for one invocation."""

    def get_remaining_time_in_millis(self) -> int:
        return 300_000


def test_handler_maps_db_connection_failure_to_retryable_overload(tmp_path: Path) -> None:
    runtime = build_runtime(
        {
            "IRIS_PG_DSN": "postgresql://iris:iris@127.0.0.1:1/iris",
            "IRIS_MODEL_MODE": "mock",
            "IRIS_AGENT": "examples.sap_agent",
            "IRIS_ARTIFACT_DIR": str(tmp_path / "artifacts"),
            "IRIS_SCHEDULER_MODE": "recording",
        }
    )
    try:
        response = handler(
            {
                "op": "drive",
                "session_id": "s1",
                "input": {
                    "type": "user.message",
                    "principal": {
                        "tenant_id": "tenant-scale",
                        "actor_id": "actor-scale",
                        "scopes": [],
                    },
                    "text": "hello",
                },
            },
            _LambdaContext(),
            runtime=runtime,
        )
    finally:
        runtime.close()
    if response.get("ok") is True:
        outcome = response.get("outcome")
        assert isinstance(outcome, dict)
        assert outcome.get("type") == "session.busy"
    else:
        status = response.get("status")
        assert isinstance(status, int)
        assert status in {429, 503}, response
