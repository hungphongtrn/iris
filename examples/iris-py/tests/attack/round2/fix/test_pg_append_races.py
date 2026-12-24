"""R2-FIX: races against the merged single-CTE Postgres append.

The round-1 append rewrite folds the CAS, journal insert, outbox insert,
compaction-anchor update and idempotency finalize into one data-modifying CTE.
These tests hammer the two properties the rewrite must keep under concurrency:

* stream-only appends share an expected offset (tail does not move), so every
  concurrent append must still get a distinct, gap-free stream offset;
* record appends at the same expected offset are CAS-serialized: exactly one
  writer wins and no record is lost or duplicated.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import pytest

from iris.adapters.postgres.journal import PgJournal
from iris.core.errors import ConflictError
from iris.core.types import (
    CompactionRecord,
    Manifest,
    TextDelta,
    TurnDoneRecord,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from iris.adapters.postgres.stream import PgConnection
    from tests.pg.helpers import FakeClock

pytestmark = pytest.mark.pg

THREADS = 6
APPENDS_PER_THREAD = 8


def _run_threads(worker: Callable[[int], None], count: int) -> list[BaseException]:
    """Run worker(index) in count threads released together; return exceptions."""
    errors: list[BaseException] = []
    barrier = threading.Barrier(count)

    def wrapped(index: int) -> None:
        barrier.wait()
        try:
            worker(index)
        except BaseException as exc:  # noqa: BLE001  # every thread failure is reported
            errors.append(exc)

    threads = [threading.Thread(target=wrapped, args=(index,)) for index in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not any(thread.is_alive() for thread in threads)
    return errors


def test_concurrent_stream_only_appends_get_distinct_offsets(
    connect: Callable[[], PgConnection],
    clock: FakeClock,
) -> None:
    """Concurrent stream-only appends at one expected offset keep the tail and never collide."""
    journal = PgJournal(connect=connect, clock=clock.now)
    token = journal.acquire_lease("s1", 60.0, clock.now())
    expected = THREADS * APPENDS_PER_THREAD

    def worker(index: int) -> None:
        for turn in range(APPENDS_PER_THREAD):
            journal.append(
                "s1",
                0,
                token,
                f"stream-{index}-{turn}",
                [],
                [TextDelta(generation_id=f"g-{index}-{turn}", delta="x")],
            )

    errors = _run_threads(worker, THREADS)
    assert errors == []
    page = journal.read_stream("s1", 0, limit=expected * 2)
    offsets = [event.offset for event in page.events]
    assert offsets == list(range(expected))
    deltas = [event for event in page.events if isinstance(event, TextDelta)]
    assert len({event.generation_id for event in deltas}) == expected
    assert journal.read("s1").tail_offset == 0


def test_concurrent_record_appends_at_one_offset_have_one_winner(
    connect: Callable[[], PgConnection],
    clock: FakeClock,
) -> None:
    """CAS lets exactly one of N concurrent appends at offset 0 commit."""
    journal = PgJournal(connect=connect, clock=clock.now)
    token = journal.acquire_lease("s1", 60.0, clock.now())

    def worker(index: int) -> None:
        journal.append(
            "s1",
            0,
            token,
            f"record-{index}",
            [TurnDoneRecord(stop_reason="assistant")],
            [TextDelta(generation_id=f"g-{index}", delta="x")],
        )

    errors = _run_threads(worker, THREADS)
    assert len(errors) == THREADS - 1
    assert all(isinstance(error, ConflictError) for error in errors)
    read = journal.read("s1")
    assert read.tail_offset == 1
    assert [record.type for record in read.records] == ["turn.done"]
    page = journal.read_stream("s1", 0, limit=10)
    assert [event.offset for event in page.events] == [0]


def test_compaction_anchor_is_visible_immediately_after_append(
    connect: Callable[[], PgConnection],
    clock: FakeClock,
) -> None:
    """The merged statement advances latest_compaction_offset in the same commit."""
    journal = PgJournal(connect=connect, clock=clock.now)
    token = journal.acquire_lease("s1", 60.0, clock.now())
    journal.append(
        "s1",
        0,
        token,
        "anchor",
        [
            CompactionRecord(
                compacted_up_to_offset=0,
                summary_messages=[],
                manifest_snapshot=Manifest(),
            )
        ],
    )
    journal.append("s1", 1, token, "after", [TurnDoneRecord(stop_reason="assistant")])
    rehydration = journal.read_from_latest_compaction("s1")
    assert rehydration.compaction is not None
    assert rehydration.tail_offset == 2
