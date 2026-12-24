"""Scale sanity: anchored rehydration must touch only the tail, not full history."""

import time
from collections.abc import Callable
from typing import cast

from iris.adapters.postgres.journal import PgJournal
from iris.adapters.postgres.stream import PgConnection
from tests.pg.helpers import (
    FakeClock,
    RecordingConnection,
    compaction,
    user_messages,
)

TOTAL = 10_000
ANCHOR = 9_000
BATCH = 500


def seed_large_session(journal: PgJournal, clock: FakeClock) -> None:
    """Append TOTAL records to s1 with a compaction anchor at ANCHOR."""
    token = journal.acquire_lease("s1", 600, clock.now())
    offset = 0
    while offset < ANCHOR:
        size = min(BATCH, ANCHOR - offset)
        journal.append("s1", offset, token, f"seed-{offset}", user_messages(size))
        offset += size
    journal.append("s1", ANCHOR, token, "anchor", [compaction(up_to=ANCHOR - 1)])
    offset = ANCHOR + 1
    while offset < TOTAL:
        size = min(BATCH, TOTAL - offset)
        journal.append("s1", offset, token, f"seed-{offset}", user_messages(size))
        offset += size


def test_anchored_read_touches_only_the_tail(
    journal: PgJournal,
    connect: Callable[[], PgConnection],
    clock: FakeClock,
) -> None:
    seed_large_session(journal, clock)
    assert journal.read("s1").tail_offset == TOTAL

    recorder = RecordingConnection(connect())
    anchored = PgJournal(
        lambda: cast("PgConnection", recorder),
        clock=clock.now,
        close_connections=False,
    )
    try:
        started = time.perf_counter()
        rehydration = anchored.read_from_latest_compaction("s1")
        elapsed = time.perf_counter() - started
    finally:
        recorder.close()

    assert rehydration.tail_offset == TOTAL
    assert rehydration.compaction is not None
    assert rehydration.compaction.offset == ANCHOR
    assert len(rehydration.records) == TOTAL - ANCHOR - 1
    assert [record.offset for record in rehydration.records][:1] == [ANCHOR + 1]
    journal_queries = [
        (query, params)
        for query, params in recorder.statements
        if isinstance(query, str) and "journal_records" in query
    ]
    assert len(journal_queries) == 1, "anchored rehydration must be a single query"
    query, params = journal_queries[0]
    assert isinstance(query, str)
    assert "latest_compaction_offset" in query
    assert '"offset" >= seg.low' in query
    assert isinstance(params, tuple)
    assert params[0] is True
    assert params[2] == "s1"
    assert elapsed < 2.0


def test_fork_of_large_session_reads_inherited_prefix(
    journal: PgJournal,
    clock: FakeClock,
) -> None:
    seed_large_session(journal, clock)
    journal.fork("s1", TOTAL - 100, "f1")
    page = journal.read("f1")
    assert page.tail_offset == TOTAL - 100
    assert len(page.records) == TOTAL - 100
    assert page.records[-1].offset == TOTAL - 101
    rehydration = journal.read_from_latest_compaction("f1")
    assert rehydration.compaction is not None
    assert rehydration.compaction.offset == ANCHOR
    assert len(rehydration.records) == TOTAL - 100 - ANCHOR - 1
    token = journal.acquire_lease("f1", 60, clock.now())
    result = journal.append("f1", TOTAL - 100, token, "tail", user_messages(2))
    assert result.offsets == [TOTAL - 100, TOTAL - 99]
    assert journal.read("f1").tail_offset == TOTAL - 98
    assert journal.read("s1").tail_offset == TOTAL
