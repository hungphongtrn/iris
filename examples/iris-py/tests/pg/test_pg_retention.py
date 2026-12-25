"""Retention helpers prune outbox events and idempotency keys by horizon."""

from collections.abc import Callable
from datetime import timedelta

import pytest

from iris.adapters.postgres import retention
from iris.adapters.postgres.journal import PgJournal
from iris.adapters.postgres.retention import RetentionCounts
from iris.core.errors import StreamPositionGoneError
from tests.pg.helpers import FakeClock, PgConnection, text_delta, user_message


def test_journal_prune_expired_removes_only_old_derived_rows(
    journal: PgJournal,
    clock: FakeClock,
) -> None:
    token = journal.acquire_lease("s1", 60, clock.now())
    journal.append("s1", 0, token, "old", [user_message("old")], [text_delta("old")])
    old_time = clock.now()
    clock.advance(10)
    journal.append("s1", 1, token, "new", [user_message("new")], [text_delta("new")])
    cutoff = old_time + timedelta(seconds=5)
    counts = journal.prune_expired(cutoff)
    assert counts == RetentionCounts(stream_events=1, idempotency_keys=1)
    assert counts.total == 2
    # Journal records are append-only and never pruned.
    assert journal.read("s1").tail_offset == 2
    assert len(journal.read("s1").records) == 2
    with pytest.raises(StreamPositionGoneError) as gone:
        journal.read_stream("s1", 0)
    assert gone.value.earliest_offset == 1
    page = journal.read_stream("s1", 1)
    assert [event.offset for event in page.events] == [1]


def test_prune_deletes_only_a_prefix_when_a_worker_clock_is_behind(
    journal: PgJournal,
    clock: FakeClock,
) -> None:
    token = journal.acquire_lease("s1", 60, clock.now())
    old = journal.acquire_lease("all-old", 60, clock.now())
    journal.append("all-old", 0, old, "k", [], [text_delta("x")])
    cutoff = clock.now() + timedelta(seconds=5)
    # Offsets 0 and 2 are written before the cutoff, 1 and 3 after it.
    for offset, seconds in enumerate((0, 10, -10, 10)):
        clock.advance(seconds)
        journal.append("s1", 0, token, f"k{offset}", [], [text_delta(str(offset))])
    assert journal.prune_outbox(cutoff) == 2
    page = journal.read_stream("s1", 1)
    assert [event.offset for event in page.events] == [1, 2, 3]
    with pytest.raises(StreamPositionGoneError) as gone:
        journal.read_stream("all-old", 0)
    assert gone.value.earliest_offset == 1


def test_retention_helpers_validate_cutoff_and_prune_individually(
    connect: Callable[[], PgConnection],
    journal: PgJournal,
    clock: FakeClock,
) -> None:
    token = journal.acquire_lease("s1", 60, clock.now())
    journal.append("s1", 0, token, "k1", [user_message("m1")], [text_delta("a")])
    old_time = clock.now()
    clock.advance(5)
    journal.append("s1", 1, token, "k2", [user_message("m2")], [text_delta("b")])
    cutoff = old_time + timedelta(seconds=1)
    with connect() as conn, pytest.raises(ValueError, match="timezone-aware"):
        retention.prune_expired(conn, old_time.replace(tzinfo=None))
    with connect() as conn:
        assert retention.prune_outbox(conn, cutoff) == 1
        assert retention.prune_outbox(conn, cutoff) == 0
        assert retention.prune_idempotency_keys(conn, cutoff) == 1
        rows = conn.execute(
            "SELECT (SELECT count(*) FROM stream_events),"
            " (SELECT count(*) FROM idempotency_keys),"
            " (SELECT count(*) FROM journal_records)"
        ).fetchone()
    assert rows is not None
    assert rows == (1, 1, 2)
    clock.advance(10)
    assert journal.prune_outbox(clock.now()) == 1
    assert journal.prune_idempotency_keys(clock.now()) == 1
    with connect() as conn:
        remaining = conn.execute(
            "SELECT (SELECT count(*) FROM stream_events), (SELECT count(*) FROM idempotency_keys)"
        ).fetchone()
    assert remaining == (0, 0)


def test_a_read_stops_before_a_hole_left_by_an_earlier_prune(
    connect: Callable[[], PgConnection],
    journal: PgJournal,
    clock: FakeClock,
) -> None:
    token = journal.acquire_lease("s1", 60, clock.now())
    journal.append("s1", 0, token, "k", [], [text_delta(str(n)) for n in range(4)])
    with connect() as conn:
        conn.execute("""DELETE FROM stream_events WHERE stream_id = 's1' AND "offset" = 1""")
    page = journal.read_stream("s1", 0)
    assert [event.offset for event in page.events] == [0]
    assert (page.next_offset, page.up_to_date) == (1, False)
    with pytest.raises(StreamPositionGoneError) as gone:
        journal.read_stream("s1", 1)
    assert gone.value.earliest_offset == 2
    page = journal.read_stream("s1", 2)
    assert [event.offset for event in page.events] == [2, 3]
    assert page.up_to_date
