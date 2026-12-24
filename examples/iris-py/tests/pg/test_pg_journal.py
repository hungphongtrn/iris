"""Unit tests for PgJournal: lease, CAS append, idempotency, outbox, compaction, fork."""

from collections.abc import Callable

import pytest

from iris.adapters.postgres.journal import PgJournal
from iris.adapters.postgres.schema import migrate
from iris.adapters.postgres.stream import PgStreamSink
from iris.core.errors import ConflictError, IdempotentReplayError, LeaseError
from iris.core.types import (
    AppendResult,
    CompactionRecord,
    LeaseToken,
    UserMessageRecord,
    format_timestamp,
)
from tests.pg.helpers import (
    FakeClock,
    PgConnection,
    compaction,
    text_delta,
    user_message,
    user_messages,
)


def acquire(
    journal: PgJournal,
    clock: FakeClock,
    session: str = "s1",
    ttl: float = 60.0,
) -> LeaseToken:
    """Acquire a lease at the fake clock's current time."""
    return journal.acquire_lease(session, ttl, clock.now())


def test_acquire_release_reacquire(journal: PgJournal, clock: FakeClock) -> None:
    first = acquire(journal, clock)
    with pytest.raises(LeaseError):
        acquire(journal, clock)
    journal.release_lease("s1", first)
    with pytest.raises(LeaseError):
        journal.release_lease("s1", first)
    second = acquire(journal, clock)
    assert second != first


def test_acquire_after_expiry_and_epoch_growth(journal: PgJournal, clock: FakeClock) -> None:
    first = acquire(journal, clock, ttl=5)
    clock.advance(5)  # exactly at expiry: expired
    second = acquire(journal, clock)
    assert second != first
    with pytest.raises(LeaseError):
        journal.release_lease("s1", first)


def test_append_and_read(journal: PgJournal, clock: FakeClock) -> None:
    token = acquire(journal, clock)
    result = journal.append("s1", 0, token, "k1", user_messages(2))
    assert result == AppendResult(next_offset=2, offsets=[0, 1], replayed=False)
    page = journal.read("s1")
    assert page.tail_offset == 2
    assert [record.offset for record in page.records] == [0, 1]
    assert all(isinstance(record, UserMessageRecord) for record in page.records)
    assert page.records[0].ts == format_timestamp(clock.now())
    tail_page = journal.read("s1", from_offset=1)
    assert [record.offset for record in tail_page.records] == [1]


def test_read_past_tail(journal: PgJournal, clock: FakeClock) -> None:
    token = acquire(journal, clock)
    journal.append("s1", 0, token, "k1", user_messages(2))
    page = journal.read("s1", from_offset=5)
    assert page.records == []
    assert page.tail_offset == 2


def test_append_beyond_tail_conflicts(journal: PgJournal, clock: FakeClock) -> None:
    token = acquire(journal, clock)
    journal.append("s1", 0, token, "k1", user_messages(2))
    with pytest.raises(ConflictError) as info:
        journal.append("s1", 5, token, "k2", user_messages(1))
    assert info.value.expected_offset == 5
    assert info.value.actual_offset == 2


def test_lease_epoch_increments(
    journal: PgJournal,
    connect: Callable[[], PgConnection],
    clock: FakeClock,
) -> None:
    first = acquire(journal, clock)
    journal.release_lease("s1", first)
    acquire(journal, clock)
    with connect() as conn:
        row = conn.execute("SELECT lease_epoch FROM sessions WHERE session_id = 's1'").fetchone()
    assert row is not None
    assert row[0] == 2


def test_fork_stream_starts_fresh(journal: PgJournal, clock: FakeClock) -> None:
    token = acquire(journal, clock)
    journal.append("s1", 0, token, "k1", user_messages(2), [text_delta("a")])
    journal.fork("s1", 2, "f1")
    assert journal.read_stream("f1", 0).events == []
    fork_token = acquire(journal, clock, session="f1")
    journal.append("f1", 2, fork_token, "k2", user_messages(1), [text_delta("b")])
    assert [event.offset for event in journal.read_stream("f1", 0).events] == [0]
    assert [event.offset for event in journal.read_stream("s1", 0).events] == [0]


def test_read_stream_rejects_bad_limit(journal: PgJournal) -> None:
    with pytest.raises(ValueError, match="limit"):
        journal.read_stream("s1", 0, limit=0)
    with pytest.raises(ValueError, match="non-negative"):
        journal.read_stream("s1", -1)


def test_read_unknown_session(journal: PgJournal) -> None:
    page = journal.read("missing")
    assert page.records == []
    assert page.tail_offset == 0


def test_append_conflict_reports_actual_tail(journal: PgJournal, clock: FakeClock) -> None:
    token = acquire(journal, clock)
    journal.append("s1", 0, token, "k1", user_messages(2))
    with pytest.raises(ConflictError) as info:
        journal.append("s1", 0, token, "k2", user_messages(1))
    assert info.value.expected_offset == 0
    assert info.value.actual_offset == 2
    assert journal.read("s1").tail_offset == 2


def test_append_requires_current_lease(journal: PgJournal, clock: FakeClock) -> None:
    with pytest.raises(LeaseError):
        journal.append("s1", 0, LeaseToken("bogus"), "k1", user_messages(1))
    token = acquire(journal, clock)
    with pytest.raises(LeaseError):
        journal.append("s1", 0, LeaseToken("bogus"), "k1", user_messages(1))
    clock.advance(61)
    with pytest.raises(LeaseError):
        journal.append("s1", 0, token, "k1", user_messages(1))


def test_idempotent_replay(journal: PgJournal, clock: FakeClock) -> None:
    token = acquire(journal, clock)
    first = journal.append("s1", 0, token, "key", user_messages(2))
    replay = journal.append("s1", 0, token, "key", user_messages(2))
    assert replay.replayed is True
    assert replay.next_offset == first.next_offset
    assert replay.offsets == first.offsets
    assert journal.read("s1").tail_offset == 2


def test_idempotent_key_conflict(journal: PgJournal, clock: FakeClock) -> None:
    token = acquire(journal, clock)
    journal.append("s1", 0, token, "key", [user_message("first")])
    with pytest.raises(IdempotentReplayError):
        journal.append("s1", 1, token, "key", [user_message("second")])
    # Same key + same records replays even if the caller recomputed expected_offset.
    assert journal.append("s1", 1, token, "key", [user_message("first")]).replayed is True
    assert journal.read("s1").tail_offset == 1


def test_append_rejects_empty_payload(journal: PgJournal, clock: FakeClock) -> None:
    token = acquire(journal, clock)
    with pytest.raises(ValueError, match="at least one"):
        journal.append("s1", 0, token, "k1", [])


def test_stream_only_append(journal: PgJournal, clock: FakeClock) -> None:
    token = acquire(journal, clock)
    result = journal.append("s1", 0, token, "k1", [], [text_delta("hi")])
    assert result.next_offset == 0
    assert result.offsets == []
    page = journal.read_stream("s1", 0)
    assert [event.offset for event in page.events] == [0]
    assert page.next_offset == 1
    assert page.up_to_date is True
    assert page.closed is False


def test_stream_offsets_are_consecutive_across_appends(
    journal: PgJournal,
    clock: FakeClock,
) -> None:
    token = acquire(journal, clock)
    journal.append("s1", 0, token, "k1", user_messages(1), [text_delta("a"), text_delta("b")])
    journal.append("s1", 1, token, "k2", user_messages(1), [text_delta("c")])
    first_page = journal.read_stream("s1", 0, limit=2)
    assert [event.offset for event in first_page.events] == [0, 1]
    assert first_page.next_offset == 2
    assert first_page.up_to_date is False
    second_page = journal.read_stream("s1", first_page.next_offset)
    assert [event.offset for event in second_page.events] == [2]
    assert second_page.up_to_date is True
    empty_page = journal.read_stream("s1", 10)
    assert empty_page.events == []
    assert empty_page.next_offset == 10
    assert empty_page.up_to_date is True


def test_stream_sink_reads_same_outbox(
    journal: PgJournal,
    sink: PgStreamSink,
    clock: FakeClock,
) -> None:
    token = acquire(journal, clock)
    journal.append("s1", 0, token, "k1", user_messages(1), [text_delta("a"), text_delta("b")])
    from_sink = sink.read("s1", 0)
    from_journal = journal.read_stream("s1", 0)
    assert [event.offset for event in from_sink.events] == [0, 1]
    assert [event.offset for event in from_journal.events] == [0, 1]
    assert from_sink.next_offset == from_journal.next_offset
    assert sink.read("unknown", 0).events == []


def test_read_from_latest_compaction(journal: PgJournal, clock: FakeClock) -> None:
    token = acquire(journal, clock)
    journal.append("s1", 0, token, "k1", user_messages(2))
    journal.append("s1", 2, token, "k2", [compaction(up_to=1)])
    journal.append("s1", 3, token, "k3", user_messages(2))
    rehydration = journal.read_from_latest_compaction("s1")
    anchor = rehydration.compaction
    assert isinstance(anchor, CompactionRecord)
    assert anchor.offset == 2
    assert [record.offset for record in rehydration.records] == [3, 4]
    assert rehydration.tail_offset == 5


def test_read_from_latest_compaction_without_anchor(
    journal: PgJournal,
    clock: FakeClock,
) -> None:
    token = acquire(journal, clock)
    journal.append("s1", 0, token, "k1", user_messages(2))
    rehydration = journal.read_from_latest_compaction("s1")
    assert rehydration.compaction is None
    assert [record.offset for record in rehydration.records] == [0, 1]
    assert rehydration.tail_offset == 2
    assert journal.read_from_latest_compaction("missing").compaction is None


def test_multiple_compactions_use_latest(journal: PgJournal, clock: FakeClock) -> None:
    token = acquire(journal, clock)
    journal.append("s1", 0, token, "k1", [compaction(up_to=-1)])
    journal.append("s1", 1, token, "k2", user_messages(1))
    journal.append("s1", 2, token, "k3", [compaction(up_to=1)])
    rehydration = journal.read_from_latest_compaction("s1")
    anchor = rehydration.compaction
    assert isinstance(anchor, CompactionRecord)
    assert anchor.offset == 2
    assert rehydration.records == []


def test_fork_reads_inherited_prefix(journal: PgJournal, clock: FakeClock) -> None:
    token = acquire(journal, clock)
    journal.append("s1", 0, token, "k1", user_messages(5))
    journal.fork("s1", 4, "f1")
    forked = journal.read("f1")
    assert forked.tail_offset == 4
    assert [record.offset for record in forked.records] == [0, 1, 2, 3]
    fork_token = acquire(journal, clock, session="f1")
    journal.append("f1", 4, fork_token, "k2", user_messages(1))
    assert [record.offset for record in journal.read("f1").records] == [0, 1, 2, 3, 4]
    assert journal.read("s1").tail_offset == 5


def test_fork_at_zero_is_empty(journal: PgJournal, clock: FakeClock) -> None:
    token = acquire(journal, clock)
    journal.append("s1", 0, token, "k1", user_messages(3))
    journal.fork("s1", 0, "f0")
    assert journal.read("f0").records == []
    assert journal.read("f0").tail_offset == 0


def test_fork_of_fork(journal: PgJournal, clock: FakeClock) -> None:
    token = acquire(journal, clock)
    journal.append("s1", 0, token, "k1", user_messages(5))
    journal.fork("s1", 4, "f1")
    journal.fork("f1", 2, "f2")
    assert [record.offset for record in journal.read("f2").records] == [0, 1]
    token2 = acquire(journal, clock, session="f2")
    journal.append("f2", 2, token2, "k2", user_messages(1))
    page = journal.read("f2")
    assert page.tail_offset == 3
    assert [record.offset for record in page.records] == [0, 1, 2]
    appended = page.records[2]
    assert isinstance(appended, UserMessageRecord)
    assert appended.text == "m0"


def test_fork_offset_out_of_range(journal: PgJournal, clock: FakeClock) -> None:
    token = acquire(journal, clock)
    journal.append("s1", 0, token, "k1", user_messages(2))
    with pytest.raises(ConflictError):
        journal.fork("s1", 3, "f1")
    with pytest.raises(ConflictError):
        journal.fork("missing", 0, "f1")
    journal.fork("s1", 2, "f1")
    with pytest.raises(ConflictError):
        journal.fork("s1", 1, "f1")


def test_fork_inherits_compaction_anchor(journal: PgJournal, clock: FakeClock) -> None:
    token = acquire(journal, clock)
    journal.append("s1", 0, token, "k1", user_messages(5))
    journal.append("s1", 5, token, "k2", [compaction(up_to=4)])
    journal.append("s1", 6, token, "k3", user_messages(4))
    journal.fork("s1", 8, "f1")
    rehydration = journal.read_from_latest_compaction("f1")
    anchor = rehydration.compaction
    assert isinstance(anchor, CompactionRecord)
    assert anchor.offset == 5
    assert [record.offset for record in rehydration.records] == [6, 7]
    journal.fork("s1", 5, "f2")
    assert journal.read_from_latest_compaction("f2").compaction is None
    assert journal.read_from_latest_compaction("f2").tail_offset == 5


def test_fork_does_not_copy_rows(
    journal: PgJournal,
    connect: Callable[[], PgConnection],
    clock: FakeClock,
) -> None:
    token = acquire(journal, clock)
    journal.append("s1", 0, token, "k1", user_messages(5))
    journal.fork("s1", 5, "f1")
    with connect() as conn:
        local_rows = conn.execute(
            "SELECT count(*) FROM journal_records WHERE session_id = 'f1'",
        ).fetchone()
    assert local_rows is not None
    assert local_rows[0] == 0


def test_migrate_is_idempotent(connect: Callable[[], PgConnection]) -> None:
    with connect() as conn:
        migrate(conn)
        migrate(conn)
