"""Concurrency tests: real threads racing CAS appends and lease acquisition."""

import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

import pytest

from iris.adapters.postgres.journal import PgJournal
from iris.core.errors import ConflictError, LeaseError
from tests.pg.helpers import FakeClock, PgConnection, text_delta, user_message

if TYPE_CHECKING:
    from iris.core.types import AppendResult, LeaseToken


def run_threads(target: Callable[[int], None], count: int) -> float:
    """Start `count` threads gated on one barrier; return elapsed seconds."""
    barrier = threading.Barrier(count)

    def runner(index: int) -> None:
        barrier.wait()
        target(index)

    threads = [threading.Thread(target=runner, args=(index,)) for index in range(count)]
    started = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return time.perf_counter() - started


def test_lease_race_has_exactly_one_winner(
    connect: Callable[[], PgConnection],
    clock: FakeClock,
) -> None:
    journal = PgJournal(connect, clock=clock.now)
    winners: list[LeaseToken] = []
    losers: list[LeaseError] = []

    def contend(_: int) -> None:
        try:
            winners.append(journal.acquire_lease("s1", 60, clock.now()))
        except LeaseError as exc:
            losers.append(exc)

    elapsed = run_threads(contend, 12)
    assert elapsed < 30
    assert len(winners) == 1
    assert len(losers) == 11
    journal.release_lease("s1", winners[0])
    assert journal.acquire_lease("s1", 60, clock.now()) != winners[0]


def test_cas_race_has_exactly_one_writer(
    connect: Callable[[], PgConnection],
    clock: FakeClock,
) -> None:
    journal = PgJournal(connect, clock=clock.now)
    token = journal.acquire_lease("s1", 60, clock.now())
    successes: list[AppendResult] = []
    conflicts: list[ConflictError] = []

    def contend(index: int) -> None:
        try:
            successes.append(
                journal.append("s1", 0, token, f"key-{index}", [user_message(f"t{index}")]),
            )
        except ConflictError as exc:
            conflicts.append(exc)

    elapsed = run_threads(contend, 16)
    assert elapsed < 30
    assert len(successes) == 1
    assert len(conflicts) == 15
    assert successes[0].offsets == [0]
    page = journal.read("s1")
    assert page.tail_offset == 1
    assert [record.offset for record in page.records] == [0]
    for expected in range(1, 6):
        result = journal.append("s1", expected, token, f"seq-{expected}", [user_message("x")])
        assert result.offsets == [expected]
    assert [record.offset for record in journal.read("s1").records] == list(range(6))


def test_concurrent_idempotent_append_writes_once(
    connect: Callable[[], PgConnection],
    clock: FakeClock,
) -> None:
    journal = PgJournal(connect, clock=clock.now)
    token = journal.acquire_lease("s1", 60, clock.now())
    results: list[AppendResult] = []
    errors: list[Exception] = []

    def contend(_: int) -> None:
        try:
            results.append(journal.append("s1", 0, token, "shared", [user_message("same")]))
        except Exception as exc:  # noqa: BLE001 - surfaced by the assertions below
            errors.append(exc)

    elapsed = run_threads(contend, 10)
    assert elapsed < 30
    assert errors == []
    assert len(results) == 10
    assert {result.next_offset for result in results} == {1}
    assert sum(1 for result in results if not result.replayed) == 1
    assert journal.read("s1").tail_offset == 1


def test_concurrent_stream_only_append_with_same_key(
    connect: Callable[[], PgConnection],
    clock: FakeClock,
) -> None:
    journal = PgJournal(connect, clock=clock.now)
    token = journal.acquire_lease("s1", 60, clock.now())
    results: list[AppendResult] = []
    errors: list[Exception] = []

    def contend(_: int) -> None:
        try:
            results.append(journal.append("s1", 0, token, "stream-key", [], [text_delta("hi")]))
        except Exception as exc:  # noqa: BLE001 - surfaced by the assertions below
            errors.append(exc)

    run_threads(contend, 8)
    assert errors == []
    assert len(results) == 8
    assert {result.next_offset for result in results} == {0}
    assert sum(1 for result in results if not result.replayed) == 1
    assert [event.offset for event in journal.read_stream("s1", 0).events] == [0]


def test_expired_lease_is_fenced(
    connect: Callable[[], PgConnection],
    clock: FakeClock,
) -> None:
    journal = PgJournal(connect, clock=clock.now)
    stale = journal.acquire_lease("s1", 5, clock.now())
    clock.advance(10)
    fresh = journal.acquire_lease("s1", 60, clock.now())
    with pytest.raises(LeaseError):
        journal.append("s1", 0, stale, "stale", [user_message("x")])
    with pytest.raises(LeaseError):
        journal.release_lease("s1", stale)
    assert journal.append("s1", 0, fresh, "fresh", [user_message("y")]).next_offset == 1
