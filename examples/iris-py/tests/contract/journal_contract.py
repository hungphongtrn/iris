"""Backend-agnostic Journal contract suite.

Plug a backend in by subclassing :class:`JournalContract` in a pytest module and
implementing :meth:`make_journal` (the subclass name must start with `Test` so
pytest collects the inherited tests)::

    from tests.contract.journal_contract import JournalContract


    class TestPgJournal(JournalContract):
        def make_journal(self) -> Journal:
            return PgJournal(os.environ["IRIS_PG_DSN"])

Each test builds its own journal through the factory fixture, so backends may
allocate fresh schemas/databases per instance. The suite only uses the public
Journal protocol: no adapter internals are referenced.
"""

import contextlib
import threading
import time
from datetime import UTC, datetime
from typing import ClassVar, TypeVar

import pytest

from iris.core.errors import (
    ConflictError,
    IdempotentReplayError,
    LeaseError,
)
from iris.core.protocols import Journal
from iris.core.types import (
    AppendResult,
    ChatMessage,
    ClientStreamEvent,
    CompactionRecord,
    JournalRecord,
    LeaseToken,
    Manifest,
    StepStarted,
    TextDelta,
)

SESSION: str = "contract-session"

RecordT = TypeVar("RecordT", bound=JournalRecord)
EventT = TypeVar("EventT", bound=ClientStreamEvent)


def record(index: int, tool: str = "echo") -> StepStarted:
    """A unique, valid journal record."""
    return StepStarted(step_key=f"run.t0.c{index}", tool=tool, args_hash="h" * 64)


def event(index: int) -> TextDelta:
    """A unique, valid client stream event."""
    return TextDelta(generation_id="g1", delta=f"chunk-{index}")


def text_deltas(events: list[ClientStreamEvent]) -> list[str]:
    """Delta strings of the text events in a stream page (others ignored)."""
    return [item.delta for item in events if isinstance(item, TextDelta)]


class JournalContract:
    """Inherited pytest tests every Journal implementation must pass."""

    session_id: ClassVar[str] = SESSION

    def make_journal(self) -> Journal:
        """Return a fresh Journal instance (override in the backend test module)."""
        raise NotImplementedError

    @pytest.fixture
    def journal(self) -> Journal:
        """Backend instance for one test."""
        return self.make_journal()

    def _lease(self, journal: Journal, ttl_s: float = 3600.0) -> LeaseToken:
        """Acquire a lease on the contract session."""
        return journal.acquire_lease(self.session_id, ttl_s, datetime.now(UTC))

    def _append(  # noqa: PLR0913, PLR0917  # mirrors the Journal.append surface
        self,
        journal: Journal,
        token: LeaseToken,
        offset: int,
        key: str,
        records: list[RecordT] | None = None,
        events: list[EventT] | None = None,
    ) -> AppendResult:
        """Append a small batch at an explicit CAS offset."""
        effective: list[JournalRecord] = [record(offset)]
        if records is not None:
            effective = []
            effective.extend(records)
        stream_events: list[ClientStreamEvent] | None = None
        if events is not None:
            stream_events = []
            stream_events.extend(events)
        return journal.append(self.session_id, offset, token, key, effective, stream_events)

    def test_read_unknown_session_is_empty(self, journal: Journal) -> None:
        read = journal.read("missing")
        assert read.records == []
        assert read.tail_offset == 0
        assert journal.read_from_latest_compaction("missing").records == []
        page = journal.read_stream("missing", 0)
        assert page.events == []
        assert page.closed is False

    def test_append_requires_current_lease(self, journal: Journal) -> None:
        token = self._lease(journal)
        journal.release_lease(self.session_id, token)
        with pytest.raises(LeaseError):
            self._append(journal, token, 0, "after-release")

    def test_second_lease_is_rejected_while_held(self, journal: Journal) -> None:
        self._lease(journal)
        with pytest.raises(LeaseError):
            self._lease(journal)

    def test_stale_lease_token_is_rejected(self, journal: Journal) -> None:
        first = self._lease(journal)
        journal.release_lease(self.session_id, first)
        second = self._lease(journal)
        with pytest.raises(LeaseError):
            self._append(journal, first, 0, "stale")
        assert self._append(journal, second, 0, "fresh").next_offset == 1

    def test_expired_lease_is_rejected(self, journal: Journal) -> None:
        token = self._lease(journal, ttl_s=0.0)
        time.sleep(0.01)
        with pytest.raises(LeaseError):
            self._append(journal, token, 0, "expired")

    def test_release_with_stale_token_raises(self, journal: Journal) -> None:
        first = self._lease(journal)
        journal.release_lease(self.session_id, first)
        with pytest.raises(LeaseError):
            journal.release_lease(self.session_id, first)

    def test_cas_conflict_on_wrong_offset(self, journal: Journal) -> None:
        token = self._lease(journal)
        self._append(journal, token, 0, "one")
        with pytest.raises(ConflictError) as caught:
            self._append(journal, token, 0, "two")
        assert caught.value.expected_offset == 0
        assert caught.value.actual_offset == 1
        assert journal.read(self.session_id).tail_offset == 1

    def test_idempotent_replay_returns_stored_result(self, journal: Journal) -> None:
        token = self._lease(journal)
        first = self._append(journal, token, 0, "same-key", [record(0)], [event(0)])
        replay = self._append(journal, token, 0, "same-key", [record(0)], [event(0)])
        assert replay.replayed is True
        assert replay.offsets == first.offsets
        assert replay.next_offset == first.next_offset
        assert journal.read(self.session_id).tail_offset == 1
        assert len(journal.read_stream(self.session_id, 0).events) == 1

    def test_idempotency_key_with_different_payload_raises(self, journal: Journal) -> None:
        token = self._lease(journal)
        self._append(journal, token, 0, "key", [record(0)])
        with pytest.raises(IdempotentReplayError):
            self._append(journal, token, 1, "key", [record(1)])
        assert journal.read(self.session_id).tail_offset == 1

    def test_empty_records_need_stream_events(self, journal: Journal) -> None:
        token = self._lease(journal)
        with pytest.raises(ValueError, match="at least one record or stream event"):
            journal.append(self.session_id, 0, token, "empty", [])
        result = journal.append(self.session_id, 0, token, "event-only", [], [event(0)])
        assert result.next_offset == 0
        assert [e.type for e in journal.read_stream(self.session_id, 0).events] == ["text.delta"]

    def test_outbox_commits_atomically_with_records(self, journal: Journal) -> None:
        token = self._lease(journal)
        self._append(journal, token, 0, "good", [record(0)], [event(0)])
        with pytest.raises(ConflictError):
            self._append(journal, token, 0, "cas-lost", [record(1)], [event(1)])
        with pytest.raises(IdempotentReplayError):
            self._append(journal, token, 1, "good", [record(2)], [event(2)])
        page = journal.read_stream(self.session_id, 0)
        assert text_deltas(page.events) == ["chunk-0"]
        assert page.next_offset == 1
        assert page.up_to_date is True

    def test_stream_offsets_and_pagination(self, journal: Journal) -> None:
        token = self._lease(journal)
        for index in range(3):
            self._append(journal, token, index, f"k{index}", [record(index)], [event(index)])
        first = journal.read_stream(self.session_id, 0, limit=2)
        assert [e.offset for e in first.events] == [0, 1]
        assert first.next_offset == 2
        second = journal.read_stream(self.session_id, first.next_offset, limit=2)
        assert [e.offset for e in second.events] == [2]
        assert second.up_to_date is True
        assert journal.read_stream(self.session_id, 3).events == []

    def test_fork_inherits_prefix_by_pointer(self, journal: Journal) -> None:
        token = self._lease(journal)
        for index in range(4):
            self._append(journal, token, index, f"k{index}", [record(index)])
        journal.fork(self.session_id, 2, "fork-1")
        forked = journal.read("fork-1")
        assert forked.tail_offset == 2
        assert [r.offset for r in forked.records] == [0, 1]
        fork_token = journal.acquire_lease("fork-1", 60, datetime.now(UTC))
        journal.append("fork-1", 2, fork_token, "fork-append", [record(99)], [event(0)])
        assert [r.offset for r in journal.read("fork-1").records] == [0, 1, 2]
        last = journal.read("fork-1").records[-1]
        assert isinstance(last, StepStarted)
        assert last.step_key == "run.t0.c99"
        # source is unaffected
        assert journal.read(self.session_id).tail_offset == 4
        with pytest.raises(ConflictError):
            journal.fork(self.session_id, 2, "fork-1")
        with pytest.raises(ConflictError):
            journal.fork(self.session_id, 99, "fork-2")

    def test_idempotency_payload_excludes_expected_offset(self, journal: Journal) -> None:
        """The dedupe payload is records + stream events only, not the CAS offset."""
        token = self._lease(journal)
        first = self._append(journal, token, 0, "same-key", [record(0)], [event(0)])
        replay = self._append(journal, token, 7, "same-key", [record(0)], [event(0)])
        assert replay.replayed is True
        assert replay.offsets == first.offsets
        assert journal.read(self.session_id).tail_offset == 1

    def test_fork_of_unknown_source_raises_conflict(self, journal: Journal) -> None:
        """A fork from a missing session is a ConflictError (the fork() failure type)."""
        with pytest.raises(ConflictError):
            journal.fork("missing-session", 0, "fork-unknown")

    def test_forked_stream_starts_at_zero(self, journal: Journal) -> None:
        """A fork inherits journal history but gets a fresh outbox stream."""
        token = self._lease(journal)
        self._append(journal, token, 0, "k0", [record(0)], [event(0)])
        journal.fork(self.session_id, 1, "fork-stream")
        assert journal.read_stream("fork-stream", 0).events == []
        fork_token = journal.acquire_lease("fork-stream", 60, datetime.now(UTC))
        journal.append("fork-stream", 1, fork_token, "k1", [], [event(1)])
        assert [e.offset for e in journal.read_stream("fork-stream", 0).events] == [0]
        assert [e.offset for e in journal.read_stream(self.session_id, 0).events] == [0]

    def test_stream_only_appends_do_not_move_tail(self, journal: Journal) -> None:
        """Stream-only appends keep the journal tail and extend the outbox."""
        token = self._lease(journal)
        self._append(journal, token, 0, "rec", [record(0)])
        first = journal.append(self.session_id, 1, token, "s1", [], [event(0)])
        second = journal.append(self.session_id, 1, token, "s2", [], [event(1)])
        assert first.next_offset == 1
        assert second.next_offset == 1
        assert journal.read(self.session_id).tail_offset == 1
        assert [e.offset for e in journal.read_stream(self.session_id, 0).events] == [0, 1]

    def test_stream_page_up_to_date_at_exact_limit(self, journal: Journal) -> None:
        """A full page with nothing after it is still up to date."""
        token = self._lease(journal)
        for index in range(2):
            self._append(journal, token, index, f"k{index}", [record(index)], [event(index)])
        page = journal.read_stream(self.session_id, 0, limit=2)
        assert len(page.events) == 2
        assert page.up_to_date is True

    def test_compaction_anchored_read(self, journal: Journal) -> None:
        token = self._lease(journal)
        for index in range(4):
            self._append(journal, token, index, f"k{index}", [record(index)])
        compaction = CompactionRecord(
            compacted_up_to_offset=3,
            summary_messages=[ChatMessage(role="assistant", content="summary")],
            manifest_snapshot=Manifest(),
        )
        journal.append(self.session_id, 4, token, "compaction", [compaction])
        self._append(journal, token, 5, "after", [record(10)])
        rehydration = journal.read_from_latest_compaction(self.session_id)
        assert rehydration.compaction is not None
        assert rehydration.compaction.offset == 4
        assert [r.offset for r in rehydration.records] == [5]
        assert rehydration.tail_offset == 6
        # fork at an offset after the compaction inherits it
        journal.fork(self.session_id, 6, "fork-compacted")
        inherited = journal.read_from_latest_compaction("fork-compacted")
        assert inherited.compaction is not None
        assert inherited.compaction.offset == 4
        # fork before the compaction does not see it
        journal.fork(self.session_id, 4, "fork-before")
        assert journal.read_from_latest_compaction("fork-before").compaction is None

    def test_replay_requires_current_lease(self, journal: Journal) -> None:
        """A released/stale lease cannot replay a stored idempotency result."""
        token = self._lease(journal)
        first = self._append(journal, token, 0, "replay-key", [record(0)], [event(0)])
        replay = self._append(journal, token, 0, "replay-key", [record(0)], [event(0)])
        assert replay.replayed is True
        assert replay.next_offset == first.next_offset
        journal.release_lease(self.session_id, token)
        with pytest.raises(LeaseError):
            self._append(journal, token, 0, "replay-key", [record(0)], [event(0)])
        assert journal.read(self.session_id).tail_offset == 1
        assert len(journal.read_stream(self.session_id, 0).events) == 1

    def test_replay_with_newer_lease_token_rejects_stale_worker(self, journal: Journal) -> None:
        """After another worker takes the lease, an old token cannot replay."""
        stale = self._lease(journal)
        first = self._append(journal, stale, 0, "replay-key", [record(0)], [event(0)])
        assert first.replayed is False
        journal.release_lease(self.session_id, stale)
        fresh = self._lease(journal)
        with pytest.raises(LeaseError):
            self._append(journal, stale, 0, "replay-key", [record(0)], [event(0)])
        with pytest.raises(LeaseError):
            self._append(journal, stale, 0, "replay-key", [record(1)], [event(1)])
        replay = self._append(journal, fresh, 0, "replay-key", [record(0)], [event(0)])
        assert replay.replayed is True
        assert journal.read(self.session_id).tail_offset == 1
        assert len(journal.read_stream(self.session_id, 0).events) == 1

    def test_expired_lease_cannot_replay(self, journal: Journal) -> None:
        """A lease that expired after the commit cannot replay its key."""
        token = self._lease(journal, ttl_s=0.05)
        first = self._append(journal, token, 0, "replay-key", [record(0)], [event(0)])
        assert first.replayed is False
        time.sleep(0.06)
        with pytest.raises(LeaseError):
            self._append(journal, token, 0, "replay-key", [record(0)], [event(0)])
        assert journal.read(self.session_id).tail_offset == 1
        assert len(journal.read_stream(self.session_id, 0).events) == 1

    def test_concurrent_appends_from_threads(self, journal: Journal) -> None:
        successes: list[int] = []
        failures: list[Exception] = []
        lock = threading.Lock()
        barrier = threading.Barrier(6)

        def worker(index: int) -> None:
            barrier.wait()
            for _ in range(100):
                try:
                    token = journal.acquire_lease(self.session_id, 3600, datetime.now(UTC))
                except LeaseError:
                    time.sleep(0.001)
                    continue
                try:
                    offset = journal.read(self.session_id).tail_offset
                    journal.append(
                        self.session_id,
                        offset,
                        token,
                        f"thread-{index}-{offset}",
                        [StepStarted(step_key=f"thread-{index}", tool="t", args_hash="h")],
                        [event(index)],
                    )
                except (ConflictError, LeaseError):
                    continue
                else:
                    with lock:
                        successes.append(index)
                    return
                finally:
                    with contextlib.suppress(LeaseError):
                        journal.release_lease(self.session_id, token)
            with lock:
                failures.append(RuntimeError(f"worker {index} gave up"))

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not failures
        records = journal.read(self.session_id).records
        assert [r.offset for r in records] == list(range(len(records)))
        assert len(records) == len(successes)
        step_keys = [record.step_key for record in records if isinstance(record, StepStarted)]
        assert len(set(step_keys)) == len(records)
        assert len(journal.read_stream(self.session_id, 0).events) == len(records)
