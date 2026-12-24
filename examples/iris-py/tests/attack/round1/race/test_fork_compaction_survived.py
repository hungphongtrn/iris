"""R1-RACE survivors: fork, compaction and concurrent appends stay consistent."""

from collections.abc import Callable

import pytest

from iris.adapters.postgres.journal import PgJournal
from iris.core.types import CompactionRecord
from tests.pg.helpers import FakeClock, PgConnection, compaction, user_messages


@pytest.mark.pg
def test_fork_rehydrates_inherited_compaction(
    connect: Callable[[], PgConnection], clock: FakeClock
) -> None:
    journal = PgJournal(connect, clock=clock.now)
    token = journal.acquire_lease("src", 60, clock.now())
    batch = [*user_messages(5, "a"), compaction(4), *user_messages(4, "b")]
    result = journal.append("src", 0, token, "seed", batch)
    assert result.next_offset == 10

    journal.fork("src", 8, "fork-mid")
    rehydration = journal.read_from_latest_compaction("fork-mid")
    assert isinstance(rehydration.compaction, CompactionRecord)
    assert rehydration.compaction.offset == 5
    assert [record.offset for record in rehydration.records] == [6, 7]
    assert rehydration.tail_offset == 8

    journal.fork("src", 5, "fork-before-compaction")
    early = journal.read_from_latest_compaction("fork-before-compaction")
    assert early.compaction is None
    assert [record.offset for record in early.records] == [0, 1, 2, 3, 4]

    # A later append to the source must not disturb the fork's inherited view.
    journal.append("src", 10, token, "later", user_messages(2, "c"))
    inherited = journal.read_from_latest_compaction("fork-mid")
    assert [record.offset for record in inherited.records] == [6, 7]
