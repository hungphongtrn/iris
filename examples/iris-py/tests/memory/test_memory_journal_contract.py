"""Run the shared Journal contract suite against InMemoryJournal."""

from datetime import UTC, datetime
from typing import override

import pytest

from iris.adapters.memory import InMemoryJournal
from iris.core.errors import LeaseError
from iris.core.protocols import Journal
from tests.contract.journal_contract import JournalContract


class TestMemoryJournalContract(JournalContract):
    """In-memory Journal must satisfy the same contract as Postgres."""

    @override
    def make_journal(self) -> Journal:
        """Fresh in-memory journal per test."""
        return InMemoryJournal()


def test_negative_lease_ttl_is_rejected_without_creating_the_session() -> None:
    journal = InMemoryJournal()
    with pytest.raises(ValueError, match="ttl"):
        journal.acquire_lease("s1", -0.1, datetime.now(UTC))
    with pytest.raises(LeaseError):
        journal.tail_offset("s1")
