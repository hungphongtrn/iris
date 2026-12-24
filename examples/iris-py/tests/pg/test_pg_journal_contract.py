"""Run the shared Journal contract suite against PgJournal."""

from collections.abc import Callable
from typing import override

import pytest

from iris.adapters.postgres.journal import PgJournal
from iris.adapters.postgres.stream import PgConnection
from tests.contract.journal_contract import JournalContract


class TestPgJournalContract(JournalContract):
    """Postgres must satisfy exactly the same contract as the in-memory journal."""

    @pytest.fixture
    @override
    def journal(self, connect: Callable[[], PgConnection]) -> PgJournal:
        """Fresh schema-scoped journal; the adapter's default (system) clock is used."""
        return PgJournal(connect)
