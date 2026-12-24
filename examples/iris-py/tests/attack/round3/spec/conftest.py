"""A harness over both reference journals."""

import pytest

from iris.adapters.postgres.journal import PgJournal
from tests.support import Harness, make_harness


@pytest.fixture(params=["memory", pytest.param("pg", marks=pytest.mark.pg)])
def harness(request: pytest.FixtureRequest) -> Harness:
    """Harness on InMemoryJournal, then on PgJournal (throwaway schema)."""
    built = make_harness()
    if request.param == "pg":
        built.journal = PgJournal(request.getfixturevalue("connect"), clock=built.clock.now)
    return built
