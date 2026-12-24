"""Shared test fixtures: isolated Postgres schemas reachable from every test dir."""

import os
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import psycopg
import pytest
from psycopg import sql

from iris.adapters.postgres.journal import PgJournal
from iris.adapters.postgres.schema import migrate
from iris.adapters.postgres.stream import PgStreamSink
from tests.pg.helpers import FakeClock, PgConnection

PG_DSN = os.environ.get("IRIS_PG_DSN", "postgresql://iris:iris@localhost:55432/iris")
"""Postgres DSN; docker compose maps it to localhost:55432."""

PG_TEST_DIR = Path(__file__).resolve().parent / "pg"
"""Directory whose tests are marked `pg` and skipped when Postgres is unreachable."""


def _postgres_reachable() -> bool:
    """Probe the DSN once so unreachable databases turn into skips, not failures."""
    try:
        with psycopg.connect(PG_DSN, connect_timeout=2):
            return True
    except psycopg.OperationalError:
        return False


POSTGRES_AVAILABLE = _postgres_reachable()
"""Whether the configured Postgres accepted a connection at collection time."""


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark tests under tests/pg `pg` and skip them all when Postgres is unreachable."""
    for item in items:
        if PG_TEST_DIR not in Path(str(item.path)).parents:
            continue
        item.add_marker(pytest.mark.pg)
        if not POSTGRES_AVAILABLE:
            item.add_marker(pytest.mark.skip(reason=f"Postgres unreachable at {PG_DSN}"))


@pytest.fixture
def pg_schema() -> Iterator[str]:
    """Create a throwaway schema, migrate it, and drop it afterwards."""
    if not POSTGRES_AVAILABLE:
        pytest.skip(f"Postgres unreachable at {PG_DSN}")
    schema = f"iris_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(PG_DSN) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    try:
        with psycopg.connect(PG_DSN, options=f"-c search_path={schema}") as conn:
            migrate(conn)
        yield schema
    finally:
        with psycopg.connect(PG_DSN) as admin:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@pytest.fixture
def connect(pg_schema: str) -> Callable[[], PgConnection]:
    """Factory opening connections scoped to the test schema."""

    def _connect() -> PgConnection:
        return psycopg.connect(PG_DSN, options=f"-c search_path={pg_schema}")

    return _connect


@pytest.fixture
def clock() -> FakeClock:
    """Deterministic clock shared by a test's journal and assertions."""
    return FakeClock()


@pytest.fixture
def journal(connect: Callable[[], PgConnection], clock: FakeClock) -> PgJournal:
    """PgJournal bound to the test schema and fake clock."""
    return PgJournal(connect, clock=clock.now)


@pytest.fixture
def sink(connect: Callable[[], PgConnection]) -> PgStreamSink:
    """PgStreamSink bound to the test schema."""
    return PgStreamSink(connect)
