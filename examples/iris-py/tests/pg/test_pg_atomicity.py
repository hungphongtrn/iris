"""Outbox atomicity: a failure mid-transaction must leave no trace."""

from collections.abc import Callable

import psycopg
import pytest
from psycopg import sql

from iris.adapters.postgres.journal import PgJournal
from tests.pg.helpers import FakeClock, PgConnection, text_delta, user_message


def install_failing_trigger(conn: PgConnection, table: str) -> None:
    """Make every insert into `table` raise until drop_failing_trigger is called."""
    function = sql.Identifier(f"fail_{table}")
    conn.execute(
        sql.SQL(
            "CREATE FUNCTION {}() RETURNS trigger AS $$"
            " BEGIN RAISE EXCEPTION 'injected failure'; END $$ LANGUAGE plpgsql",
        ).format(function),
    )
    conn.execute(
        sql.SQL("CREATE TRIGGER {} BEFORE INSERT ON {} FOR EACH ROW EXECUTE FUNCTION {}()").format(
            sql.Identifier(f"{table}_fail"),
            sql.Identifier(table),
            function,
        ),
    )
    conn.commit()


def drop_failing_trigger(conn: PgConnection, table: str) -> None:
    """Remove the trigger and function installed for `table`."""
    conn.execute(
        sql.SQL("DROP TRIGGER {} ON {}").format(
            sql.Identifier(f"{table}_fail"),
            sql.Identifier(table),
        ),
    )
    conn.execute(sql.SQL("DROP FUNCTION {}()").format(sql.Identifier(f"fail_{table}")))
    conn.commit()


@pytest.mark.parametrize("table", ["journal_records", "stream_events", "idempotency_keys"])
def test_append_rolls_back_when_insert_fails(
    journal: PgJournal,
    connect: Callable[[], PgConnection],
    clock: FakeClock,
    table: str,
) -> None:
    token = journal.acquire_lease("s1", 60, clock.now())
    with connect() as conn:
        install_failing_trigger(conn, table)
    try:
        with pytest.raises(psycopg.errors.RaiseException, match="injected failure"):
            journal.append("s1", 0, token, "k1", [user_message("a")], [text_delta("x")])
    finally:
        with connect() as conn:
            drop_failing_trigger(conn, table)
    assert journal.read("s1").tail_offset == 0
    assert journal.read_stream("s1", 0).events == []
    result = journal.append("s1", 0, token, "k1", [user_message("a")], [text_delta("x")])
    assert result.next_offset == 1
    assert result.replayed is False
    assert journal.read_stream("s1", 0).next_offset == 1


def test_append_rolls_back_after_records_and_stream_inserted(
    journal: PgJournal,
    connect: Callable[[], PgConnection],
    clock: FakeClock,
) -> None:
    """The last insert (idempotency) failing still rolls back records and outbox rows."""
    token = journal.acquire_lease("s1", 60, clock.now())
    with connect() as conn:
        install_failing_trigger(conn, "idempotency_keys")
    try:
        with pytest.raises(psycopg.errors.RaiseException, match="injected failure"):
            journal.append("s1", 0, token, "k1", [user_message("a"), user_message("b")])
    finally:
        with connect() as conn:
            drop_failing_trigger(conn, "idempotency_keys")
    page = journal.read("s1")
    assert page.tail_offset == 0
    assert page.records == []
