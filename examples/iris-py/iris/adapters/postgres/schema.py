"""Schema loading and idempotent migration for the Postgres journal adapter."""

from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from psycopg import Connection

if TYPE_CHECKING:
    from psycopg.abc import QueryNoTemplate

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
"""Location of the DDL applied by migrate()."""


def schema_sql() -> str:
    """Return the DDL text from schema.sql.

    Returns:
        The full, idempotent schema script.
    """
    return SCHEMA_PATH.read_text(encoding="utf-8")


def migrate(conn: Connection[tuple[Any, ...]]) -> None:
    """Apply schema.sql on `conn` inside one transaction (idempotent, safe to re-run).

    Args:
        conn: Open Postgres connection. Its search_path selects the target schema.
    """
    with conn.transaction():
        conn.execute(cast("QueryNoTemplate", schema_sql()))
