"""R1-ABUSE-02/03: NUL and lone surrogates must be rejected cleanly.

The data model is a tagged JSON union (SPEC 2) and every string field is text.
JSON permits \\u0000 inside a string, and Python's json module also accepts
escaped lone surrogates; Postgres jsonb/text reject both. A single
attacker-supplied character must therefore produce a typed contract rejection
(ValidationError, mapped to a 400 at the edge) instead of an uncaught adapter
exception (which the Lambda handler would map to a 500).
"""

import pytest
from pydantic import ValidationError

from iris.adapters.postgres.journal import PgJournal
from iris.core.types import Principal, UserMessage, UserMessageRecord
from tests.pg.helpers import FakeClock
from tests.support import DEFAULT_PRINCIPAL, make_harness

pytestmark = pytest.mark.pg

PRINCIPAL = Principal(tenant_id="tenant-1", actor_id="actor-1")


def _append_or_reject(journal: PgJournal, clock: FakeClock, text: str) -> None:
    """Append unsafe text, accepting a typed contract rejection as the clean outcome."""
    try:
        _append_text(journal, clock, text)
    except ValidationError:
        return
    record = journal.read("s").records[0]
    assert isinstance(record, UserMessageRecord)
    assert record.text == text


def _append_text(journal: PgJournal, clock: FakeClock, text: str) -> None:
    """Append one user.message record with the given text at offset 0."""
    token = journal.acquire_lease("s", 60, clock.now())
    journal.append(
        "s",
        0,
        token,
        "k",
        [UserMessageRecord(principal=PRINCIPAL, text=text)],
    )


def test_nul_in_user_text_is_stored_or_rejected_cleanly(
    journal: PgJournal, clock: FakeClock
) -> None:
    """A NUL inside user text is stored or rejected with a typed error, never a crash."""
    _append_or_reject(journal, clock, "before\u0000after")


def test_nul_in_session_id_is_stored_or_rejected_cleanly(journal: PgJournal) -> None:
    """A NUL in an opaque session id is rejected cleanly at the drive boundary."""
    harness = make_harness(journal=journal)
    with pytest.raises(ValidationError):
        harness.drive("s\u0000x", UserMessage(principal=DEFAULT_PRINCIPAL, text="go"))


def test_lone_surrogate_in_user_text_is_stored_or_rejected_cleanly(
    journal: PgJournal, clock: FakeClock
) -> None:
    """A JSON-escaped lone surrogate is stored or rejected with a typed error."""
    _append_or_reject(journal, clock, "before\ud800after")
