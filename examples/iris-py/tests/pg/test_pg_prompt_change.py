"""A changed system prompt is read back from Postgres by another connection."""

from collections.abc import Callable
from dataclasses import replace

from iris.adapters.memory import chat_response
from iris.adapters.postgres.journal import PgJournal
from iris.core.loop import drive
from iris.core.types import RuntimeUpdate, TurnDone, UserMessage
from tests.pg.helpers import PgConnection
from tests.support import DEFAULT_PRINCIPAL, make_harness


def test_a_changed_prompt_is_read_back_by_another_connection(
    connect: Callable[[], PgConnection],
) -> None:
    harness = make_harness([chat_response(content=text) for text in ("a", "b", "c")])
    first = PgJournal(connect, clock=harness.clock.now)
    second = PgJournal(connect, clock=harness.clock.now)

    def send(journal: PgJournal, prompt: str | None, text: str) -> str | None:
        harness.system_prompt = prompt
        deps = replace(harness.deps(), journal=journal)
        message = UserMessage(principal=DEFAULT_PRINCIPAL, text=text)
        assert isinstance(drive("s1", message, deps), TurnDone)
        return harness.model.requests[-1].messages[0].content

    assert send(first, "v1", "one") == "v1"
    assert send(second, "v2", "two") == "v2"
    # Naming no prompt leaves only the journal to say which one is in force.
    assert send(first, None, "three") == "v2"
    records = first.read("s1").records
    assert [r.system_prompt for r in records if isinstance(r, RuntimeUpdate)] == ["v2"]
