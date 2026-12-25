"""Run spec/conformance/journal.json against the in-memory and Postgres journals.

The vectors are language-neutral (format described in journal.md); this module is
the Python runner. Each vector gets session ids unique to its run, a deterministic
clock injected into the journal under test, and one fresh journal per backend.
"""

import json
import re
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import jsonschema
import pytest
from jsonschema.protocols import Validator

from iris.adapters.memory import InMemoryJournal
from iris.adapters.postgres.journal import PgJournal
from iris.core.errors import (
    ConflictError,
    IdempotentReplayError,
    LeaseError,
    StreamPositionGoneError,
)
from iris.core.protocols import Journal
from iris.core.types import (
    ClientStreamEvent,
    JournalRecord,
    LeaseToken,
    parse_record,
    parse_stream_event,
)
from tests.pg.helpers import FakeClock, PgConnection

SPEC_DIR = Path(__file__).resolve().parents[4] / "spec"
VECTORS_PATH = SPEC_DIR / "conformance" / "journal.json"
SCHEMA_PATH = SPEC_DIR / "schema.json"

_DOC: dict[str, Any] = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))
VECTORS: list[dict[str, Any]] = _DOC["vectors"]
VECTOR_IDS = [vector["id"] for vector in VECTORS]

_OPS = {
    "acquire_lease",
    "release_lease",
    "append",
    "read",
    "read_stream",
    "read_from_latest_compaction",
    "fork",
    "advance_clock",
    "request_cancel",
    "cancel_requested",
    "delete_stream_events",
}


def _error_code(exc: Exception) -> str | None:
    """Portable error code for a journal exception (None when not a journal error)."""
    if isinstance(exc, LeaseError):
        return "lease_error"
    if isinstance(exc, ConflictError):
        return "conflict"
    if isinstance(exc, IdempotentReplayError):
        return "idempotent_replay_mismatch"
    if isinstance(exc, StreamPositionGoneError):
        return exc.code
    if isinstance(exc, ValueError):
        return "invalid_argument"
    return None


def _matches(expected: object, actual: object, path: str) -> None:
    """Assert `actual` contains `expected`: objects by subset, arrays and scalars exactly."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: expected object, got {actual!r}"
        expected_map = cast("dict[str, object]", expected)
        actual_map = cast("dict[str, object]", actual)
        for key, value in expected_map.items():
            assert key in actual_map, f"{path}.{key}: missing in {actual_map!r}"
            _matches(value, actual_map[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list), f"{path}: expected array, got {actual!r}"
        expected_list = cast("list[object]", expected)
        actual_list = cast("list[object]", actual)
        assert len(expected_list) == len(actual_list), (
            f"{path}: expected {len(expected_list)} items, got {len(actual_list)}: {actual_list!r}"
        )
        for index, (want, got) in enumerate(zip(expected_list, actual_list, strict=True)):
            _matches(want, got, f"{path}[{index}]")
    else:
        assert expected == actual, f"{path}: expected {expected!r}, got {actual!r}"
        assert type(expected) is type(actual), f"{path}: type of {expected!r} != {actual!r}"


def _validators() -> tuple[Validator, Validator]:
    """Validators for journal records and client stream events from schema.json."""
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    defs = schema["$defs"]
    record = jsonschema.Draft202012Validator({"$ref": "#/$defs/JournalRecord", "$defs": defs})
    event = jsonschema.Draft202012Validator({"$ref": "#/$defs/ClientStreamEvent", "$defs": defs})
    return record, event


class _Run:
    """State of one vector execution against one journal."""

    def __init__(
        self,
        journal: Journal,
        clock: FakeClock,
        prefix: str,
        delete_stream_events: Callable[[str, int], None],
    ) -> None:
        self.journal = journal
        self.delete_stream_events = delete_stream_events
        self.clock = clock
        self.prefix = prefix
        self.tokens: dict[str, LeaseToken] = {}

    def sid(self, name: str) -> str:
        """Unique session id for a vector-local session name."""
        return f"{self.prefix}-{name}"

    def dispatch(self, step: dict[str, Any]) -> object:
        """Execute one operation and return its JSON-shaped result (None when unit)."""
        handler = getattr(self, f"_op_{step['op']}", None)
        assert handler is not None, f"unknown op {step['op']!r}"
        return handler(step)

    def _op_acquire_lease(self, step: dict[str, Any]) -> None:
        token = self.journal.acquire_lease(
            self.sid(step["session"]), step["ttl_s"], self.clock.now()
        )
        if "bind" in step:
            self.tokens[step["bind"]] = token

    def _op_release_lease(self, step: dict[str, Any]) -> None:
        self.journal.release_lease(self.sid(step["session"]), self.tokens[step["token"]])

    def _op_append(self, step: dict[str, Any]) -> object:
        records: list[JournalRecord] = [parse_record(r) for r in step["records"]]
        events: list[ClientStreamEvent] | None = None
        if "stream_events" in step:
            events = [parse_stream_event(e) for e in step["stream_events"]]
        result = self.journal.append(
            self.sid(step["session"]),
            step["expected_offset"],
            self.tokens[step["token"]],
            step["idempotency_key"],
            records,
            events,
        )
        return result.model_dump(mode="json")

    def _op_read(self, step: dict[str, Any]) -> object:
        read = self.journal.read(self.sid(step["session"]), step.get("from_offset", 0))
        return read.model_dump(mode="json")

    def _op_read_from_latest_compaction(self, step: dict[str, Any]) -> object:
        rehydration = self.journal.read_from_latest_compaction(self.sid(step["session"]))
        return rehydration.model_dump(mode="json")

    def _op_read_stream(self, step: dict[str, Any]) -> object:
        page = self.journal.read_stream(
            self.sid(step["session"]), step["offset"], step.get("limit", 100)
        )
        return page.model_dump(mode="json")

    def _op_fork(self, step: dict[str, Any]) -> None:
        self.journal.fork(
            self.sid(step["source"]), step["at_offset"], self.sid(step["new_session"])
        )

    def _op_request_cancel(self, step: dict[str, Any]) -> None:
        self.journal.request_cancel(self.sid(step["session"]), step["run_id"])

    def _op_cancel_requested(self, step: dict[str, Any]) -> object:
        requested = self.journal.cancel_requested(self.sid(step["session"]), step["run_id"])
        return {"requested": requested}

    def _op_delete_stream_events(self, step: dict[str, Any]) -> None:
        self.delete_stream_events(self.sid(step["session"]), step["before_offset"])

    def _op_advance_clock(self, step: dict[str, Any]) -> None:
        self.clock.advance(step["seconds"])


def _check_vector_shape(vector: dict[str, Any]) -> None:
    """Validate every record and stream event in a vector against schema.json."""
    record_validator, event_validator = _validators()
    for step in vector["steps"]:
        assert step["op"] in _OPS, step
        for record in step.get("records", []):
            record_validator.validate(record)
        for event in step.get("stream_events", []):
            event_validator.validate(event)


type _Backend = tuple[Journal, Callable[[str, int], None]]
"""A journal and the runner hook that deletes its stream events."""


def _make_memory(clock: FakeClock, request: pytest.FixtureRequest) -> _Backend:
    del request
    journal = InMemoryJournal(clock=clock.now)
    return journal, journal.delete_stream_events


def _make_pg(clock: FakeClock, request: pytest.FixtureRequest) -> _Backend:
    connect: Callable[[], PgConnection] = request.getfixturevalue("connect")

    def delete_stream_events(session_id: str, before_offset: int) -> None:
        with connect() as conn:
            conn.execute(
                'DELETE FROM stream_events WHERE stream_id = %s AND "offset" < %s',
                (session_id, before_offset),
            )

    return PgJournal(connect, clock=clock.now), delete_stream_events


_FACTORIES = {"memory": _make_memory, "pg": _make_pg}


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("memory", id="memory"),
        pytest.param("pg", id="pg", marks=pytest.mark.pg),
    ],
)
@pytest.mark.parametrize("vector", VECTORS, ids=VECTOR_IDS)
def test_journal_vector(
    vector: dict[str, Any], backend: str, request: pytest.FixtureRequest
) -> None:
    """Run one journal vector step by step against one backend."""
    _check_vector_shape(vector)
    clock = FakeClock(datetime.fromisoformat(_DOC["initial_clock"]).astimezone(UTC))
    journal, delete_stream_events = _FACTORIES[backend](clock, request)
    safe_id = re.sub(r"[^a-z0-9]+", "-", vector["id"])
    run = _Run(journal, clock, f"jv-{safe_id}-{uuid.uuid4().hex[:8]}", delete_stream_events)
    for index, step in enumerate(vector["steps"]):
        where = f"{vector['id']} step {index} ({step['op']})"
        expect = step.get("expect", "ok")
        if isinstance(expect, dict) and "error" in expect:
            with pytest.raises(Exception) as caught:  # noqa: PT011  # the portable code is asserted below
                run.dispatch(step)
            assert _error_code(caught.value) == expect["error"], where
            if isinstance(caught.value, StreamPositionGoneError):
                assert caught.value.earliest_offset == expect["earliest_offset"], where
            continue
        result = run.dispatch(step)
        if isinstance(expect, dict):
            wanted = expect.get("ok", expect)
            _matches(wanted, result, where)


def test_vector_ids_are_unique() -> None:
    """Vector ids identify cases across runners and must not repeat."""
    assert len(set(VECTOR_IDS)) == len(VECTOR_IDS)
