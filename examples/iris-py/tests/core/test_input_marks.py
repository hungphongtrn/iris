"""Audit marks are set by core from the text as received, never by the caller."""

from iris.adapters.memory import chat_response
from iris.core.types import UserMessageRecord, parse_input
from tests.support import make_harness


def _message(text: str) -> dict[str, object]:
    return {
        "type": "user.message",
        "principal": {"tenant_id": "t", "actor_id": "a"},
        "text": text,
        "sanitized": True,
        "raw_sha256": "spoofed",
    }


def test_caller_supplied_audit_marks_never_reach_the_record() -> None:
    harness = make_harness([chat_response(content="done")])
    harness.drive("s1", parse_input(_message("clean")))
    [record] = harness.records_of("s1", UserMessageRecord)
    assert record.sanitized is False
    assert record.raw_sha256 is None


def test_core_marks_changed_text_over_a_callers_values() -> None:
    harness = make_harness([chat_response(content="done")])
    harness.drive("s1", parse_input(_message("a\x00b")))
    [record] = harness.records_of("s1", UserMessageRecord)
    assert record.sanitized is True
    assert record.raw_sha256 != "spoofed"
    assert record.text == "a\ufffdb"
