"""Lambda envelope fuzzing regressions: malformed events fail validation, extras ignored.

The envelope union is the untrusted edge (SPEC 2.3 inputs + the P3 handler
contract). Every malformed shape must be a Pydantic ValidationError (the handler
maps it to a 400), never a KeyError/TypeError later in the handler.
"""

import pytest
from pydantic import ValidationError

from iris.adapters.lambda_.events import parse_envelope

VALID_USER = {
    "type": "user.message",
    "principal": {"tenant_id": "t", "actor_id": "a", "scopes": []},
    "text": "hi",
}

MALFORMED = [
    {},
    {"op": "drive"},
    {"op": "drive", "session_id": "s"},
    {"op": "drive", "session_id": 123, "input": VALID_USER},
    {"op": "drive", "session_id": "s", "input": {"type": "user.message"}},
    {"op": "unknown", "session_id": "s"},
    {"op": "read_stream", "session_id": "s", "offset": -1},
    {"op": "fork", "source_session_id": "s", "at_offset": -5, "new_session_id": "n"},
    {"op": "wake", "session_id": "s", "wake_id": 123},
]


@pytest.mark.parametrize("payload", MALFORMED)
def test_malformed_envelopes_raise_validation_error(payload: dict[str, object]) -> None:
    """Every malformed envelope must fail closed as a ValidationError."""
    with pytest.raises(ValidationError):
        parse_envelope(payload)


def test_unknown_fields_are_ignored_for_additive_versioning() -> None:
    """Extra fields are ignored (SPEC 2), not rejected, so rolling upgrades work."""
    envelope = parse_envelope(
        {"op": "drive", "session_id": "s", "input": VALID_USER, "future_field": {"x": 1}}
    )
    assert envelope.op == "drive"
