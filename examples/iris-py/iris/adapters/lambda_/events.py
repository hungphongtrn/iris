"""Pydantic event envelope for the Lambda handler.

Plain Lambda invocations and API Gateway / Function URL proxy events both map to
one tagged union discriminated on `op`:

  - drive:          run one drive() step with an Input, return Outcome + stream page
  - read_stream:    read one client stream page
  - wake:           EventBridge Scheduler wake invoke (maps to ResumeDelay)
  - create_session: allocate/ensure a session id (optionally drive an input)
  - recover:        EventBridge Scheduler invoke after an invocation that may have died
  - cancel:         interrupt one run: set its flag, then drive the cancel input
  - fork:           branch a session at an offset without copying records

Every identifier is validated at this boundary: opaque ids use a conservative
charset/length pattern (no NUL or control characters) so a malformed value is a
clean 400 instead of a downstream storage or hashing error.
"""

from __future__ import annotations

import re
from typing import Annotated, Literal, Self, cast

from pydantic import Field, TypeAdapter, model_validator

from iris.core.types import ExecBudget, Input, IrisModel, Principal

SESSION_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,199}$"
"""Session ids and other opaque ids: 1-200 safe characters."""

OPAQUE_ID_PATTERN = SESSION_ID_PATTERN
"""Call/wake ids share the session-id charset."""

PRINCIPAL_ID_PATTERN = r"^[^\x00-\x1f\x7f]{1,512}$"
"""Tenant/actor/scope strings: printable, non-empty, at most 512 characters."""

SessionId = Annotated[str, Field(pattern=SESSION_ID_PATTERN)]
OpaqueId = Annotated[str, Field(pattern=OPAQUE_ID_PATTERN)]


def _require_pattern(value: str, pattern: str, name: str) -> None:
    """Raise ValueError unless value fully matches pattern."""
    if re.fullmatch(pattern, value) is None:
        msg = f"{name} must match {pattern!r} (no NUL or control characters, length bounded)"
        raise ValueError(msg)


def _validate_principal(principal: Principal, name: str) -> None:
    """Validate tenant, actor and scope identifiers of a Principal."""
    _require_pattern(principal.tenant_id, PRINCIPAL_ID_PATTERN, f"{name}.tenant_id")
    _require_pattern(principal.actor_id, PRINCIPAL_ID_PATTERN, f"{name}.actor_id")
    for index, scope in enumerate(principal.scopes):
        _require_pattern(scope, PRINCIPAL_ID_PATTERN, f"{name}.scopes[{index}]")


def _validate_input_identifiers(value: Input) -> None:
    """Validate identifiers nested in a drive Input union member."""
    for name in ("call_id", "wake_id"):
        identifier = getattr(value, name, None)
        if isinstance(identifier, str):
            _require_pattern(identifier, OPAQUE_ID_PATTERN, f"input.{name}")
    for name in ("principal", "approver"):
        principal = getattr(value, name, None)
        if isinstance(principal, Principal):
            _validate_principal(principal, f"input.{name}")


class _IdentifiedEnvelope(IrisModel):
    """Envelope base that validates every identifier after model parsing."""

    request_id: OpaqueId | None = None
    """Optional caller event/request id, forwarded for at-least-once dedupe."""

    @model_validator(mode="after")
    def _validate_identifiers(self) -> Self:
        """Reject NUL/control characters, bad charsets and overlong identifiers."""
        for name in ("session_id", "source_session_id", "new_session_id", "wake_id", "run_id"):
            value = getattr(self, name, None)
            if isinstance(value, str):
                _require_pattern(value, SESSION_ID_PATTERN, name)
        drive_input = getattr(self, "input", None)
        if drive_input is not None:
            _validate_input_identifiers(cast("Input", drive_input))
        return self


class DriveEvent(_IdentifiedEnvelope):
    """Drive one session with an Input (user message, approval, delay, cancel)."""

    op: Literal["drive"] = "drive"
    session_id: SessionId
    input: Input
    stream_offset: int = Field(default=0, ge=0)
    budget: ExecBudget | None = None


class ReadStreamEvent(_IdentifiedEnvelope):
    """Read one page of client-safe stream events from an offset."""

    op: Literal["read_stream"] = "read_stream"
    session_id: SessionId
    offset: int = Field(default=0, ge=0)


class WakeEvent(_IdentifiedEnvelope):
    """Host wakeup invocation scheduled by EventBridge Scheduler (ResumeDelay)."""

    op: Literal["wake"] = "wake"
    session_id: SessionId
    wake_id: OpaqueId
    stream_offset: int = Field(default=0, ge=0)
    budget: ExecBudget | None = None


class RecoverEvent(_IdentifiedEnvelope):
    """Host recovery invocation: redeliver the session's latest message."""

    op: Literal["recover"] = "recover"
    session_id: SessionId
    stream_offset: int = Field(default=0, ge=0)
    budget: ExecBudget | None = None


class CancelEvent(_IdentifiedEnvelope):
    """Interrupt the run `run_id`, whether or not another invocation is driving it."""

    op: Literal["cancel"] = "cancel"
    session_id: SessionId
    run_id: OpaqueId
    stream_offset: int = Field(default=0, ge=0)
    budget: ExecBudget | None = None


class CreateSessionEvent(_IdentifiedEnvelope):
    """Allocate or ensure a session id; optionally drive an initial Input."""

    op: Literal["create_session"] = "create_session"
    session_id: SessionId | None = None
    input: Input | None = None
    stream_offset: int = Field(default=0, ge=0)
    budget: ExecBudget | None = None


class ForkEvent(_IdentifiedEnvelope):
    """Fork a session at an offset into a new session id."""

    op: Literal["fork"] = "fork"
    source_session_id: SessionId
    at_offset: int = Field(ge=0)
    new_session_id: SessionId


type LambdaEvent = Annotated[
    DriveEvent
    | ReadStreamEvent
    | WakeEvent
    | RecoverEvent
    | CancelEvent
    | CreateSessionEvent
    | ForkEvent,
    Field(discriminator="op"),
]
"""Tagged union of every accepted Lambda operation envelope."""

ENVELOPE_ADAPTER: TypeAdapter[LambdaEvent] = TypeAdapter(LambdaEvent)


def parse_envelope(data: object) -> LambdaEvent:
    """Validate a decoded JSON object as the Lambda event union.

    Args:
        data: Decoded JSON mapping (or JSON text/bytes).

    Returns:
        The validated envelope variant.

    Raises:
        pydantic.ValidationError: The payload does not match any envelope variant.
    """
    if isinstance(data, (str, bytes, bytearray)):
        return ENVELOPE_ADAPTER.validate_json(data)
    return ENVELOPE_ADAPTER.validate_python(data)


__all__ = [
    "ENVELOPE_ADAPTER",
    "OPAQUE_ID_PATTERN",
    "PRINCIPAL_ID_PATTERN",
    "SESSION_ID_PATTERN",
    "CancelEvent",
    "CreateSessionEvent",
    "DriveEvent",
    "ForkEvent",
    "LambdaEvent",
    "ReadStreamEvent",
    "RecoverEvent",
    "WakeEvent",
    "parse_envelope",
]
