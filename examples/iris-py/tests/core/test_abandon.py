"""Abandoning a crashed run tells the model its unsafe SAP posting is unconfirmed."""

import json
from contextlib import AbstractContextManager, nullcontext
from typing import override

import pytest

from iris.adapters.memory import FakeSandbox, chat_response, execute_call
from iris.adapters.memory.sandbox import FakeSandboxSession
from iris.core.protocols import HostBridge
from iris.core.types import (
    Cancel,
    ExecBudget,
    Failed,
    Input,
    SandboxContext,
    SandboxResult,
    StepUnconfirmed,
    TurnDone,
    UserMessage,
)
from tests.support import DEFAULT_PRINCIPAL, SimulatedCrashError, crash_once, make_harness

CALL = 'tools.call {"name": "sap_post_invoice", "args": {"invoice": "INV-1"}}'


def _message(text: str, message_id: str | None = None) -> UserMessage:
    return UserMessage(principal=DEFAULT_PRINCIPAL, text=text, message_id=message_id)


@pytest.mark.parametrize(
    "abandon",
    [_message("never mind, what is open?"), Cancel(principal=DEFAULT_PRINCIPAL)],
    ids=["new_message", "cancel"],
)
def test_abandoned_sap_posting_is_unconfirmed_not_interrupted(abandon: Input) -> None:
    harness = make_harness(
        [chat_response(tool_calls=[execute_call("c1", CALL)])]
        + [chat_response(content="I will check SAP first.")] * 2
    )
    harness.add_tool(
        "sap_post_invoice",
        lambda _args, _ctx: {"document": "5100000001"},
        verify_with="sap_get_invoice",
        reconcile_note="look up the invoice before posting again",
    )
    with pytest.raises(SimulatedCrashError):
        harness.drive("s1", _message("post INV-1"), crash_hook=crash_once("after_step.started"))

    harness.drive("s1", abandon)
    if isinstance(abandon, Cancel):
        harness.drive("s1", _message("did it post?"))

    (record,) = harness.records_of("s1", StepUnconfirmed)
    (result,) = [m for m in harness.model.requests[-1].messages if m.role == "tool"]
    assert isinstance(result.content, str)
    assert json.loads(result.content) == {
        "status": "cancelled" if isinstance(abandon, Cancel) else "superseded",
        "completed_calls": [],
        "unconfirmed": [
            {
                "status": "unconfirmed",
                "correlation_id": record.step_key,
                "verify_with": "sap_get_invoice",
                "reconcile_note": "look up the invoice before posting again",
            }
        ],
    }
    assert harness.call_counts.get("sap_post_invoice", 0) == 0


class _BrokenSession(FakeSandboxSession):
    @override
    def execute(
        self, code: str, bridge: HostBridge, state_blob: bytes | None = None
    ) -> SandboxResult:
        return Failed(error="interpreter out of memory", stdout="")


class _BrokenSandbox(FakeSandbox):
    """Fails the replay before it reaches the journaled call."""

    @override
    def open(self, context: SandboxContext) -> AbstractContextManager[FakeSandboxSession]:
        return nullcontext(_BrokenSession(context, supports_snapshot=False))


def test_budget_exhausted_run_marks_a_step_a_failed_pass_left_in_flight() -> None:
    harness = make_harness(
        [chat_response(tool_calls=[execute_call("c1", CALL)])], budget=ExecBudget(max_llm_turns=1)
    )
    harness.add_tool("sap_post_invoice", lambda _args, _ctx: {}, verify_with="sap_get_invoice")
    with pytest.raises(SimulatedCrashError):
        harness.drive(
            "s1", _message("post INV-1", "m1"), crash_hook=crash_once("after_step.started")
        )
    harness.sandbox = _BrokenSandbox()

    outcome = harness.drive("s1", _message("post INV-1", "m1"))

    assert isinstance(outcome, TurnDone)
    assert outcome.stop_reason == "budget_exhausted"
    assert harness.record_types("s1")[-3:] == ["step.unconfirmed", "execute.result", "turn.done"]
    (record,) = harness.records_of("s1", StepUnconfirmed)
    assert record.unconfirmed.verify_with == "sap_get_invoice"
    assert record.reason == "pass_failed"
