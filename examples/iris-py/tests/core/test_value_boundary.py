"""Untrusted values at the tool/sandbox boundary, and frozen values behind an anchor."""

import json
from contextlib import AbstractContextManager, nullcontext
from datetime import UTC, datetime
from typing import Any, override
from uuid import UUID

import pytest

from iris.adapters.memory import FakeSandbox, chat_response, execute_call
from iris.core.canonical import MAX_JSON_DEPTH, json_value
from iris.core.protocols import HostBridge
from iris.core.types import (
    Completed,
    ExecuteResultRecord,
    SandboxContext,
    SandboxResult,
    TurnDone,
    UserMessage,
)
from tests.support import DEFAULT_PRINCIPAL, make_harness


class _Output(FakeSandbox):
    def __init__(self, output: object) -> None:
        self.output = output

    @override
    def open(self, context: SandboxContext) -> AbstractContextManager[Any]:
        return nullcontext(self)

    def execute(
        self, code: str, bridge: HostBridge, state_blob: bytes | None = None
    ) -> SandboxResult:
        del code, bridge, state_blob
        return Completed(output=self.output, stdout="s")


def _nested(depth: int) -> object:
    value: object = 1
    for _ in range(depth):
        value = [value]
    return value


@pytest.mark.parametrize(
    ("output", "where"),
    [
        (object(), "object at $.output"),
        (float("inf"), "non-finite float at $.output"),
        ({1, 2}, "set at $.output"),
        (_nested(MAX_JSON_DEPTH + 1), "nesting deeper than 128 levels at $.output"),
        ({"a": [datetime(2026, 1, 1, tzinfo=UTC)]}, "datetime at $.output.a[0]"),
        ([UUID(int=1)], "UUID at $.output[0]"),
    ],
    ids=["object", "inf", "set", "deep", "datetime", "uuid"],
)
def test_output_that_is_not_json_is_a_tool_error(output: object, where: str) -> None:
    harness = make_harness(
        [chat_response(tool_calls=[execute_call("c1", "x")]), chat_response(content="done")],
        sandbox=_Output(output),
    )

    outcome = harness.drive("s", UserMessage(principal=DEFAULT_PRINCIPAL, text="go"))

    assert isinstance(outcome, TurnDone)
    result = harness.records_of("s", ExecuteResultRecord)[0]
    assert result.status == "error"
    content = json.loads(result.content)
    assert (content["code"], content["stdout"]) == ("invalid_output", "s")
    assert content["detail"].startswith(f"value is not a JSON value: {where}")


def test_json_value_admits_the_depth_limit_and_rejects_cycles() -> None:
    assert json_value(_nested(MAX_JSON_DEPTH)) is not None
    cycle: list[object] = []
    cycle.append(cycle)
    with pytest.raises(ValueError, match="JSON"):
        json_value(cycle)


class _Caller(_Output):
    """A sandbox that hands `args` to one tools.call as they are."""

    @override
    def execute(
        self, code: str, bridge: HostBridge, state_blob: bytes | None = None
    ) -> SandboxResult:
        del code, state_blob
        answer = bridge.call("tools.call", {"name": "job", "args": self.output})
        return Completed(output=answer, stdout="")


def test_tool_argument_keys_that_are_not_strings_run_nothing() -> None:
    harness = make_harness(
        [chat_response(tool_calls=[execute_call("c1", "x")]), chat_response(content="done")],
        sandbox=_Caller({1: "a", "1": "b"}),
    )
    harness.add_tool("job", lambda _args, _ctx: "ok")

    harness.drive("s", UserMessage(principal=DEFAULT_PRINCIPAL, text="go"))

    assert harness.call_counts == {}
    record = harness.records_of("s", ExecuteResultRecord)[0]
    assert json.loads(record.content)["output"]["code"] == "invalid_arguments"
