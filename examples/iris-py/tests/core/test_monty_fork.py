"""Regression: a forked child of a Monty-using process must not hang or segfault.

The scenario runs in its own interpreter under a timeout, so a regression fails
this test instead of hanging or crashing the pytest process.
"""

import subprocess
import sys
from pathlib import Path

import pytest

from iris.adapters.monty import forked
from iris.core.types import Failed, SandboxContext

SCENARIO = """
import faulthandler, os
from iris.adapters.memory import chat_response, execute_call
from iris.adapters.monty.sandbox import MontySandbox
from iris.core.types import ApprovalDecision, ToolParked, TurnDone, TurnParked, UserMessage
from tests.support import DEFAULT_PRINCIPAL, make_harness

CODE = 'x = tools.call("danger", {"id": 7})\\nprint("after")\\nx'

def story(rounds):
    for _ in range(rounds):
        harness = make_harness(
            [
                chat_response(tool_calls=[execute_call("c1", CODE)]),
                chat_response(content="done"),
            ],
            sandbox=MontySandbox(),
        )
        harness.add_tool("danger", lambda args, _ctx: args, approval="required")
        parked = harness.drive("s1", UserMessage(principal=DEFAULT_PRINCIPAL, text="go"))
        assert isinstance(parked, TurnParked), parked
        assert harness.records_of("s1", ToolParked)[0].state_blob
        done = harness.drive(
            "s1",
            ApprovalDecision(call_id=parked.call_id, approved=True, approver=DEFAULT_PRINCIPAL),
        )
        assert isinstance(done, TurnDone), done
        assert harness.call_counts == {"danger": 1}

faulthandler.dump_traceback_later(60, exit=True)
story(1)
pid = os.fork()
if pid == 0:
    story(2)
    os._exit(0)
assert os.waitpid(pid, 0)[1] == 0
story(3)
print("OK")
"""


def test_monty_works_after_fork_without_hurting_the_parent() -> None:
    result = subprocess.run(  # noqa: S603  # own interpreter, fixed script
        [sys.executable, "-X", "faulthandler", "-c", SCENARIO],
        cwd=Path(__file__).parents[2],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.strip() == "OK"


class _NoCalls:
    def call(self, fn_name: str, args: dict[str, object]) -> object:
        raise AssertionError((fn_name, args))


@pytest.mark.parametrize(
    ("boot", "error"),
    [
        ("import time; time.sleep(60)", "sandbox worker timed out"),
        ("raise SystemExit(1)", "sandbox worker crashed"),
    ],
)
def test_hung_or_dead_helper_fails_the_pass_within_the_hard_limit(
    monkeypatch: pytest.MonkeyPatch, boot: str, error: str
) -> None:
    monkeypatch.setattr(forked, "_BOOT", boot)
    monkeypatch.setattr(forked, "STARTUP_ALLOWANCE_S", 1.0)
    context = SandboxContext(session_id="s1", host_functions=())
    result = forked.execute_in_helper(
        context, 1024, 1.0, code="1", bridge=_NoCalls(), state_blob=None
    )
    assert isinstance(result, Failed)
    assert result.error == error
