"""Direct HostBridge tests: replay rules, discovery functions and budgets."""

from typing import cast

import pytest

from iris.core.bridge import BridgeContext, JournalBridge, SessionLog
from iris.core.canonical import args_hash
from iris.core.errors import AbortPassError
from iris.core.types import (
    ArtifactRef,
    ExecBudget,
    JournalRecord,
    StepCompleted,
    StepPending,
    StepStarted,
    StepUnconfirmed,
    TurnParkedRecord,
    Unconfirmed,
    WakeConsumed,
)
from tests.support import DEFAULT_PRINCIPAL, Harness, make_harness

NOW_TS = "2026-12-23T00:00:00Z"


def _as_dict(value: object) -> dict[str, object]:
    """Narrow a bridge return value to a JSON object for assertions."""
    assert isinstance(value, dict)
    return cast("dict[str, object]", value)


def _as_list(value: object) -> list[object]:
    """Narrow a bridge return value to a JSON array for assertions."""
    assert isinstance(value, list)
    return cast("list[object]", value)


def _bridge(  # test helper bundling seed records + registry setup
    seed: list[JournalRecord] | None = None,
    *,
    budget: ExecBudget | None = None,
    step_key: str = "run-1.t0.c0",
) -> tuple[Harness, SessionLog, JournalBridge]:
    """Build a leased bridge over a journal seeded with records."""
    harness = make_harness(budget=budget)
    token = harness.journal.acquire_lease("s1", 60, harness.clock.now())
    if seed is not None:
        harness.journal.append("s1", 0, token, "seed", seed)
    read = harness.journal.read("s1")
    log = SessionLog(
        harness.journal,
        session_id="s1",
        lease_token=token,
        records=read.records,
        tail_offset=read.tail_offset,
        now_ts=NOW_TS,
        run_id="run-1",
    )
    context = BridgeContext(
        session_id="s1",
        run_id="run-1",
        turn=0,
        pass_id="c1",  # noqa: S106  # pass id, not a secret
        start_n=int(step_key.rsplit(".c", 1)[1]),
        principal=DEFAULT_PRINCIPAL,
        now_ts=NOW_TS,
        budget=budget or ExecBudget(),
    )
    bridge = JournalBridge(log, context, harness.registry, harness.artifacts)
    return harness, log, bridge


def test_step_key_sequence_only_counts_tools_call() -> None:
    harness, _log, bridge = _bridge()
    harness.add_tool("echo", lambda args, _ctx: args, replay="safe")
    harness.registry.add_skill(
        __import__("iris.core.types", fromlist=["SkillSpec"]).SkillSpec(name="s")
    )
    bridge.call("tools.search", {"query": "echo"})
    bridge.call("tools.describe", {"name": "echo"})
    bridge.call("skills.load", {"name": "s"})
    bridge.call("tools.call", {"name": "echo", "args": {"a": 1}})
    bridge.call("tools.call", {"name": "echo", "args": {"a": 2}})
    started = [r for r in _log.records if isinstance(r, StepStarted)]
    assert [r.step_key for r in started] == ["run-1.t0.c0", "run-1.t0.c1"]


def test_cached_completed_result_skips_handler() -> None:
    digest = args_hash("echo", {"a": 1})
    harness, _log, bridge = _bridge(
        [
            StepStarted(step_key="run-1.t0.c0", tool="echo", args_hash=digest),
            StepCompleted(step_key="run-1.t0.c0", result={"cached": True}),
        ]
    )
    harness.add_tool("echo", lambda _args, _ctx: {"fresh": True}, replay="safe")
    assert bridge.call("tools.call", {"name": "echo", "args": {"a": 1}}) == {"cached": True}
    assert harness.call_counts == {}


def test_args_hash_mismatch_fails_closed() -> None:
    harness, _log, bridge = _bridge(
        [StepStarted(step_key="run-1.t0.c0", tool="echo", args_hash=args_hash("echo", {"a": 1}))]
    )
    harness.add_tool("echo", lambda args, _ctx: args, replay="safe")
    with pytest.raises(AbortPassError) as caught:
        bridge.call("tools.call", {"name": "echo", "args": {"a": 2}})
    assert caught.value.reason == "replay_diverged"
    assert harness.call_counts == {}


def test_unconfirmed_replay_aborts_without_dispatch() -> None:
    unconfirmed = Unconfirmed(correlation_id="run-1.t0.c0", verify_with="status")
    harness, _log, bridge = _bridge(
        [
            StepUnconfirmed(
                step_key="run-1.t0.c0",
                tool="echo",
                args_hash=args_hash("echo", {}),
                unconfirmed=unconfirmed,
            )
        ]
    )
    harness.add_tool("echo", lambda _args, _ctx: {})
    with pytest.raises(AbortPassError) as caught:
        bridge.call("tools.call", {"name": "echo", "args": {}})
    assert caught.value.reason == "unconfirmed"
    assert caught.value.payload == unconfirmed
    assert harness.call_counts == {}


def test_pending_without_wake_repark() -> None:
    harness, _log, bridge = _bridge(
        [
            StepPending(
                step_key="run-1.t0.c0",
                tool="slow",
                wake_at="2026-12-23T00:05:00Z",
                note="later",
            )
        ]
    )
    harness.add_tool("slow", lambda _args, _ctx: {"ok": True})
    with pytest.raises(AbortPassError) as caught:
        bridge.call("tools.call", {"name": "slow", "args": {}})
    assert caught.value.reason == "delay_park"
    assert caught.value.payload == {
        "step_key": "run-1.t0.c0",
        "wake_at": "2026-12-23T00:05:00Z",
        "note": "later",
    }
    assert harness.call_counts == {}


def test_pending_after_wake_retries_as_next_attempt() -> None:
    harness, _log, bridge = _bridge(
        [
            StepPending(step_key="run-1.t0.c0", tool="slow", wake_at="2026-12-23T00:05:00Z"),
            TurnParkedRecord(reason="delay", wake_id="w1", wake_at="2026-12-23T00:05:00Z"),
            WakeConsumed(wake_id="w1", reason="delay"),
        ]
    )
    harness.add_tool("slow", lambda _args, _ctx: {"ok": True})
    assert bridge.call("tools.call", {"name": "slow", "args": {}}) == {"ok": True}
    assert harness.call_counts == {"slow": 1}
    started = [r for r in _log.records if isinstance(r, StepStarted)]
    assert [r.attempt for r in started] == [2]


def test_max_tool_calls_per_turn_aborts() -> None:
    harness, _log, bridge = _bridge(budget=ExecBudget(max_tool_calls_per_turn=1))
    harness.add_tool("echo", lambda args, _ctx: args)
    bridge.call("tools.call", {"name": "echo", "args": {}})
    with pytest.raises(AbortPassError) as caught:
        bridge.call("tools.call", {"name": "echo", "args": {}})
    assert caught.value.reason == "max_tool_calls_per_turn"


def test_safe_tool_exception_retries_until_restart_limit() -> None:
    def boom(_args: object, _ctx: object) -> object:
        msg = "boom"
        raise RuntimeError(msg)

    harness, log, bridge = _bridge(budget=ExecBudget(restart_limit=2))
    harness.add_tool("flaky", boom, replay="safe")
    result = _as_dict(bridge.call("tools.call", {"name": "flaky", "args": {}}))
    assert result["code"] == "restart_limit_exceeded"
    assert harness.call_counts == {"flaky": 2}
    assert len([r for r in log.records if isinstance(r, StepStarted)]) == 2


def test_unsafe_tool_exception_becomes_unconfirmed() -> None:
    def boom(_args: object, _ctx: object) -> object:
        msg = "boom"
        raise RuntimeError(msg)

    harness, _log, bridge = _bridge()
    harness.add_tool("writer", boom, replay="unsafe", verify_with="status")
    with pytest.raises(AbortPassError) as caught:
        bridge.call("tools.call", {"name": "writer", "args": {}})
    assert caught.value.reason == "unconfirmed"
    payload = caught.value.payload
    assert isinstance(payload, Unconfirmed)
    assert payload.verify_with == "status"
    unconfirmed = [r for r in _log.records if isinstance(r, StepUnconfirmed)]
    assert unconfirmed[0].reason == "tool_exception"


def test_artifact_returning_tool_is_journaled_as_artifact() -> None:
    harness, log, bridge = _bridge()

    def produce(_args: object, _ctx: object) -> ArtifactRef:
        return harness.artifacts.put(b"payload", "text/plain")

    harness.add_tool("produce", produce)
    result = bridge.call("tools.call", {"name": "produce", "args": {}})
    completed = next(r for r in log.records if isinstance(r, StepCompleted))
    assert completed.artifact is not None
    assert result == completed.artifact.model_dump(mode="json")


def test_discovery_host_functions() -> None:
    harness, _log, bridge = _bridge()
    harness.add_tool("sap.get_order", lambda args, _ctx: args, description="fetch order")
    harness.add_tool("sap.change_order", lambda args, _ctx: args, description="change order")
    skill = __import__("iris.core.types", fromlist=["SkillSpec"]).SkillSpec(
        name="guide", description="how", content="# steps"
    )
    harness.registry.add_skill(skill)
    ref = harness.artifacts.put(b"hello artifact", "text/plain")
    binary = harness.artifacts.put(b"\xff\x00", "application/octet-stream")

    found = _as_list(bridge.call("tools.search", {"query": "sap."}))
    assert [_as_dict(item)["name"] for item in found] == ["sap.change_order", "sap.get_order"]
    assert (
        _as_dict(bridge.call("tools.describe", {"name": "sap.get_order"}))["name"]
        == "sap.get_order"
    )
    assert bridge.call("tools.describe", {"name": "nope"}) == {
        "status": "error",
        "code": "unknown_tool",
    }
    assert _as_dict(bridge.call("skills.load", {"name": "guide"}))["content"] == "# steps"
    assert _as_dict(bridge.call("skills.load", {"name": "nope"}))["code"] == "unknown_tool"
    assert bridge.call("artifacts.read", {"artifact_id": ref.artifact_id}) == "hello artifact"
    encoded = _as_dict(bridge.call("artifacts.read", {"artifact_id": binary.artifact_id}))
    assert encoded["encoding"] == "base64"
    missing = cast("dict[str, str]", bridge.call("artifacts.read", {"artifact_id": "missing"}))
    assert missing["code"] == "artifact_not_found"
