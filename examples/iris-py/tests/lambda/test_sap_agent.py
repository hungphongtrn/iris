"""Tests for the mock SAP backend, tools, skill and scripted end-to-end stories."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest
from lambda_helpers import (
    approve_input,
    as_dict,
    as_list,
    as_str,
    drive,
    invoke,
    make_memory_runtime,
    stream_events,
    stream_next_offset,
    user_input,
)

from examples.sap_agent.backend import (
    FILLER_ORDER_COUNT,
    InMemorySapBackend,
    SapConfig,
    decide_fault,
    deterministic_roll,
)
from examples.sap_agent.scenario import (
    APPROVAL_FINAL_TEXT,
    APPROVAL_USER_TEXT,
    DELAY_FINAL_TEXT,
    DELAY_USER_TEXT,
    build_mock_transport,
)
from examples.sap_agent.tools import SKILL_NAME, build_registry
from iris.adapters.memory import FixedClock, InMemoryArtifactStore, InMemoryScheduler
from iris.core.protocols import ToolContext
from iris.core.types import (
    ArtifactRef,
    Pending,
    Principal,
    StepCompleted,
    StepStarted,
    StepUnconfirmed,
)

PRINCIPAL = Principal(tenant_id="acme", actor_id="alice", scopes=["sap:request"])
CTX = ToolContext(principal=PRINCIPAL, correlation_id="run-1.t0.c0")


def _events_by_type(response: dict[str, object]) -> list[str]:
    return [as_str(event["type"]) for event in stream_events(response)]


def test_backend_timeout_applies_then_raises() -> None:
    clock = FixedClock()
    backend = InMemorySapBackend(
        clock=clock,
        config=SapConfig(force_timeout_first=frozenset({"4711"}), force_busy_first=frozenset()),
    )
    with pytest.raises(TimeoutError, match="timed out after applying"):
        backend.change_order("4711", 20, correlation_id="corr-timeout")
    order = backend.get_order("4711")
    assert order is not None
    assert order["quantity"] == 20
    assert order["status"] == "changed"
    assert order["revision"] == 1
    assert order["change_attempts"] == 1
    assert order["last_correlation_id"] == "corr-timeout"
    status = backend.order_status("4711")
    assert status is not None
    assert status["quantity"] == 20


def test_backend_busy_returns_pending_without_applying() -> None:
    clock = FixedClock(datetime(2026, 12, 23, tzinfo=UTC))
    backend = InMemorySapBackend(
        clock=clock,
        config=SapConfig(
            force_busy_first=frozenset({"4712"}),
            force_timeout_first=frozenset(),
            busy_delay_s=2.5,
        ),
    )
    first = backend.change_order("4712", 9, correlation_id="corr-busy")
    assert isinstance(first, Pending)
    assert first.wake_at == "2026-12-23T00:00:02.500000Z"
    assert first.note is not None
    before = backend.get_order("4712")
    assert before is not None
    assert before["quantity"] == 3
    assert before["revision"] == 0
    assert before["change_attempts"] == 1
    second = backend.change_order("4712", 9, correlation_id="corr-ok")
    assert isinstance(second, dict)
    assert second["quantity"] == 9
    assert second["revision"] == 1
    assert second["change_attempts"] == 2
    assert backend.get_order("9999") is None
    assert backend.order_status("9999") is None


def test_backend_seeded_flakiness_is_deterministic() -> None:
    assert deterministic_roll(7, "4711", 1) == deterministic_roll(7, "4711", 1)
    assert deterministic_roll(7, "4711", 1) != deterministic_roll(7, "4711", 2)
    config = SapConfig(
        seed=11,
        busy_rate=0.5,
        timeout_rate=0.5,
        force_timeout_first=frozenset(),
        force_busy_first=frozenset(),
    )
    first = decide_fault(config, "9001", 3)
    assert first in {"busy", "timeout"}
    assert decide_fault(config, "9001", 3) == first
    calm = SapConfig(force_timeout_first=frozenset(), force_busy_first=frozenset())
    assert decide_fault(calm, "9001", 1) is None


def test_config_from_env_parses_and_validates() -> None:
    config = SapConfig.from_env(
        {
            "IRIS_SAP_SEED": "42",
            "IRIS_SAP_TIMEOUT_RATE": "0.25",
            "IRIS_SAP_BUSY_RATE": "0.1",
            "IRIS_SAP_BUSY_DELAY_S": "3",
            "IRIS_SAP_FORCE_TIMEOUT_FIRST": "1, 2",
            "IRIS_SAP_FORCE_BUSY_FIRST": "",
        }
    )
    assert config.seed == 42
    assert config.timeout_rate == 0.25
    assert config.busy_rate == 0.1
    assert config.busy_delay_s == 3.0
    assert config.force_timeout_first == frozenset({"1", "2"})
    assert config.force_busy_first == frozenset()
    with pytest.raises(ValueError, match="between 0 and 1"):
        SapConfig.from_env({"IRIS_SAP_TIMEOUT_RATE": "2"})
    with pytest.raises(ValueError, match="non-negative"):
        SapConfig.from_env({"IRIS_SAP_BUSY_DELAY_S": "-1"})
    with pytest.raises(ValueError, match="must be an integer"):
        SapConfig.from_env({"IRIS_SAP_SEED": "abc"})


def test_list_orders_spills_large_payload_to_artifact() -> None:
    backend = InMemorySapBackend(clock=FixedClock())
    artifacts = InMemoryArtifactStore()
    registry = build_registry(backend, artifacts, env={"IRIS_SAP_LIST_SPILL_BYTES": "128"})
    handler = registry.get_handler("sap.list_orders")
    assert handler is not None
    result = handler({}, CTX)
    assert isinstance(result, ArtifactRef)
    data = artifacts.get(result.artifact_id)
    orders = as_list(json.loads(data))
    assert len(orders) == FILLER_ORDER_COUNT + 2
    first_order = as_dict(orders[0])
    assert first_order["order_id"] == "4711"

    small_registry = build_registry(
        backend, InMemoryArtifactStore(), env={"IRIS_SAP_LIST_SPILL_BYTES": "1000000"}
    )
    small_handler = small_registry.get_handler("sap.list_orders")
    assert small_handler is not None
    query_result = small_handler({"query": "beta"}, CTX)
    query_orders = [as_dict(order) for order in as_list(query_result)]
    assert [order["order_id"] for order in query_orders] == ["4712"]


def test_tool_specs_policies_and_skill_are_registered() -> None:
    backend = InMemorySapBackend(clock=FixedClock())
    registry = build_registry(backend, InMemoryArtifactStore())
    manifest = registry.manifest()
    names = [tool.name for tool in manifest.tools]
    assert names == [
        "sap.change_order",
        "sap.get_order",
        "sap.list_orders",
        "sap.order_status",
    ]
    change = registry.get_tool("sap.change_order")
    assert change is not None
    assert change.policy.replay == "unsafe"
    assert change.policy.approval == "required"
    assert change.policy.required_scope == "sap:approve"
    assert change.verify_with == "sap.order_status"
    assert change.reconcile_note is not None
    get_spec = registry.get_tool("sap.get_order")
    assert get_spec is not None
    assert get_spec.policy.replay == "safe"
    assert registry.get_tool("sap.order_status") is not None
    skills = registry.list_skills()
    assert [skill.name for skill in skills] == [SKILL_NAME]
    skill = registry.get_skill(SKILL_NAME)
    assert skill is not None
    assert "sap.order_status" in skill.content
    assert registry.get_skill("missing") is None
    assert registry.get_handler("missing") is None


def test_tool_argument_validation() -> None:
    backend = InMemorySapBackend(clock=FixedClock())
    registry = build_registry(backend, InMemoryArtifactStore())
    get_handler = registry.get_handler("sap.get_order")
    change_handler = registry.get_handler("sap.change_order")
    status_handler = registry.get_handler("sap.order_status")
    list_handler = registry.get_handler("sap.list_orders")
    assert get_handler is not None
    assert change_handler is not None
    assert status_handler is not None
    assert list_handler is not None
    assert as_dict(get_handler({}, CTX))["code"] == "invalid_arguments"
    assert as_dict(get_handler({"order_id": "9999"}, CTX))["status"] == "not_found"
    bad_qty = as_dict(change_handler({"order_id": "4711", "quantity": 0}, CTX))
    assert bad_qty["code"] == "invalid_arguments"
    missing_qty = as_dict(change_handler({"order_id": "4711"}, CTX))
    assert missing_qty["code"] == "invalid_arguments"
    missing_order = as_dict(change_handler({"order_id": "9999", "quantity": 2}, CTX))
    assert missing_order["status"] == "not_found"
    assert as_dict(status_handler({}, CTX))["code"] == "invalid_arguments"
    assert as_dict(status_handler({"order_id": "9999"}, CTX))["status"] == "not_found"
    assert as_dict(list_handler({"query": 42}, CTX))["code"] == "invalid_arguments"


def test_full_approval_timeout_unconfirmed_verify_story_in_memory() -> None:  # noqa: PLR0915  # end-to-end story assertions
    clock = FixedClock(datetime(2026, 12, 23, tzinfo=UTC))
    backend = InMemorySapBackend(clock=clock)
    scheduler = InMemoryScheduler()
    runtime = make_memory_runtime(clock=clock, backend=backend, scheduler=scheduler)
    session_id = "sap-approval"

    first = drive(runtime, session_id, user_input(APPROVAL_USER_TEXT))
    assert first["op"] == "drive"
    outcome1 = as_dict(first["outcome"])
    assert outcome1["type"] == "turn.parked"
    assert outcome1["reason"] == "approval"
    assert outcome1["call_id"]
    assert _events_by_type(first) == [
        "turn.started",
        "tool.started",
        "tool.completed",
        "tool.parked",
        "approval.requested",
        "turn.parked",
    ]
    events1 = stream_events(first)
    approval_event = next(event for event in events1 if event["type"] == "approval.requested")
    assert approval_event["tool"] == "sap.change_order"
    assert approval_event["required_scope"] == "sap:approve"
    assert approval_event["args"] == {"order_id": "4711", "quantity": 20}
    call_id = as_str(outcome1["call_id"])

    forbidden = drive(
        runtime,
        session_id,
        approve_input(call_id, scopes=["sap:request"]),
        stream_offset=stream_next_offset(first),
    )
    forbidden_outcome = as_dict(forbidden["outcome"])
    assert forbidden["status"] == 403
    assert forbidden_outcome["type"] == "input.rejected"
    assert forbidden_outcome["code"] == "forbidden"
    unchanged = backend.get_order("4711")
    assert unchanged is not None
    assert unchanged["quantity"] == 5

    manager = approve_input(call_id, scopes=["sap:approve"])
    second = drive(runtime, session_id, manager, stream_offset=stream_next_offset(first))
    outcome2 = as_dict(second["outcome"])
    assert outcome2["type"] == "turn.done"
    assert outcome2["stop_reason"] == "assistant"
    assert _events_by_type(second) == [
        "tool.started",
        "tool.completed",
        "tool.started",
        "tool.completed",
        "text.delta",
        "text.delta",
        "turn.done",
    ]
    completed = [event for event in stream_events(second) if event["type"] == "tool.completed"]
    assert completed[0]["tool"] == "sap.change_order"
    assert completed[0]["status"] == "unconfirmed"
    assert completed[1]["tool"] == "sap.order_status"
    assert completed[1]["status"] == "ok"
    reply = "".join(
        as_str(event["delta"]) for event in stream_events(second) if event["type"] == "text.delta"
    )
    assert APPROVAL_FINAL_TEXT in reply

    order = backend.get_order("4711")
    assert order is not None
    assert order["quantity"] == 20
    assert order["status"] == "changed"
    assert order["revision"] == 1
    assert order["change_attempts"] == 1
    assert order["last_correlation_id"] is not None

    records = runtime.journal.read(session_id).records
    record_types = [record.type for record in records]
    assert record_types.count("step.unconfirmed") == 1
    assert record_types.count("step.pending") == 0
    change_started = [
        record
        for record in records
        if isinstance(record, StepStarted) and record.tool == "sap.change_order"
    ]
    assert len(change_started) == 1
    unconfirmed_records = [record for record in records if isinstance(record, StepUnconfirmed)]
    assert len(unconfirmed_records) == 1
    unconfirmed = unconfirmed_records[0]
    assert unconfirmed.unconfirmed.correlation_id == change_started[0].step_key
    assert unconfirmed.unconfirmed.verify_with == "sap.order_status"
    change_completed = [
        record
        for record in records
        if isinstance(record, StepCompleted) and record.step_key == change_started[0].step_key
    ]
    assert change_completed == []
    # the approval park's own expiry wake, and no other
    assert [wake[0] for wake in scheduler.wakes] == [session_id]


def test_full_delay_park_wake_retry_story_in_memory() -> None:  # noqa: PLR0915  # end-to-end story assertions
    clock = FixedClock(datetime(2026, 12, 23, tzinfo=UTC))
    backend = InMemorySapBackend(clock=clock, config=SapConfig(busy_delay_s=1.0))
    scheduler = InMemoryScheduler()
    runtime = make_memory_runtime(clock=clock, backend=backend, scheduler=scheduler)
    session_id = "sap-delay"

    first = drive(runtime, session_id, user_input(DELAY_USER_TEXT))
    first_outcome = as_dict(first["outcome"])
    assert first_outcome["type"] == "turn.parked"
    assert first_outcome["reason"] == "approval"
    call_id = as_str(first_outcome["call_id"])

    second = drive(
        runtime,
        session_id,
        approve_input(call_id),
        stream_offset=stream_next_offset(first),
    )
    outcome2 = as_dict(second["outcome"])
    assert outcome2["type"] == "turn.parked"
    assert outcome2["reason"] == "delay"
    assert outcome2["wake_at"] == "2026-12-23T00:00:01Z"
    wake_id = as_str(outcome2["wake_id"])
    approval_wake_id = as_str(first_outcome["wake_id"])
    assert scheduler.wakes == [
        (session_id, approval_wake_id, as_str(first_outcome["wake_at"])),
        (session_id, wake_id, "2026-12-23T00:00:01Z"),
    ]
    assert second["wake_scheduled"] is True
    parked_events = [event for event in stream_events(second) if event["type"] == "turn.parked"]
    assert parked_events
    assert parked_events[-1]["reason"] == "delay"
    pending_order = backend.get_order("4712")
    assert pending_order is not None
    assert pending_order["quantity"] == 3
    assert pending_order["revision"] == 0
    assert pending_order["change_attempts"] == 1

    clock.advance(2.0)
    third = invoke(
        runtime,
        {
            "op": "wake",
            "session_id": session_id,
            "wake_id": wake_id,
            "stream_offset": stream_next_offset(second),
        },
    )
    assert third["ok"] is True
    outcome3 = as_dict(third["outcome"])
    assert outcome3["type"] == "turn.done"
    assert outcome3["stop_reason"] == "assistant"
    completed3 = [event for event in stream_events(third) if event["type"] == "tool.completed"]
    assert [event["tool"] for event in completed3] == [
        "sap.change_order",
        "sap.order_status",
    ]
    assert all(event["status"] == "ok" for event in completed3)
    deltas = [
        as_str(event["delta"]) for event in stream_events(third) if event["type"] == "text.delta"
    ]
    assert DELAY_FINAL_TEXT in "".join(deltas)

    order = backend.get_order("4712")
    assert order is not None
    assert order["quantity"] == 9
    assert order["status"] == "changed"
    assert order["revision"] == 1
    assert order["change_attempts"] == 2

    records = runtime.journal.read(session_id).records
    record_types = [record.type for record in records]
    assert record_types.count("step.pending") == 1
    assert record_types.count("step.unconfirmed") == 0
    change_started = [
        record
        for record in records
        if isinstance(record, StepStarted) and record.tool == "sap.change_order"
    ]
    assert len(change_started) == 2
    change_completed = [
        record
        for record in records
        if isinstance(record, StepCompleted) and record.step_key == change_started[0].step_key
    ]
    assert len(change_completed) == 1

    all_stream = invoke(runtime, {"op": "read_stream", "session_id": session_id, "offset": 0})
    event_types = _events_by_type(all_stream)
    assert event_types.count("turn.parked") == 2
    assert event_types.count("turn.done") == 1
    assert event_types.count("approval.requested") == 1


class _FailingScheduler:
    """Scheduler stub that always raises, to test response resilience."""

    def schedule_wake(self, session_id: str, wake_id: str, wake_at: str) -> None:
        msg = f"boom {session_id} {wake_id} {wake_at}"
        raise RuntimeError(msg)

    def schedule_recovery(self, session_id: str, at: str) -> None:
        pass


def test_scheduler_failure_still_returns_delay_outcome() -> None:
    clock = FixedClock(datetime(2026, 12, 23, tzinfo=UTC))
    backend = InMemorySapBackend(clock=clock, config=SapConfig(busy_delay_s=0.5))
    runtime = make_memory_runtime(clock=clock, backend=backend, scheduler=_FailingScheduler())
    first = drive(runtime, "sap-sched-fail", user_input(DELAY_USER_TEXT))
    call_id = as_str(as_dict(first["outcome"])["call_id"])
    second = drive(
        runtime,
        "sap-sched-fail",
        approve_input(call_id),
        stream_offset=stream_next_offset(first),
    )
    second_outcome = as_dict(second["outcome"])
    assert second_outcome["type"] == "turn.parked"
    assert second_outcome["reason"] == "delay"
    assert second["wake_scheduled"] is False
    assert "boom" in as_str(second["scheduler_error"])


def test_build_mock_transport_selects_scenarios() -> None:
    approval = build_mock_transport({"IRIS_MOCK_SCENARIO": "approval"})
    delay = build_mock_transport({"IRIS_MOCK_SCENARIO": "delay"})
    router = build_mock_transport({})
    assert approval is not delay
    assert router is not None
    with pytest.raises(ValueError, match="unsupported IRIS_MOCK_SCENARIO"):
        build_mock_transport({"IRIS_MOCK_SCENARIO": "nope"})
