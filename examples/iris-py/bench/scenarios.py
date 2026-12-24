"""Scripted scenarios for the bench harness (zero network, deterministic model).

Each scenario describes what one logical turn does: the model script, whether it
parks for approval, and which registry tools it touches. The harness wires these
into drive() with the real Postgres journal and Monty sandbox.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from iris.adapters.memory.model import MockModelClient, chat_response, execute_call
from iris.adapters.memory.registry import InMemoryToolRegistry
from iris.core.canonical import sha256_hex
from iris.core.types import (
    COMPACTION_ANCHOR_VERSION,
    AssistantMessage,
    ChatMessage,
    ClientStreamEvent,
    CompactionRecord,
    JournalRecord,
    LlmRequest,
    LlmResponse,
    Principal,
    SessionCreated,
    TextDelta,
    ToolPolicy,
    ToolSpec,
    TurnDoneEvent,
    TurnDoneRecord,
    Usage,
    UserMessageRecord,
)

if TYPE_CHECKING:
    from iris.adapters.memory.model import Step
    from iris.core.protocols import Clock, IdGen, Journal

BIG_OUTPUT_BYTES = 200_000
"""Size of the oversized tool result used by the big_output scenario."""

HISTORY_BATCH = 10
"""History units seeded per journal append (5 records + 2 stream events each)."""

APPROVAL_SCOPE = "bench:approve"
"""Scope carried by the default bench principal for approval scenarios."""

SYSTEM_PROMPT = "You are an iris bench agent. Use execute to call tools."
"""Frozen system prompt used by every bench session."""


def principal_for(index: int) -> Principal:
    """Return a tenant-scoped principal for session `index`.

    Args:
        index: Session index (one tenant per session in many_tenants).

    Returns:
        Principal with the approval scope.
    """
    return Principal(
        tenant_id=f"tenant-{index % 1000}",
        actor_id=f"user-{index}",
        scopes=[APPROVAL_SCOPE],
    )


def build_registry() -> InMemoryToolRegistry:
    """Register the three bench tools (safe echo, unsafe approval, big output).

    Returns:
        Populated in-memory registry.
    """
    registry = InMemoryToolRegistry()
    registry.add_tool(
        ToolSpec(name="echo", description="Echo the arguments", policy=ToolPolicy(replay="safe")),
        _echo,
    )
    registry.add_tool(
        ToolSpec(
            name="danger",
            description="Unsafe write requiring approval",
            policy=ToolPolicy(replay="unsafe", approval="required", required_scope=APPROVAL_SCOPE),
            verify_with="echo",
            reconcile_note="call echo to verify",
        ),
        _danger,
    )
    registry.add_tool(
        ToolSpec(
            name="big", description="Return a large payload", policy=ToolPolicy(replay="safe")
        ),
        _big,
    )
    return registry


def _echo(args: dict[str, object], _ctx: object) -> object:
    """Echo tool: returns its arguments."""
    return {"echo": args}


def _danger(args: dict[str, object], _ctx: object) -> object:
    """Unsafe tool: returns a small deterministic result."""
    return {"ok": True, "id": args.get("id")}


def _big(_args: dict[str, object], _ctx: object) -> object:
    """Large-output tool: forces artifact spill when the envelope exceeds the cap."""
    return "x" * BIG_OUTPUT_BYTES


@dataclass(frozen=True, slots=True)
class ScenarioSpec:
    """Static facts about a scenario used by the harness and invariant checker."""

    name: str
    unsafe_tools: frozenset[str] = frozenset()
    parks_for_approval: bool = False


SCENARIOS: dict[str, ScenarioSpec] = {
    "chat": ScenarioSpec(name="chat"),
    "tool": ScenarioSpec(name="tool"),
    "approval": ScenarioSpec(
        name="approval", unsafe_tools=frozenset({"danger"}), parks_for_approval=True
    ),
    "hot_session": ScenarioSpec(name="hot_session"),
    "long_history": ScenarioSpec(name="long_history"),
    "big_output": ScenarioSpec(name="big_output"),
    "many_tenants": ScenarioSpec(name="many_tenants"),
}
"""Every supported scenario."""


def model_script(
    scenario: str,
    *,
    turn: int,
    resumed: bool = False,
    fake_sandbox: bool = False,
) -> list[Step]:
    """Build the scripted model steps for one drive() invocation.

    Args:
        scenario: Scenario name.
        turn: Logical turn index (keeps ids distinct).
        resumed: True for the post-approval drive (the execute pass resumes first).
        fake_sandbox: Emit the fake sandbox's line DSL instead of Python source.

    Returns:
        List of MockModelClient steps.
    """
    if resumed:
        return [chat_response(content=f"turn {turn}: resumed after approval")]
    token = uuid.uuid4().hex[:8]
    if scenario == "tool":
        code = (
            'tools.call {"name": "echo", "args": {"x": 1}}\n'
            'tools.call {"name": "echo", "args": {"x": 2}}\n'
            'tools.call {"name": "echo", "args": {"x": 3}}'
            if fake_sandbox
            else (
                'a = tools.call("echo", {"x": 1})\n'
                'b = tools.call("echo", {"x": 2})\n'
                'c = tools.call("echo", {"x": 3})\n'
                '{"a": a, "b": b, "c": c}'
            )
        )
        return [
            chat_response(tool_calls=[execute_call(f"call-{turn}-{token}", code)]),
            chat_response(content=f"turn {turn}: tools done"),
        ]
    if scenario == "approval":
        code = (
            'tools.call {"name": "danger", "args": {"id": 7}}'
            if fake_sandbox
            else 'r = tools.call("danger", {"id": 7})\n{"danger": r}'
        )
        return [chat_response(tool_calls=[execute_call(f"call-{turn}-{token}", code)])]
    if scenario == "big_output":
        code = (
            'tools.call {"name": "big", "args": {}}'
            if fake_sandbox
            else 'data = tools.call("big", {})\nlen(data)'
        )
        return [
            chat_response(tool_calls=[execute_call(f"call-{turn}-{token}", code)]),
            chat_response(content=f"turn {turn}: big output done"),
        ]
    return [chat_response(content=f"turn {turn}: hello from the mock model")]


def model_client(steps: list[Step]) -> MockModelClient:
    """Wrap scripted steps in a MockModelClient (typed for the harness).

    Args:
        steps: Steps returned by model_script().

    Returns:
        Scripted client.
    """
    return MockModelClient(list(steps))


def seed_history(  # noqa: PLR0913  # explicit seams keep the bench deterministic
    journal: Journal,
    session_id: str,
    count: int,
    *,
    clock: Clock,
    registry: InMemoryToolRegistry,
    ids: IdGen,
    principal: Principal,
    system_prompt: str = SYSTEM_PROMPT,
    compaction: bool = False,
) -> None:
    """Pre-seed a session with `count` coherent journal units (for long_history).

    Each unit is user message -> llm request -> llm response -> assistant message ->
    turn.done, with the matching text.delta and turn.done outbox events, so the
    invariant checker can validate the whole session. A trailing compaction record is
    appended when `compaction` is true.

    Args:
        journal: Journal to append to.
        session_id: Target session.
        count: Number of history units.
        clock: Clock used for lease expiry.
        registry: Registry supplying the manifest snapshot.
        ids: Id generator for seed ids.
        principal: Owner principal.
        system_prompt: Frozen system prompt of the seeded session.
        compaction: Append a compaction anchor at the end.
    """
    token = journal.acquire_lease(session_id, 600.0, clock.now())
    try:
        records: list[JournalRecord] = [
            SessionCreated(
                session_id=session_id,
                manifest=registry.manifest(),
                system_prompt=system_prompt,
                principal=principal,
            )
        ]
        events: list[ClientStreamEvent] = []
        offset = 0
        units = 0
        while units < count:
            batch = min(HISTORY_BATCH, count - units)
            for unit in range(units, units + batch):
                records.extend(_history_unit(unit, principal, ids))
                generation_id = f"seed-gen-{unit}"
                events.extend(
                    [
                        TextDelta(generation_id=generation_id, delta=f"history reply {unit}"),
                        TurnDoneEvent(stop_reason="assistant"),
                    ]
                )
            result = journal.append(
                session_id,
                offset,
                token,
                f"bench.seed:{session_id}:{offset}",
                records,
                events,
            )
            offset = result.next_offset
            units += batch
            records = []
            events = []
        if compaction and offset > 0:
            anchor = CompactionRecord(
                anchor_version=COMPACTION_ANCHOR_VERSION,
                compacted_up_to_offset=offset - 1,
                summary_messages=[ChatMessage(role="user", content="summary of seeded history")],
                manifest_snapshot=registry.manifest(),
                system_prompt=SYSTEM_PROMPT,
                next_call_seq=units,
            )
            journal.append(session_id, offset, token, f"bench.compact:{session_id}", [anchor])
    finally:
        journal.release_lease(session_id, token)


def _history_unit(unit: int, principal: Principal, _ids: IdGen) -> list[JournalRecord]:
    """Build the five coherent records of one seeded history unit.

    Args:
        unit: History unit index.
        principal: Owner principal.
        _ids: Id generator (kept for symmetry with the seeding loop).

    Returns:
        Five records forming one complete run.
    """
    run_id = f"seed-run-{unit}"
    generation_id = f"seed-gen-{unit}"
    return [
        UserMessageRecord(principal=principal, text=f"history {unit}", run_id=run_id),
        LlmRequest(
            generation_id=generation_id,
            request={"model": "mock/model", "stream": False},
            message_count=1,
            messages_sha256=sha256_hex([{"role": "user", "content": f"history {unit}"}]),
            turn=0,
            attempt=1,
            run_id=run_id,
        ),
        LlmResponse(
            generation_id=generation_id,
            response={"id": f"seed-{unit}", "model": "mock/model", "choices": []},
            usage=Usage(prompt_tokens=8, completion_tokens=4, total_tokens=12),
            cost_usd=0.0,
            run_id=run_id,
        ),
        AssistantMessage(generation_id=generation_id, text=f"history reply {unit}", run_id=run_id),
        TurnDoneRecord(stop_reason="assistant", run_id=run_id),
    ]
