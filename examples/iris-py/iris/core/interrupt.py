"""What ending a run early appends: cancel, interrupt and supersede share it.

Nothing here appends. The caller commits these records and events together with
whatever ends the run (`turn.done`, or the `user.message` that supersedes it).

SPEC §5.2, §5.5.
"""

from collections.abc import Collection
from typing import Literal

from iris.core.bridge import SessionLog, unconfirmed_for
from iris.core.canonical import canonical_json
from iris.core.protocols import ArtifactStore, ToolRegistry
from iris.core.spill import cap_content
from iris.core.types import (
    ClientStreamEvent,
    ExecuteResultRecord,
    GenerationAborted,
    JournalRecord,
    StepCompleted,
    StepPending,
    StepStarted,
    StepUnconfirmed,
    ToolCall,
    ToolCompletedEvent,
    Unconfirmed,
)

WORKER_INTERRUPTED = "worker_interrupted"


def step_index(step_key: str) -> int:
    """Parse the sequential tool-call index out of a `{run}.t{turn}.c{n}` step key."""
    try:
        return int(step_key.rsplit(".c", 1)[1])
    except (IndexError, ValueError):
        return 0


def unanswered_calls(log: SessionLog, run_id: str) -> list[ToolCall]:
    """Tool calls of the run's last assistant message that have no result.

    Uses the log's per-run indexes; a call is resolved when as many execute.result
    records exist for its id as there were earlier calls with that same id, so
    duplicate model-supplied ids each get their own execution.
    """
    assistants = log.assistant_messages_by_run.get(run_id)
    if assistants is None:
        return []
    unanswered: list[ToolCall] = []
    occurrences: dict[str, int] = {}
    for call in assistants[-1].tool_calls:
        occurrence = occurrences.get(call.id, 0)
        occurrences[call.id] = occurrence + 1
        if log.execute_result_counts.get(call.id, 0) <= occurrence:
            unanswered.append(call)
    return unanswered


def open_steps(log: SessionLog, pass_id: str) -> list[tuple[str, list[JournalRecord]]]:
    """Steps of one execute call that have no completed result, in call order."""
    keys = sorted(log.step_keys_by_pass.get(pass_id, set()), key=step_index)
    return [
        (step_key, log.step_records[step_key])
        for step_key in keys
        if not any(isinstance(record, StepCompleted) for record in log.step_records[step_key])
    ]


def unconfirm_in_flight(
    log: SessionLog,
    registry: ToolRegistry,
    run_id: str | None,
    pass_id: str | None = None,
    reason: str = "run_abandoned",
) -> tuple[list[StepUnconfirmed], list[ClientStreamEvent]]:
    """Mark the unsafe in-flight steps of a run, or of one execute pass, unconfirmed.

    A run is scanned whole: a failed pass answers its call but can leave a step in
    flight.

    SPEC §5.5.
    """
    records: list[StepUnconfirmed] = []
    events: list[ClientStreamEvent] = []
    assistants = log.assistant_messages_by_run.get(run_id or "", [])
    passes = [pass_id] if pass_id is not None else [c.id for a in assistants for c in a.tool_calls]
    for call_id in dict.fromkeys(passes):
        for step_key, journaled in open_steps(log, call_id):
            attempts = [r for r in journaled if isinstance(r, (StepStarted, StepPending))]
            if any(isinstance(r, StepUnconfirmed) for r in journaled) or not attempts:
                continue
            started = attempts[-1]
            spec = registry.get_tool(started.tool)
            if not isinstance(started, StepStarted) or (spec and spec.policy.replay == "safe"):
                continue
            records.append(
                StepUnconfirmed(
                    step_key=step_key,
                    tool=started.tool,
                    args_hash=started.args_hash,
                    unconfirmed=unconfirmed_for(registry, step_key, started.tool),
                    reason=reason,
                    pass_id=call_id,
                    run_id=run_id,
                )
            )
            events.append(
                ToolCompletedEvent(step_key=step_key, tool=started.tool, status="unconfirmed")
            )
    return records, events


def pass_unconfirmed(
    log: SessionLog, pass_id: str, marking: list[StepUnconfirmed]
) -> list[Unconfirmed]:
    """Every unconfirmed step of one execute call, journaled or in `marking`, in step order."""
    marked = {r.step_key: r.unconfirmed for r in marking if r.pass_id == pass_id}
    for step_key, journaled in open_steps(log, pass_id):
        stored = [r.unconfirmed for r in journaled if isinstance(r, StepUnconfirmed)]
        marked.update((step_key, unconfirmed) for unconfirmed in stored)
    return [marked[key] for key in sorted(marked, key=step_index)]


def _completed_calls(log: SessionLog, pass_id: str) -> list[dict[str, object]]:
    """The steps of one execute call that finished, with what each returned."""
    entries: list[dict[str, object]] = []
    for step_key in sorted(log.step_keys_by_pass.get(pass_id, set()), key=step_index):
        records = log.step_records[step_key]
        completed = next((r for r in records if isinstance(r, StepCompleted)), None)
        if completed is None:
            continue
        named = [r.tool for r in records if isinstance(r, (StepStarted, StepCompleted))]
        entry: dict[str, object] = {
            "step_key": step_key,
            "tool": next((tool for tool in named if tool is not None), None),
        }
        ref = completed.artifact or completed.result_artifact
        if ref is None:
            entry["result"] = completed.result
        else:
            entry["artifact"] = ref.model_dump(mode="json")
        entries.append(entry)
    return entries


def abandoned_generation(
    log: SessionLog, run_id: str | None, reported: Collection[str]
) -> list[ClientStreamEvent]:
    """`generation.aborted` for a request a dead worker left without a response.

    Its text, if any was streamed, is not kept. `reported` holds the generations this
    invocation already accounted for.

    SPEC §5.3.
    """
    requests = log.llm_requests_by_run.get(run_id or "")
    if requests is None:
        return []
    generation_id = requests[-1].generation_id
    if generation_id in log.responded_generations or generation_id in reported:
        return []
    return [GenerationAborted(generation_id=generation_id, reason=WORKER_INTERRUPTED)]


def answer_abandoned_calls(  # noqa: PLR0913, PLR0917  # the ports and cap the answers need
    log: SessionLog,
    registry: ToolRegistry,
    artifacts: ArtifactStore,
    max_bytes: int,
    run_id: str,
    status: Literal["cancelled", "superseded"],
) -> tuple[list[JournalRecord], list[ClientStreamEvent]]:
    """Mark in-flight steps unconfirmed and answer every unanswered call of a run.

    The content of each `execute.result` is a pure function of the journal.

    SPEC §5.2.
    """
    marking, events = unconfirm_in_flight(log, registry, run_id)
    records: list[JournalRecord] = [*marking]
    for call in unanswered_calls(log, run_id):
        calls = _completed_calls(log, call.id)
        content: dict[str, object] = {"status": status, "completed_calls": calls}
        keep: dict[str, object] = {
            "status": status,
            "completed_calls": [{"step_key": c["step_key"], "tool": c["tool"]} for c in calls],
        }
        listed = [u.model_dump(mode="json") for u in pass_unconfirmed(log, call.id, marking)]
        if listed:
            content["unconfirmed"] = keep["unconfirmed"] = listed
        capped, ref = cap_content(artifacts, canonical_json(content), max_bytes, keep)
        records.append(
            ExecuteResultRecord(
                tool_call_id=call.id,
                content=capped if isinstance(capped, str) else canonical_json(capped),
                status="error",
                artifact=ref,
                run_id=run_id,
            )
        )
    return records, events
