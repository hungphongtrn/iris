"""Shared harness for iris core and conformance tests (memory adapters only)."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, TypeVar

from iris.adapters.memory import (
    FakeSandbox,
    FixedClock,
    InMemoryArtifactStore,
    InMemoryJournal,
    InMemoryToolRegistry,
    MockModelClient,
    SeqIdGen,
    SnapshotFakeSandbox,
)
from iris.adapters.memory.model import Step
from iris.core.loop import DriveDeps, ModelConfig, drive
from iris.core.protocols import Journal, Sandbox, ToolContext, ToolHandler
from iris.core.types import (
    ClientStreamEvent,
    ExecBudget,
    Input,
    JournalRecord,
    JournalRecordBase,
    Outcome,
    Principal,
    ToolPolicy,
    ToolSpec,
)

RecordT = TypeVar("RecordT", bound=JournalRecordBase)
"""Concrete journal record type requested by a typed harness query."""

DEFAULT_PRINCIPAL = Principal(tenant_id="tenant-1", actor_id="user-1", scopes=["sap:approve"])
SYSTEM_PROMPT = "You are an iris test agent. Use execute to call tools."


class SimulatedCrashError(BaseException):
    """Worker-death simulation raised by a crash hook.

    It deliberately subclasses BaseException (like KeyboardInterrupt) so neither
    the core nor a sandbox adapter can mistake it for a recoverable tool error and
    swallow it; tests still catch it with pytest.raises.
    """


def crash_once(point: str, step_key: str | None = None) -> Callable[[str, str], None]:
    """Crash hook that dies once at `point` (optionally only for one step key)."""
    fired = {"done": False}

    def hook(actual_point: str, actual_key: str) -> None:
        if fired["done"] or actual_point != point:
            return
        if step_key is not None and actual_key != step_key:
            return
        fired["done"] = True
        message = f"worker died at {point} ({actual_key})"
        raise SimulatedCrashError(message)

    return hook


@dataclass
class Harness:
    """Everything needed to drive one session against memory adapters."""

    clock: FixedClock
    ids: SeqIdGen
    journal: Journal
    registry: InMemoryToolRegistry
    artifacts: InMemoryArtifactStore
    sandbox: Sandbox
    model: MockModelClient
    call_counts: dict[str, int] = field(default_factory=dict)
    budget: ExecBudget = field(default_factory=ExecBudget)
    deadline_at: datetime | None = None
    approval_ttl_s: float = 3600.0
    system_prompt: str | None = SYSTEM_PROMPT
    frozen_system_prompt: bool = False
    compaction_policy: Any = None
    summarizer: Any = None
    inline_limit_bytes: int = 262_144
    max_snapshot_bytes: int | None = None

    def add_tool(  # noqa: PLR0913  # test helper exposes every ToolSpec field
        self,
        name: str,
        handler: ToolHandler,
        *,
        replay: Literal["safe", "unsafe"] = "unsafe",
        approval: Literal["none", "required"] = "none",
        required_scope: str | None = None,
        verify_with: str | None = None,
        reconcile_note: str | None = None,
        description: str = "",
    ) -> None:
        """Register a tool whose handler call count is tracked."""

        def counted(args: dict[str, Any], ctx: ToolContext) -> object:
            self.call_counts[name] = self.call_counts.get(name, 0) + 1
            return handler(args, ctx)

        spec = ToolSpec(
            name=name,
            description=description or name,
            policy=ToolPolicy(
                replay=replay,
                approval=approval,
                required_scope=required_scope,
            ),
            verify_with=verify_with,
            reconcile_note=reconcile_note,
        )
        self.registry.add_tool(spec, counted)

    def deps(self, crash_hook: Callable[[str, str], None] | None = None) -> DriveDeps:
        """Build DriveDeps for one invocation."""
        return DriveDeps(
            journal=self.journal,
            sandbox=self.sandbox,
            registry=self.registry,
            model=self.model,
            artifacts=self.artifacts,
            clock=self.clock,
            ids=self.ids,
            summarizer=self.summarizer,
            system_prompt=self.system_prompt,
            frozen_system_prompt=self.frozen_system_prompt,
            model_config=ModelConfig(model="mock/model"),
            approval_ttl_s=self.approval_ttl_s,
            compaction_policy=self.compaction_policy,
            agent_id="test-agent",
            crash_hook=crash_hook,
            inline_limit_bytes=self.inline_limit_bytes,
            max_snapshot_bytes=self.max_snapshot_bytes,
        )

    def drive(
        self,
        session_id: str,
        input: Input,  # noqa: A002  # mirrors drive()'s parameter name
        crash_hook: Callable[[str, str], None] | None = None,
    ) -> Outcome:
        """Invoke drive() with the harness budget/deadline."""
        return drive(
            session_id,
            input,
            self.deps(crash_hook),
            self.budget,
            self.deadline_at,
        )

    def records(self, session_id: str) -> list[JournalRecord]:
        """Full journal record list for a session."""
        return self.journal.read(session_id).records

    def record_types(self, session_id: str) -> list[str]:
        """Record type sequence (for assertions)."""
        return [record.type for record in self.records(session_id)]

    def records_of(self, session_id: str, record_type: type[RecordT]) -> list[RecordT]:
        """All records of one concrete type, narrowed for static checking."""
        return [record for record in self.records(session_id) if isinstance(record, record_type)]

    def stream(self, session_id: str) -> list[ClientStreamEvent]:
        """All client stream events committed so far."""
        return self.journal.read_stream(session_id, 0, limit=1_000_000).events

    def stream_types(self, session_id: str) -> list[str]:
        """Stream event type sequence."""
        return [event.type for event in self.stream(session_id)]

    def advance(self, seconds: float) -> None:
        """Advance the fixed clock."""
        self.clock.advance(seconds)


def make_harness(  # noqa: PLR0913  # test factory with keyword-only options
    steps: list[Step] | None = None,
    *,
    sandbox: Sandbox | None = None,
    budget: ExecBudget | None = None,
    deadline_at: datetime | None = None,
    approval_ttl_s: float = 3600.0,
    model: MockModelClient | None = None,
    journal: Journal | None = None,
) -> Harness:
    """Build a harness with memory adapters and a scripted model."""
    clock = FixedClock(datetime(2026, 12, 23, tzinfo=UTC))
    return Harness(
        clock=clock,
        ids=SeqIdGen(),
        journal=journal if journal is not None else InMemoryJournal(clock=clock.now),
        registry=InMemoryToolRegistry(),
        artifacts=InMemoryArtifactStore(),
        sandbox=sandbox or FakeSandbox(),
        model=model or MockModelClient(steps or []),
        budget=budget or ExecBudget(),
        deadline_at=deadline_at,
        approval_ttl_s=approval_ttl_s,
    )


def snapshot_sandbox() -> SnapshotFakeSandbox:
    """Snapshot-capable fake sandbox."""
    return SnapshotFakeSandbox()


def deadline_in(clock: FixedClock, seconds: float) -> datetime:
    """Deadline helper relative to the fixed clock."""
    return clock.now() + timedelta(seconds=seconds)
