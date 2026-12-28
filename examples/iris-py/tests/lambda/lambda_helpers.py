"""Shared helpers for Lambda handler unit tests."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast

import httpx

from examples.sap_agent import build_agent
from examples.sap_agent.scenario import build_mock_transport
from examples.sap_agent.tools import AGENT_ID, SYSTEM_PROMPT, build_registry
from iris.adapters.lambda_.handler import handler
from iris.adapters.lambda_.runtime import AgentBuildContext, Runtime
from iris.adapters.memory import (
    FixedClock,
    InMemoryArtifactStore,
    InMemoryJournal,
    InMemoryScheduler,
    InMemoryStreamSink,
    MockModelClient,
    SeqIdGen,
)
from iris.adapters.monty import MontySandbox
from iris.adapters.openrouter import OpenRouterClient
from iris.core.loop import ModelConfig

if TYPE_CHECKING:
    from collections.abc import Mapping

    from examples.sap_agent.backend import SapBackend
    from iris.adapters.lambda_.principal import PrincipalResolver
    from iris.adapters.lambda_.scheduler import HostScheduler
    from iris.adapters.memory.model import Step
    from iris.core.protocols import (
        ArtifactStore,
        ModelClient,
        ToolRegistry,
    )
    from iris.core.types import Input

DEFAULT_REMAINING_MS = 300_000


class FakeContext:
    """Minimal Lambda context exposing get_remaining_time_in_millis()."""

    def __init__(self, remaining_ms: int | None = DEFAULT_REMAINING_MS) -> None:
        """Store the remaining milliseconds (None returns None)."""
        self.remaining_ms = remaining_ms

    def get_remaining_time_in_millis(self) -> int | None:
        """Return configured remaining time."""
        return self.remaining_ms


class BareContext:
    """Lambda context object without the remaining-time method."""


def as_dict(value: object) -> dict[str, object]:
    """Assert a JSON value is an object and return it typed."""
    assert isinstance(value, dict)
    return cast("dict[str, object]", value)


def as_list(value: object) -> list[object]:
    """Assert a JSON value is a list and return it."""
    assert isinstance(value, list)
    return cast("list[object]", value)


def as_str(value: object) -> str:
    """Assert a JSON value is a string and return it."""
    assert isinstance(value, str)
    return value


def stream_events(response: dict[str, object]) -> list[dict[str, object]]:
    """Return the response stream events as a list of typed dicts."""
    stream = as_dict(response["stream"])
    return [as_dict(event) for event in as_list(stream["events"])]


def stream_next_offset(response: dict[str, object]) -> int:
    """Return the response stream next_offset cursor."""
    stream = as_dict(response["stream"])
    next_offset = stream["next_offset"]
    assert isinstance(next_offset, int)
    return next_offset


def make_scripted_model(*steps: Step) -> MockModelClient:
    """Build a MockModelClient from canned steps."""
    return MockModelClient(list(steps))


def make_memory_runtime(  # noqa: PLR0913  # test factory with keyword-only options
    *,
    clock: FixedClock | None = None,
    env: Mapping[str, str] | None = None,
    model: ModelClient | None = None,
    scheduler: HostScheduler | None = None,
    artifacts: ArtifactStore | None = None,
    registry: ToolRegistry | None = None,
    backend: SapBackend | None = None,
    system_prompt: str | None = None,
    principal_resolver: PrincipalResolver | None = None,
    trust_body_principal: bool = False,
) -> Runtime:
    """Build an in-memory Runtime using the SAP agent and a mock OpenRouter transport."""
    actual_clock = clock or FixedClock(datetime(2026, 12, 23, tzinfo=UTC))
    settings: dict[str, str] = dict(env or {})
    journal = InMemoryJournal(clock=actual_clock.now)
    stream = InMemoryStreamSink(journal)
    actual_artifacts = artifacts or InMemoryArtifactStore()
    agent_context = AgentBuildContext(
        artifacts=actual_artifacts,
        env=settings,
        clock=actual_clock,
        connect=None,
    )
    if backend is not None:
        agent_id = AGENT_ID
        prompt = SYSTEM_PROMPT
        default_registry: ToolRegistry = build_registry(backend, actual_artifacts, env=settings)
    else:
        agent = build_agent(agent_context)
        agent_id = agent.agent_id
        prompt = agent.system_prompt
        default_registry = agent.registry
    actual_registry = registry or default_registry
    if model is not None:
        actual_model: ModelClient = model
    else:
        transport = build_mock_transport(settings)
        http = httpx.Client(transport=transport)
        actual_model = OpenRouterClient(
            http, api_key="sk-test", busy_limit_s=0, now=actual_clock.now
        )
    return Runtime(
        journal=journal,
        stream=stream,
        sandbox=MontySandbox(now=actual_clock.now),
        registry=actual_registry,
        model=actual_model,
        artifacts=actual_artifacts,
        scheduler=scheduler if scheduler is not None else InMemoryScheduler(),
        clock=actual_clock,
        ids=SeqIdGen(),
        system_prompt=prompt if system_prompt is None else system_prompt,
        model_config=ModelConfig(model="mock/model"),
        agent_id=agent_id,
        principal_resolver=principal_resolver,
        trust_body_principal=trust_body_principal,
    )


def user_input(text: str, *, scopes: list[str] | None = None) -> dict[str, object]:
    """Build a user.message Input JSON dict."""
    return {
        "type": "user.message",
        "principal": {
            "tenant_id": "acme",
            "actor_id": "alice",
            "scopes": scopes if scopes is not None else ["sap:request"],
        },
        "text": text,
    }


def approve_input(call_id: str, scopes: list[str] | None = None) -> dict[str, object]:
    """Build an approval.decision Input JSON dict."""
    return {
        "type": "approval.decision",
        "call_id": call_id,
        "approved": True,
        "approver": {
            "tenant_id": "acme",
            "actor_id": "manager",
            "scopes": scopes if scopes is not None else ["sap:approve"],
        },
    }


def invoke(
    runtime: Runtime,
    event: object,
    *,
    remaining_ms: int = DEFAULT_REMAINING_MS,
) -> dict[str, object]:
    """Call handler() directly with a FakeContext."""
    return handler(event, FakeContext(remaining_ms), runtime=runtime)


def drive(
    runtime: Runtime,
    session_id: str,
    drive_input: Input | dict[str, object],
    *,
    stream_offset: int = 0,
    remaining_ms: int = DEFAULT_REMAINING_MS,
) -> dict[str, object]:
    """Invoke a drive envelope through handler()."""
    return invoke(
        runtime,
        {
            "op": "drive",
            "session_id": session_id,
            "input": drive_input,
            "stream_offset": stream_offset,
        },
        remaining_ms=remaining_ms,
    )
