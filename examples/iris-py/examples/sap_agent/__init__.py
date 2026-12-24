"""Mock SAP order agent: tools + skills only, plus scripted OpenRouter scenarios.

The package exposes `build_agent(context)` for the Lambda runtime composition root
and `scenario.build_mock_transport(env)` for wire-level mock OpenRouter runs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from examples.sap_agent.backend import (
    InMemorySapBackend,
    PostgresSapBackend,
    SapConfig,
)
from examples.sap_agent.tools import AGENT_ID, SYSTEM_PROMPT, build_registry

if TYPE_CHECKING:
    from iris.adapters.lambda_.runtime import AgentBuildContext, AgentDefinition

__all__ = ["AGENT_ID", "SYSTEM_PROMPT", "build_agent", "build_registry"]


def build_agent(context: AgentBuildContext) -> AgentDefinition:
    """Build the SAP agent definition (prompt + registry) for one runtime."""
    from iris.adapters.lambda_.runtime import AgentDefinition  # noqa: PLC0415  # avoids import cycle at module load

    config = SapConfig.from_env(context.env)
    if context.connect is not None:
        backend = PostgresSapBackend(context.connect, clock=context.clock, config=config)
    else:
        backend = InMemorySapBackend(clock=context.clock, config=config)
    registry = build_registry(backend, context.artifacts, env=context.env)
    return AgentDefinition(
        agent_id=AGENT_ID,
        system_prompt=SYSTEM_PROMPT,
        registry=registry,
    )
