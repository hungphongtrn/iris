"""Shared setup for lead-filed Lambda edge repros (round 1)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast

from iris.adapters.lambda_.handler import handler
from iris.adapters.lambda_.principal import (
    IamPrincipalRule,
    PrincipalResolver,
    RequestContextPrincipalResolver,
)
from iris.adapters.lambda_.runtime import Runtime
from iris.adapters.memory import (
    FakeSandbox,
    FixedClock,
    InMemoryArtifactStore,
    InMemoryJournal,
    InMemoryScheduler,
    InMemoryStreamSink,
    InMemoryToolRegistry,
    MockModelClient,
    SeqIdGen,
    chat_response,
)
from iris.core.loop import ModelConfig
from iris.core.types import Principal, ToolPolicy, ToolSpec, UserMessageRecord

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from iris.adapters.memory.model import Step
    from iris.core.protocols import ToolContext

TENANT_A_ARN = "arn:aws:iam::111111111111:role/tenant-a-caller"
TENANT_B_ARN = "arn:aws:iam::222222222222:role/tenant-b-caller"

PRINCIPAL_A = Principal(tenant_id="tenant-a", actor_id="alice", scopes=["sap:request", "approve"])
PRINCIPAL_B = Principal(tenant_id="tenant-b", actor_id="mallory", scopes=["sap:request", "approve"])

SESSION_ID = "lead-session"


class FakeContext:
    """Minimal Lambda context with enough remaining time."""

    def get_remaining_time_in_millis(self) -> int:
        """Return a generous remaining time."""
        return 300_000


def _danger_handler(args: dict[str, object], ctx: ToolContext) -> object:
    """Trivial approval-gated tool used by the tenant tests."""
    return {"ok": True, "actor": ctx.principal.actor_id, "args": args}


def make_runtime(
    *,
    steps: Sequence[Step] | None = None,
    resolver: PrincipalResolver | None = None,
    trust_body_principal: bool = False,
    approval_tool: bool = False,
) -> Runtime:
    """Build an in-memory Runtime with an optional principal resolver."""
    clock = FixedClock(datetime(2026, 12, 23, tzinfo=UTC))
    journal = InMemoryJournal(clock=clock.now)
    registry = InMemoryToolRegistry()
    if approval_tool:
        registry.add_tool(
            ToolSpec(
                name="danger",
                description="requires approval",
                policy=ToolPolicy(replay="unsafe", approval="required", required_scope="approve"),
            ),
            _danger_handler,
        )
    model = MockModelClient(list(steps or [chat_response(content="ok")]))
    return Runtime(
        journal=journal,
        stream=InMemoryStreamSink(journal),
        sandbox=FakeSandbox(),
        registry=registry,
        model=model,
        artifacts=InMemoryArtifactStore(),
        scheduler=InMemoryScheduler(),
        clock=clock,
        ids=SeqIdGen(),
        system_prompt="sys",
        model_config=ModelConfig(model="mock/model"),
        agent_id="test-agent",
        principal_resolver=resolver,
        trust_body_principal=trust_body_principal,
    )


def tenant_resolver() -> RequestContextPrincipalResolver:
    """Resolver mapping the two test IAM callers to tenant-a and tenant-b."""
    return RequestContextPrincipalResolver(
        iam_rules={
            TENANT_A_ARN: IamPrincipalRule(tenant_id="tenant-a", scopes=("sap:request", "approve")),
            TENANT_B_ARN: IamPrincipalRule(tenant_id="tenant-b", scopes=("sap:request", "approve")),
        }
    )


def invoke(runtime: Runtime, event: object) -> dict[str, object]:
    """Call handler() directly with a fake Lambda context."""
    return handler(event, FakeContext(), runtime=runtime)


def proxy_event(
    body: Mapping[str, object],
    *,
    caller_arn: str | None = None,
    claims: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Build an HTTP API (v2) proxy event carrying an optional authorizer context."""
    request_context: dict[str, object] = {"http": {"method": "POST", "path": "/"}}
    if caller_arn is not None:
        request_context["authorizer"] = {"iam": {"callerArn": caller_arn, "userArn": caller_arn}}
    if claims is not None:
        request_context["authorizer"] = {"jwt": {"claims": dict(claims)}}
    return {
        "version": "2.0",
        "requestContext": request_context,
        "body": json.dumps(dict(body)),
        "isBase64Encoded": False,
    }


def principal_json(principal: Principal) -> dict[str, object]:
    """Dump a Principal as the envelope body shape."""
    return cast("dict[str, object]", principal.model_dump(mode="json"))


def user_input(text: str, principal: Principal = PRINCIPAL_A) -> dict[str, object]:
    """Build a user.message Input JSON object."""
    return {
        "type": "user.message",
        "principal": principal_json(principal),
        "text": text,
    }


def approval_input(call_id: str, approver: Principal = PRINCIPAL_A) -> dict[str, object]:
    """Build an approval.decision Input JSON object."""
    return {
        "type": "approval.decision",
        "call_id": call_id,
        "approved": True,
        "approver": principal_json(approver),
    }


def response_payload(response: Mapping[str, object]) -> dict[str, object]:
    """Return the JSON payload of a proxy or plain handler response."""
    body = response.get("body")
    if isinstance(body, str):
        parsed = json.loads(body)
        assert isinstance(parsed, dict)
        return cast("dict[str, object]", parsed)
    return dict(response)


def response_status(response: Mapping[str, object]) -> int:
    """Return the HTTP status of a proxy response or the payload status."""
    status = response.get("statusCode", response_payload(response).get("status", 200))
    assert isinstance(status, int)
    return status


def user_message_record(runtime: Runtime, session_id: str) -> UserMessageRecord:
    """Return the first journaled user.message record for a session."""
    return next(
        record
        for record in runtime.journal.read(session_id).records
        if isinstance(record, UserMessageRecord)
    )
