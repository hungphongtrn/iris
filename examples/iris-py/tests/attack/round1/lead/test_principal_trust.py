"""R1-LEAD-01: proxy events must not trust the Principal from the request body.

The body is attacker-controlled. For Function URL / API Gateway proxy events the
caller identity must come from the authenticated request context (IAM caller ARN,
JWT claims or a Lambda authorizer), mapped to tenant/scopes by configuration.
Body-supplied principals are only honored with the explicit dev flag
IRIS_TRUST_BODY_PRINCIPAL=1. Direct invokes are trusted internal callers.
"""

from __future__ import annotations

from tests.attack.round1.lead.helpers import (
    PRINCIPAL_A,
    PRINCIPAL_B,
    TENANT_A_ARN,
    invoke,
    make_runtime,
    principal_json,
    proxy_event,
    response_payload,
    response_status,
    tenant_resolver,
    user_input,
    user_message_record,
)


def test_proxy_drive_uses_iam_caller_mapping_not_body_principal() -> None:
    """An IAM caller mapped to tenant-a cannot claim tenant-b/scopes via the body."""
    runtime = make_runtime(resolver=tenant_resolver())
    event = proxy_event(
        {
            "op": "drive",
            "session_id": "lead-iam",
            "input": user_input("hello", principal=PRINCIPAL_B),
        },
        caller_arn=TENANT_A_ARN,
    )
    response = invoke(runtime, event)
    assert response_status(response) == 200
    record = user_message_record(runtime, "lead-iam")
    assert record.principal.tenant_id == "tenant-a"
    assert record.principal.actor_id == TENANT_A_ARN
    assert record.principal.scopes == ["sap:request", "approve"]


def test_proxy_drive_without_request_context_identity_rejects_body_principal() -> None:
    """No authenticated identity means the body principal must be rejected."""
    runtime = make_runtime()
    event = proxy_event(
        {
            "op": "drive",
            "session_id": "lead-anon",
            "input": user_input("hello", principal=PRINCIPAL_A),
        }
    )
    response = invoke(runtime, event)
    assert response_payload(response).get("ok") is False
    assert response_status(response) in {401, 403}
    assert runtime.journal.read("lead-anon").records == []


def test_trust_body_principal_flag_is_the_explicit_local_dev_opt_in() -> None:
    """IRIS_TRUST_BODY_PRINCIPAL=1 keeps mock/local invocations working."""
    runtime = make_runtime(trust_body_principal=True)
    event = proxy_event(
        {
            "op": "drive",
            "session_id": "lead-trust",
            "input": user_input("hello", principal=PRINCIPAL_B),
        }
    )
    response = invoke(runtime, event)
    assert response_status(response) == 200
    record = user_message_record(runtime, "lead-trust")
    assert record.principal.tenant_id == "tenant-b"


def test_direct_invoke_keeps_the_body_principal_for_internal_callers() -> None:
    """EventBridge wakes and backend invokes are trusted and carry the principal."""
    runtime = make_runtime()
    response = invoke(
        runtime,
        {
            "op": "drive",
            "session_id": "lead-direct",
            "input": user_input("hello", principal=PRINCIPAL_A),
        },
    )
    assert response["ok"] is True
    record = user_message_record(runtime, "lead-direct")
    assert record.principal.tenant_id == "tenant-a"


def test_jwt_authorizer_claims_become_the_principal() -> None:
    """JWT claims (sub/tenant_id/scope) are the identity for HTTP API JWT auth."""
    runtime = make_runtime(resolver=tenant_resolver())
    event = proxy_event(
        {
            "op": "drive",
            "session_id": "lead-jwt",
            "input": user_input("hello", principal=PRINCIPAL_B),
        },
        claims={
            "sub": "user-7",
            "tenant_id": "tenant-jwt",
            "scope": "sap:request sap:approve",
        },
    )
    response = invoke(runtime, event)
    assert response_status(response) == 200
    record = user_message_record(runtime, "lead-jwt")
    assert record.principal.tenant_id == "tenant-jwt"
    assert record.principal.actor_id == "user-7"
    assert record.principal.scopes == ["sap:request", "sap:approve"]


def test_principal_json_is_the_envelope_shape() -> None:
    """Guard the test helper's body encoding against Principal field changes."""
    assert principal_json(PRINCIPAL_A) == {
        "tenant_id": "tenant-a",
        "actor_id": "alice",
        "scopes": ["sap:request", "approve"],
    }
