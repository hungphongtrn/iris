"""Caller-identity resolution for proxy events at the Lambda edge.

The event body is untrusted. For API Gateway / Function URL proxy events the
caller identity comes from the authenticated request context (IAM, JWT or a
Lambda authorizer), never from the body. Direct Lambda invokes are trusted
internal callers (EventBridge wakes, a chat platform backend) and may carry the
principal in the envelope body; see README "Trust boundary".
"""

from __future__ import annotations

import fnmatch
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, cast

from iris.core.types import Principal

if TYPE_CHECKING:
    from collections.abc import Mapping

DEFAULT_TENANT_CLAIMS = ("tenant_id", "custom:tenant_id", "org_id", "organization_id")
"""JWT claim names checked, in order, for the caller tenant."""

DEFAULT_ACTOR_CLAIMS = ("sub", "client_id", "username")
"""JWT claim names checked, in order, for the caller actor."""


@dataclass(frozen=True, slots=True)
class IamPrincipalRule:
    """IAM caller ARN (glob pattern) mapped to a tenant, scopes and optional actor."""

    tenant_id: str
    scopes: tuple[str, ...] = ()
    actor_id: str | None = None


class PrincipalResolver(Protocol):
    """Resolve the authenticated caller from a proxy event's request context."""

    def resolve(self, event: Mapping[str, object]) -> Principal | None:
        """Return the caller Principal, or None when the event carries no identity."""
        ...


@dataclass(frozen=True, slots=True)
class RequestContextPrincipalResolver:
    """Resolve Principal from IAM, JWT or Lambda-authorizer request context.

    Unmapped IAM callers resolve to None (fail closed): deployments must list the
    caller roles they trust in IRIS_PRINCIPAL_MAP.
    """

    iam_rules: Mapping[str, IamPrincipalRule] = field(default_factory=dict)
    tenant_claims: tuple[str, ...] = DEFAULT_TENANT_CLAIMS

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> RequestContextPrincipalResolver:
        """Build from IRIS_PRINCIPAL_MAP JSON (ARN glob -> tenant/scopes/actor).

        Args:
            env: Environment mapping.

        Returns:
            A resolver with the configured IAM rules.

        Raises:
            ValueError: The JSON is invalid or a rule is missing tenant_id.
            TypeError: The JSON value or a rule field has the wrong type.
        """
        raw = env.get("IRIS_PRINCIPAL_MAP", "").strip()
        if not raw:
            return cls()
        try:
            parsed = json.loads(raw)
        except ValueError as exc:
            msg = "IRIS_PRINCIPAL_MAP must be valid JSON"
            raise ValueError(msg) from exc
        if not isinstance(parsed, dict):
            msg = "IRIS_PRINCIPAL_MAP must be a JSON object"
            raise TypeError(msg)
        rules: dict[str, IamPrincipalRule] = {}
        for pattern, value in cast("dict[str, object]", parsed).items():
            rules[pattern] = _iam_rule(pattern, value)
        return cls(iam_rules=rules)

    def resolve(self, event: Mapping[str, object]) -> Principal | None:
        """Resolve the caller from requestContext.authorizer or requestContext.identity.

        Args:
            event: Raw proxy event mapping.

        Returns:
            The caller Principal, or None when no identity is present or mappable.
        """
        context = event.get("requestContext")
        if not isinstance(context, dict):
            return None
        ctx = cast("dict[str, object]", context)
        authorizer = ctx.get("authorizer")
        if isinstance(authorizer, dict):
            resolved = self._from_authorizer(cast("dict[str, object]", authorizer))
            if resolved is not None:
                return resolved
        identity = ctx.get("identity")
        if isinstance(identity, dict):
            return self._from_iam_identity(cast("dict[str, object]", identity))
        return None

    def _from_authorizer(self, authorizer: Mapping[str, object]) -> Principal | None:
        """Resolve from JWT claims, IAM caller ARN, or flat Lambda-authorizer fields."""
        jwt = authorizer.get("jwt")
        if isinstance(jwt, dict):
            claims = cast("dict[str, object]", jwt).get("claims")
            if isinstance(claims, dict):
                resolved = self._from_claims(cast("dict[str, object]", claims))
                if resolved is not None:
                    return resolved
        iam = authorizer.get("iam")
        if isinstance(iam, dict):
            iam_values = cast("dict[str, object]", iam)
            for key in ("callerArn", "userArn"):
                arn = iam_values.get(key)
                if isinstance(arn, str):
                    resolved = self._from_arn(arn)
                    if resolved is not None:
                        return resolved
        return self._from_flat_authorizer(authorizer)

    def _from_claims(self, claims: Mapping[str, object]) -> Principal | None:
        """Map JWT claims to a Principal (tenant claim is required)."""
        tenant = _first_string(claims, self.tenant_claims)
        if tenant is None:
            return None
        actor = _first_string(claims, DEFAULT_ACTOR_CLAIMS) or "unknown"
        scopes = _scopes_from(claims.get("scope") or claims.get("scopes"))
        return Principal(tenant_id=tenant, actor_id=actor, scopes=scopes)

    def _from_flat_authorizer(self, authorizer: Mapping[str, object]) -> Principal | None:
        """Map a Lambda authorizer context (flat string values) to a Principal."""
        tenant = _first_string(authorizer, self.tenant_claims)
        if tenant is None:
            return None
        actor = _first_string(authorizer, ("principalId", *DEFAULT_ACTOR_CLAIMS)) or "unknown"
        scopes = _scopes_from(authorizer.get("scopes") or authorizer.get("scope"))
        return Principal(tenant_id=tenant, actor_id=actor, scopes=scopes)

    def _from_iam_identity(self, identity: Mapping[str, object]) -> Principal | None:
        """Map a REST API (v1) requestContext.identity to a Principal."""
        arn = identity.get("userArn") or identity.get("caller")
        if isinstance(arn, str):
            return self._from_arn(arn)
        return None

    def _from_arn(self, arn: str) -> Principal | None:
        """Map an IAM caller ARN through the configured glob rules (fail closed)."""
        for pattern, rule in self.iam_rules.items():
            if fnmatch.fnmatchcase(arn, pattern):
                return Principal(
                    tenant_id=rule.tenant_id,
                    actor_id=rule.actor_id or arn,
                    scopes=list(rule.scopes),
                )
        return None


def _first_string(values: Mapping[str, object], names: tuple[str, ...]) -> str | None:
    """Return the first non-empty string value among names."""
    for name in names:
        value = values.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _scopes_from(value: object) -> list[str]:
    """Normalize scopes from a space/comma string or a list of strings."""
    if isinstance(value, str):
        return [scope for scope in value.replace(",", " ").split() if scope]
    if isinstance(value, (list, tuple)):
        return [scope for scope in value if isinstance(scope, str) and scope]
    return []


def _iam_rule(pattern: str, value: object) -> IamPrincipalRule:
    """Validate one IRIS_PRINCIPAL_MAP entry."""
    if isinstance(value, str):
        return IamPrincipalRule(tenant_id=value)
    if not isinstance(value, dict):
        msg = f"IRIS_PRINCIPAL_MAP[{pattern!r}] must be a tenant string or an object"
        raise TypeError(msg)
    data = cast("dict[str, object]", value)
    tenant = data.get("tenant_id")
    if not isinstance(tenant, str) or not tenant:
        msg = f"IRIS_PRINCIPAL_MAP[{pattern!r}] requires a non-empty tenant_id"
        raise ValueError(msg)
    actor = data.get("actor_id")
    if actor is not None and not isinstance(actor, str):
        msg = f"IRIS_PRINCIPAL_MAP[{pattern!r}].actor_id must be a string"
        raise TypeError(msg)
    return IamPrincipalRule(
        tenant_id=tenant,
        scopes=tuple(_scopes_from(data.get("scopes"))),
        actor_id=actor,
    )


__all__ = [
    "DEFAULT_ACTOR_CLAIMS",
    "DEFAULT_TENANT_CLAIMS",
    "IamPrincipalRule",
    "PrincipalResolver",
    "RequestContextPrincipalResolver",
]
