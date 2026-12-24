"""The mock SAP agent's tools and skill registry (tools + skills only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from iris.adapters.memory.registry import InMemoryToolRegistry
from iris.core.types import SkillSpec, ToolPolicy, ToolSpec

if TYPE_CHECKING:
    from collections.abc import Mapping

    from examples.sap_agent.backend import SapBackend
    from iris.core.protocols import ArtifactStore, ToolContext, ToolHandler, ToolRegistry

AGENT_ID = "sap-order-agent"
SKILL_NAME = "sap_order_change"
DEFAULT_LIST_SPILL_BYTES = 2048
"""sap.list_orders payloads larger than this are stored as an ArtifactRef."""

SYSTEM_PROMPT = (
    "You are the iris SAP order assistant. You can only act by writing Python code "
    "for the single static execute tool. Inside execute code call host functions: "
    "tools.call(name, args) to invoke SAP tools, tools.search(query)/tools.describe(name) "
    "to discover tools, skills.load(name) to load a procedure, and artifacts.read(id) to "
    "read spilled artifacts. Always follow the sap_order_change skill for order changes. "
    "Unsafe changes require approval and may return status=unconfirmed when their outcome "
    "is unknown: never retry blindly, verify with sap.order_status (or sap.get_order) "
    "first, then report the verified result."
)

SKILLS_DIR = Path(__file__).resolve().with_name("skills")


def _str_arg(args: dict[str, Any], key: str) -> str | None:
    """Extract a non-empty string argument."""
    value = args.get(key)
    return value if isinstance(value, str) and value else None


def _positive_int_arg(args: dict[str, Any], key: str) -> int | None:
    """Extract a positive integer argument (rejecting bools)."""
    value = args.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    return value


def _spill_threshold(env: Mapping[str, str]) -> int:
    """Read the list spill threshold from env."""
    raw = env.get("IRIS_SAP_LIST_SPILL_BYTES", "").strip()
    if not raw:
        return DEFAULT_LIST_SPILL_BYTES
    try:
        threshold = int(raw)
    except ValueError as exc:
        msg = f"IRIS_SAP_LIST_SPILL_BYTES must be an integer, got {raw!r}"
        raise ValueError(msg) from exc
    return max(threshold, 1)


def _load_skill() -> SkillSpec:
    """Load the sap_order_change markdown skill from disk."""
    content = (SKILLS_DIR / f"{SKILL_NAME}.md").read_text(encoding="utf-8")
    return SkillSpec(
        name=SKILL_NAME,
        description="Safe procedure to change a SAP order quantity and verify the result.",
        content=content,
    )


def _get_order_handler(backend: SapBackend) -> ToolHandler:
    """Build the safe sap.get_order handler."""

    def get_order(args: dict[str, Any], _ctx: ToolContext) -> object:
        order_id = _str_arg(args, "order_id")
        if order_id is None:
            return {"status": "error", "code": "invalid_arguments", "field": "order_id"}
        order = backend.get_order(order_id)
        if order is None:
            return {"status": "not_found", "order_id": order_id}
        return order

    return get_order


def _list_orders_handler(
    backend: SapBackend, artifacts: ArtifactStore, spill_threshold: int
) -> ToolHandler:
    """Build the sap.list_orders handler that spills large payloads to artifacts."""

    def list_orders(args: dict[str, Any], _ctx: ToolContext) -> object:
        query = args.get("query")
        if query is not None and not isinstance(query, str):
            return {"status": "error", "code": "invalid_arguments", "field": "query"}
        orders = backend.list_orders(query)
        payload = json.dumps(orders, separators=(",", ":"), sort_keys=True).encode("utf-8")
        if len(payload) >= spill_threshold:
            return artifacts.put(payload, "application/json")
        return orders

    return list_orders


def _change_order_handler(backend: SapBackend) -> ToolHandler:
    """Build the unsafe sap.change_order handler."""

    def change_order(args: dict[str, Any], ctx: ToolContext) -> object:
        order_id = _str_arg(args, "order_id")
        quantity = _positive_int_arg(args, "quantity")
        if order_id is None or quantity is None:
            return {
                "status": "error",
                "code": "invalid_arguments",
                "expected": {"order_id": "string", "quantity": "positive integer"},
            }
        return backend.change_order(order_id, quantity, correlation_id=ctx.correlation_id)

    return change_order


def _order_status_handler(backend: SapBackend) -> ToolHandler:
    """Build the safe sap.order_status verification handler."""

    def order_status(args: dict[str, Any], _ctx: ToolContext) -> object:
        order_id = _str_arg(args, "order_id")
        if order_id is None:
            return {"status": "error", "code": "invalid_arguments", "field": "order_id"}
        status = backend.order_status(order_id)
        if status is None:
            return {"status": "not_found", "order_id": order_id}
        return status

    return order_status


def _get_order_spec() -> ToolSpec:
    """ToolSpec for sap.get_order."""
    return ToolSpec(
        name="sap.get_order",
        description="Fetch a SAP sales order by id (safe read).",
        input_schema={
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
            "additionalProperties": False,
        },
        policy=ToolPolicy(replay="safe", approval="none"),
    )


def _list_orders_spec() -> ToolSpec:
    """ToolSpec for sap.list_orders."""
    return ToolSpec(
        name="sap.list_orders",
        description=(
            "List SAP sales orders; large results are spilled to an ArtifactRef "
            "readable with artifacts.read."
        ),
        input_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "additionalProperties": False,
        },
        policy=ToolPolicy(replay="safe", approval="none"),
    )


def _change_order_spec() -> ToolSpec:
    """ToolSpec for sap.change_order (unsafe, approval required)."""
    return ToolSpec(
        name="sap.change_order",
        description=(
            "Change the quantity of a SAP sales order. Requires approval with scope "
            "sap:approve; may time out after applying (unconfirmed) or return pending "
            "when SAP is busy."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
                "quantity": {"type": "integer", "minimum": 1},
            },
            "required": ["order_id", "quantity"],
            "additionalProperties": False,
        },
        policy=ToolPolicy(replay="unsafe", approval="required", required_scope="sap:approve"),
        verify_with="sap.order_status",
        reconcile_note=(
            "Call sap.order_status (or sap.get_order) for the order before any retry; "
            "confirm quantity and revision to see whether the change was applied."
        ),
    )


def _order_status_spec() -> ToolSpec:
    """ToolSpec for sap.order_status."""
    return ToolSpec(
        name="sap.order_status",
        description="Check an order's current quantity/status/revision (safe verify).",
        input_schema={
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
            "additionalProperties": False,
        },
        policy=ToolPolicy(replay="safe", approval="none"),
    )


def build_registry(
    backend: SapBackend,
    artifacts: ArtifactStore,
    *,
    env: Mapping[str, str] | None = None,
) -> ToolRegistry:
    """Build the SAP tool + skill registry for one agent runtime."""
    spill_threshold = _spill_threshold(env or {})
    registry = InMemoryToolRegistry()
    registry.add_tool(_get_order_spec(), _get_order_handler(backend))
    registry.add_tool(
        _list_orders_spec(), _list_orders_handler(backend, artifacts, spill_threshold)
    )
    registry.add_tool(_change_order_spec(), _change_order_handler(backend))
    registry.add_tool(_order_status_spec(), _order_status_handler(backend))
    registry.add_skill(_load_skill())
    return registry


__all__ = [
    "AGENT_ID",
    "DEFAULT_LIST_SPILL_BYTES",
    "SKILLS_DIR",
    "SKILL_NAME",
    "SYSTEM_PROMPT",
    "build_registry",
]
