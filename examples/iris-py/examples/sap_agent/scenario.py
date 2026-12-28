"""Wire-level scripted OpenRouter scenarios for the mock SAP agent.

The scenarios are real OpenRouter chat-completions responses served by
`iris.adapters.openrouter.mock_server.MockOpenRouter`; the execute tool call
arguments contain real Monty Python code that calls `tools.call(...)` and
`skills.load(...)`.

Two stories are scripted:
  - approval + timeout/unconfirmed + verify + report (order 4711)
  - approval + Pending(busy) delay park + wake + retry + verify + report (order 4712)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import httpx

if TYPE_CHECKING:
    from collections.abc import Mapping

from iris.adapters.openrouter.mock_server import (
    MockOpenRouter,
    MockScriptItem,
    TextStep,
    ToolCallStep,
)

APPROVAL_USER_TEXT = "Please change the quantity on order 4711 to 20."
"""User message that selects the approval/unconfirmed SAP story (order 4711)."""

DELAY_USER_TEXT = "Please change the quantity on order 4712 to 9."
"""User message that selects the approval/delay-wake SAP story (order 4712)."""

SYSTEM_AND_USER_MESSAGES = 2
"""A new session's first model request contains only system + user messages."""

APPROVAL_FINAL_TEXT = (
    "Order 4711 has been updated to quantity 20 and verified with sap.order_status."
)
DELAY_FINAL_TEXT = "Order 4712 has been updated to quantity 9 and verified with sap.order_status."

APPROVAL_LOAD_CODE = (
    'sop = skills.load("sap_order_change")\n'
    'order = tools.call("sap.get_order", {"order_id": "4711"})\n'
    'print("loaded skill " + sop["name"])\n'
    '{"skill": sop["name"], "order": order}'
)
APPROVAL_CHANGE_CODE = (
    'result = tools.call("sap.change_order", {"order_id": "4711", "quantity": 20})\n'
    'print("change call returned")\n'
    "result"
)
APPROVAL_VERIFY_CODE = (
    'status = tools.call("sap.order_status", {"order_id": "4711"})\n'
    'print("verified order status")\n'
    "status"
)
DELAY_CHANGE_CODE = (
    'sop = skills.load("sap_order_change")\n'
    'print("loaded skill " + sop["name"])\n'
    'result = tools.call("sap.change_order", {"order_id": "4712", "quantity": 9})\n'
    "result"
)
DELAY_VERIFY_CODE = (
    'status = tools.call("sap.order_status", {"order_id": "4712"})\n'
    'print("verified order status")\n'
    "status"
)


def approval_script() -> list[MockScriptItem]:
    """Script for the full SAP story: skill -> get -> change -> park -> timeout -> verify."""
    return [
        ToolCallStep.for_code(APPROVAL_LOAD_CODE, call_id="call_sap_load_4711"),
        ToolCallStep.for_code(APPROVAL_CHANGE_CODE, call_id="call_sap_change_4711"),
        ToolCallStep.for_code(APPROVAL_VERIFY_CODE, call_id="call_sap_verify_4711"),
        TextStep(text=APPROVAL_FINAL_TEXT),
    ]


def delay_script() -> list[MockScriptItem]:
    """Script for the delay-park story: skill -> change -> busy park -> wake -> verify."""
    return [
        ToolCallStep.for_code(DELAY_CHANGE_CODE, call_id="call_sap_change_4712"),
        ToolCallStep.for_code(DELAY_VERIFY_CODE, call_id="call_sap_verify_4712"),
        TextStep(text=DELAY_FINAL_TEXT),
    ]


def _request_json(request: httpx.Request) -> dict[str, Any]:
    """Parse a chat-completions request body into a dict."""
    try:
        parsed = json.loads(request.content or b"{}")
    except ValueError:
        return {}
    return cast("dict[str, Any]", parsed) if isinstance(parsed, dict) else {}


def _first_user_text(body: dict[str, Any]) -> tuple[str, int]:
    """Return (first user message text, total message count) from a request body."""
    messages = body.get("messages")
    if not isinstance(messages, list):
        return "", 0
    entries = cast("list[object]", messages)
    for entry in entries:
        if isinstance(entry, dict):
            message = cast("dict[str, object]", entry)
            content = message.get("content")
            if isinstance(content, list):
                # Block form, sent to models whose prompt cache is asked for with markers.
                blocks = cast("list[dict[str, str]]", content)
                content = "".join(block.get("text", "") for block in blocks)
            if message.get("role") == "user" and isinstance(content, str):
                return content, len(entries)
    return "", len(entries)


@dataclass(slots=True)
class _Channel:
    """One scripted MockOpenRouter bound to a session's first user message."""

    server: MockOpenRouter
    transport: httpx.MockTransport


class SapScenarioRouter:
    """Route OpenRouter requests to per-session scripted MockOpenRouter instances.

    The script resets when a request has only the system and first user message
    (the start of a new session/run after a cold start or test rerun), so the demo
    is repeatable in a long-lived warm Lambda container.
    """

    def __init__(self) -> None:
        """Create an empty session->script table."""
        self._channels: dict[str, _Channel] = {}

    def _script_for(self, user_text: str) -> list[MockScriptItem]:
        """Select the delay story for order 4712 and the approval story otherwise."""
        if "4712" in user_text or user_text == DELAY_USER_TEXT:
            return delay_script()
        return approval_script()

    def handle(self, request: httpx.Request) -> httpx.Response:
        """Serve one request from the matching session script."""
        body = _request_json(request)
        user_text, message_count = _first_user_text(body)
        channel = self._channels.get(user_text)
        if channel is None or message_count <= SYSTEM_AND_USER_MESSAGES:
            server = MockOpenRouter(self._script_for(user_text))
            channel = _Channel(server=server, transport=server.transport())
            self._channels[user_text] = channel
        return channel.transport.handle_request(request)


def build_mock_transport(env: Mapping[str, str]) -> httpx.BaseTransport:
    """Build the mock OpenRouter transport selected by IRIS_MOCK_SCENARIO."""
    choice = env.get("IRIS_MOCK_SCENARIO", "router").strip().lower()
    if choice in {"", "router", "all"}:
        router = SapScenarioRouter()
        return httpx.MockTransport(router.handle)
    if choice in {"approval", "sap_approval"}:
        return MockOpenRouter(approval_script()).transport()
    if choice in {"delay", "sap_delay"}:
        return MockOpenRouter(delay_script()).transport()
    msg = f"unsupported IRIS_MOCK_SCENARIO: {choice!r}"
    raise ValueError(msg)


__all__ = [
    "APPROVAL_FINAL_TEXT",
    "APPROVAL_USER_TEXT",
    "DELAY_FINAL_TEXT",
    "DELAY_USER_TEXT",
    "SapScenarioRouter",
    "approval_script",
    "build_mock_transport",
    "delay_script",
]
