"""Anchor identity and version guard, and the post-wake retry bound."""

import pytest

from iris.adapters.memory import chat_response, execute_call
from iris.core.errors import UnsupportedAnchorError
from iris.core.loop import TokenThresholdPolicy
from iris.core.protocols import ToolContext
from iris.core.types import (
    ChatMessage,
    CompactionRecord,
    Principal,
    UserMessage,
)
from tests.support import Harness, SimulatedCrashError, crash_once, make_harness

CALL = 'tools.call {"name": "change"}'


class Summarizer:
    def summarize(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        del messages
        return [ChatMessage(role="assistant", content="(summary)")]


class TokenPrincipal(Principal):
    token: str = "s3cret-token"  # noqa: S105  # fake value the anchor must not keep


def _compacting(harness: Harness) -> None:
    harness.compaction_policy = TokenThresholdPolicy(threshold=1)
    harness.summarizer = Summarizer()


def _run_compacted_then_crash(principal: Principal) -> tuple[Harness, list[Principal]]:
    seen: list[Principal] = []
    harness = make_harness(
        [chat_response(tool_calls=[execute_call("c1", CALL)]), chat_response(content="done")]
    )

    def change(_args: dict[str, object], ctx: ToolContext) -> object:
        seen.append(ctx.principal)
        return {}

    harness.add_tool("change", change, replay="safe")
    _compacting(harness)
    message = UserMessage(principal=principal, text="go", message_id="m1")
    with pytest.raises(SimulatedCrashError):
        harness.drive("s1", message, crash_hook=crash_once("after_step.started"))
    harness.drive("s1", message)
    return harness, seen


def test_next_invocation_after_compaction_gives_tools_the_original_principal() -> None:
    principal = Principal(tenant_id="acme", actor_id="ana", scopes=["read"])
    _harness, seen = _run_compacted_then_crash(principal)
    assert seen == [principal]


def test_anchor_persists_identity_only() -> None:
    principal = TokenPrincipal(tenant_id="acme", actor_id="ana", scopes=["read"])
    harness, _seen = _run_compacted_then_crash(principal)
    anchors = harness.records_of("s1", CompactionRecord)
    assert anchors
    for anchor in anchors:
        dumped = anchor.model_dump(mode="json")
        assert set(dumped["open_run_principal"]) == {"tenant_id", "actor_id", "scopes"}
        assert "s3cret" not in anchor.model_dump_json()


def test_unsupported_anchor_error_names_the_version_and_releases_the_lease() -> None:
    harness = make_harness()
    token = harness.journal.acquire_lease("s1", 60, harness.clock.now())
    old = CompactionRecord(
        compacted_up_to_offset=0, summary_messages=[], manifest_snapshot=harness.registry.manifest()
    )
    harness.journal.append("s1", 0, token, "old", [old])
    harness.journal.release_lease("s1", token)
    message = UserMessage(principal=Principal(tenant_id="t", actor_id="a"), text="go")
    for _ in range(2):
        with pytest.raises(UnsupportedAnchorError, match="anchor version None"):
            harness.drive("s1", message)
