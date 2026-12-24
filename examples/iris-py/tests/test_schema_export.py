"""Assert that spec/schema.json is up to date and covers every contract type."""

import json
from typing import cast

from scripts.export_schema import SCHEMA_PATH, build_schema, render_schema

EXPECTED_DEFS = {
    "Input",
    "Outcome",
    "JournalRecord",
    "ClientStreamEvent",
    "ModelEvent",
    "SandboxResult",
    "Principal",
    "ToolPolicy",
    "ToolSpec",
    "SkillSpec",
    "Manifest",
    "ManifestDiff",
    "ArtifactRef",
    "ExecBudget",
    "Usage",
    "ToolCall",
    "ChatMessage",
    "ChatRequest",
    "ChatResponse",
    "Pending",
    "Unconfirmed",
    "ReplayDiverged",
    "WaitLimitExceeded",
    "SessionCreated",
    "UserMessageRecord",
    "RuntimeUpdate",
    "LlmRequest",
    "LlmResponse",
    "AssistantMessage",
    "StepStarted",
    "StepCompleted",
    "StepPending",
    "StepUnconfirmed",
    "ToolParked",
    "ApprovalDecided",
    "ApprovalSuperseded",
    "TurnParkedRecord",
    "TurnPaused",
    "WakeConsumed",
    "TurnDoneRecord",
    "TurnFailedRecord",
    "CancelRequested",
    "CompactionRecord",
    "ExecuteResultRecord",
    "TextDelta",
    "GenerationAborted",
    "ToolStartedEvent",
    "ToolCompletedEvent",
    "ToolParkedEvent",
    "ApprovalRequestedEvent",
    "TurnDoneEvent",
    "TurnParkedEvent",
    "TurnFailedEvent",
    "Completed",
    "Parked",
    "Failed",
    "PendingHostCall",
    "SandboxContext",
}


def test_committed_schema_is_up_to_date() -> None:
    assert SCHEMA_PATH.exists()
    committed = SCHEMA_PATH.read_text(encoding="utf-8")
    assert committed == render_schema(), "spec/schema.json is stale; run scripts/export_schema.py"


def test_schema_has_expected_definitions() -> None:
    schema = build_schema()
    raw = cast("dict[str, object]", json.loads(render_schema()))
    defs = raw["$defs"]
    assert isinstance(defs, dict)
    names = set(defs)
    missing = EXPECTED_DEFS - names
    assert not missing, f"schema missing definitions: {sorted(missing)}"
    assert schema["x-iris-schema-version"] == 1
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"


def test_union_definitions_are_discriminated_by_type() -> None:
    schema = build_schema()
    defs = cast("dict[str, dict[str, object]]", schema["$defs"])
    for name in ("Input", "Outcome", "JournalRecord", "ClientStreamEvent", "SandboxResult"):
        union_def = defs[name]
        variants = union_def["oneOf"]
        assert isinstance(variants, list)
        assert len(variants) >= 3
        for variant in variants:
            assert isinstance(variant, dict)
            assert "$ref" in variant
