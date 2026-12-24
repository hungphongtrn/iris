"""Export spec/schema.json from the Pydantic models in iris.core.types.

Run from the repository root with: uv run python scripts/export_schema.py
The output is deterministic; tests/test_schema_export.py asserts it is up to date.
"""

import json
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel

from iris.core.types import (
    IDENTIFIER_PATTERN,
    SAFE_TEXT_PATTERN,
    ArtifactRef,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ClientStreamEvent,
    ExecBudget,
    Input,
    JournalRecord,
    Manifest,
    ModelEvent,
    Outcome,
    Pending,
    Principal,
    ReplayDiverged,
    SandboxContext,
    SandboxResult,
    Unconfirmed,
    WaitLimitExceeded,
)

SCHEMA_PATH = Path(__file__).resolve().parents[3] / "spec" / "schema.json"
SCHEMA_VERSION = 1

SAFE_TEXT_PORTABLE = r"^[^\u0000]*$"
IDENTIFIER_PORTABLE = r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$"
"""Patterns that mean the same in ECMA-262 and Rust's `regex` (anchored, no lookahead).

The models' own patterns use a lookahead for "end of string" because Python's `$` also
matches before a trailing newline. In the exported schema `$` is end of input, and
lone surrogates are excluded by SPEC 2.8 prose, not by a pattern.
"""

_PORTABLE_PATTERNS = {
    SAFE_TEXT_PATTERN: SAFE_TEXT_PORTABLE,
    IDENTIFIER_PATTERN: IDENTIFIER_PORTABLE,
}


class _SchemaRoot(BaseModel):
    """Root wrapper that forces every public type into the exported $defs."""

    principal: Principal
    artifact_ref: ArtifactRef
    exec_budget: ExecBudget
    manifest: Manifest
    inputs: list[Input]
    outcomes: list[Outcome]
    journal_records: list[JournalRecord]
    stream_events: list[ClientStreamEvent]
    model_events: list[ModelEvent]
    sandbox_context: SandboxContext
    sandbox_results: list[SandboxResult]
    chat_message: ChatMessage
    chat_request: ChatRequest
    chat_response: ChatResponse
    pending: Pending
    unconfirmed: Unconfirmed
    replay_diverged: ReplayDiverged
    wait_limit_exceeded: WaitLimitExceeded


def _require_envelope(defs: dict[str, Any]) -> None:
    """Require `type` and `v` on every tagged union member (model defaults hide this)."""
    for definition in defs.values():
        properties = definition.get("properties", {})
        if "v" in properties and "const" in properties.get("type", {}):
            required = definition.get("required", [])
            definition["required"] = ["type", "v", *required]


def _portable(node: object) -> None:
    """Rewrite patterns to portable ones and drop per-property `title` keys, in place."""
    if isinstance(node, dict):
        mapping = cast("dict[str, Any]", node)
        pattern = mapping.get("pattern")
        if isinstance(pattern, str):
            mapping["pattern"] = _PORTABLE_PATTERNS[pattern]
        properties = mapping.get("properties")
        if isinstance(properties, dict):
            for prop in cast("dict[str, Any]", properties).values():
                if isinstance(prop, dict):
                    cast("dict[str, Any]", prop).pop("title", None)
        for child in mapping.values():
            _portable(child)
    elif isinstance(node, list):
        for item in cast("list[Any]", node):
            _portable(item)


def build_schema() -> dict[str, Any]:
    """Build the full JSON Schema document for the iris spec (wire format v1)."""
    body = _SchemaRoot.model_json_schema(mode="validation")
    _require_envelope(body["$defs"])
    _portable(body)
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://iris.local/spec/schema.json",
        "title": "iris spec (wire format v1)",
        "description": (
            "Language-agnostic data contracts for iris journal records, inputs, outcomes, "
            "client stream events, model events, sandbox results and OpenRouter wire messages."
        ),
        "$comment": (
            "Names under $defs are informative and may differ between generators; the wire "
            "discriminator `type` and the member names are normative. The root properties "
            "only exist to collect the definitions. Lone surrogates are excluded by SPEC 2.8, "
            "not by a pattern."
        ),
        "x-iris-schema-version": SCHEMA_VERSION,
        **body,
    }


def render_schema() -> str:
    """Render the schema JSON deterministically with a trailing newline."""
    return json.dumps(build_schema(), ensure_ascii=False, indent=2) + "\n"


def main() -> None:
    """Write spec/schema.json and report its path."""
    SCHEMA_PATH.write_text(render_schema(), encoding="utf-8")
    print(f"wrote {SCHEMA_PATH}")  # noqa: T201  # CLI script reports its output file


if __name__ == "__main__":
    main()
