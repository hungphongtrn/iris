"""Conformance tests for canonical JSON hashing and conformance vectors."""

import hashlib
import json
import math
from pathlib import Path
from typing import cast

import pytest

from iris.core.canonical import args_hash, canonical_json, sanitize_json, sha256_hex
from iris.core.types import (
    ArtifactRef,
    ChatMessage,
    ChatResponse,
    Choice,
    Manifest,
    SkillSpec,
    ToolPolicy,
    ToolSpec,
    Usage,
)

VECTORS_PATH = Path(__file__).resolve().parents[3] / "spec" / "conformance" / "canonical.json"


def _load_list(key: str) -> list[dict[str, object]]:
    raw = cast("dict[str, object]", json.loads(VECTORS_PATH.read_text(encoding="utf-8")))
    entries = raw[key]
    assert isinstance(entries, list)
    result: list[dict[str, object]] = []
    for item in entries:
        assert isinstance(item, dict)
        result.append(cast("dict[str, object]", item))
    return result


VECTORS = _load_list("vectors")
VECTOR_IDS = [str(vector["name"]) for vector in VECTORS]
REJECTS = _load_list("reject")
REJECT_IDS = [str(entry["name"]) for entry in REJECTS]
SANITIZES = _load_list("sanitize")
SANITIZE_IDS = [str(entry["name"]) for entry in SANITIZES]
NON_FINITE = {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}


def test_vector_file_has_enough_vectors() -> None:
    assert len(VECTORS) >= 8


@pytest.mark.parametrize("vector", VECTORS, ids=VECTOR_IDS)
def test_canonical_vectors(vector: dict[str, object]) -> None:
    if "input" in vector:
        assert "value" not in vector
        value = json.loads(str(vector["input"]))
    else:
        value = vector["value"]
    expected_canonical = vector["canonical"]
    expected_sha = vector["sha256"]
    assert isinstance(expected_canonical, str)
    assert isinstance(expected_sha, str)
    canonical = canonical_json(value)
    assert canonical == expected_canonical
    assert sha256_hex(value) == expected_sha
    assert sha256_hex(value) == hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@pytest.mark.parametrize("entry", REJECTS, ids=REJECT_IDS)
def test_reject_vectors_are_rejected(entry: dict[str, object]) -> None:
    if "construct" in entry:
        value: object = NON_FINITE[str(entry["construct"])]
    else:
        value = json.loads(str(entry["input"]))
    with pytest.raises(ValueError, match=r"canonicalizable|surrogates"):
        canonical_json(value)


@pytest.mark.parametrize("entry", SANITIZES, ids=SANITIZE_IDS)
def test_sanitize_vectors(entry: dict[str, object]) -> None:
    value = sanitize_json(json.loads(str(entry["input"])))
    canonical = canonical_json(value)
    assert canonical == entry["canonical"]
    assert hashlib.sha256(canonical.encode("utf-8")).hexdigest() == entry["sha256"]


def test_sanitized_key_collision_does_not_depend_on_member_order() -> None:
    keys = ["\x00", "\ud800", "\udfff", "\ufffd", "a"]
    for rotation in range(len(keys)):
        order = keys[rotation:] + keys[:rotation]
        mapping = {key: index for index, key in enumerate(order)}
        assert sanitize_json(mapping) == {"\ufffd": mapping["\ufffd"], "a": mapping["a"]}
    for low, high in (("\x00", "\ud800"), ("\ud800", "\udfff")):
        assert sanitize_json({low: "low", high: "high"}) == {"\ufffd": "high"}
        assert sanitize_json({high: "high", low: "low"}) == {"\ufffd": "high"}


def test_integers_are_exact_at_any_magnitude() -> None:
    assert canonical_json(2**53 + 1) == "9007199254740993"
    assert canonical_json(-(10**40)) == "-1" + "0" * 40
    assert canonical_json(2**63) == "9223372036854775808"
    assert canonical_json(float(2**63)) == "9223372036854776000"


def test_string_escapes_are_exact() -> None:
    every_control = "".join(chr(code) for code in range(0x20))
    expected = (
        '"\\u0000\\u0001\\u0002\\u0003\\u0004\\u0005\\u0006\\u0007\\b\\t\\n\\u000b\\f\\r'
        "\\u000e\\u000f\\u0010\\u0011\\u0012\\u0013\\u0014\\u0015\\u0016\\u0017"
        '\\u0018\\u0019\\u001a\\u001b\\u001c\\u001d\\u001e\\u001f"'
    )
    assert json.dumps(every_control, ensure_ascii=False) == expected
    assert canonical_json("\x7f/\u2028") == '"\x7f/\u2028"'


def test_float_normalization_renders_integral_floats_as_ints() -> None:
    assert canonical_json({"a": 1.0, "b": 2.5, "c": -0.0, "d": 3.0}) == (
        '{"a":1,"b":2.5,"c":0,"d":3}'
    )
    assert canonical_json(1e-7) == "1e-7"
    assert canonical_json(0.000001) == "0.000001"
    assert canonical_json(1e21) == "1e+21"
    assert canonical_json(1e20) == "100000000000000000000"
    assert canonical_json(1e16) == "10000000000000000"


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_floats_are_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="Non-finite"):
        canonical_json({"x": bad})


def test_non_json_types_are_rejected() -> None:
    with pytest.raises(TypeError, match="not canonicalizable"):
        canonical_json({"x": object()})
    with pytest.raises(TypeError, match="not canonicalizable"):
        canonical_json(b"raw")
    with pytest.raises(TypeError, match="keys must be strings"):
        canonical_json({1: "a"})


def test_key_sorting_uses_utf16_code_units() -> None:
    value = {"\ue000": 1, "😀": 2, "a": 3, "日": 4}
    assert canonical_json(value) == '{"a":3,"日":4,"😀":2,"\ue000":1}'


def test_unicode_is_not_ascii_escaped() -> None:
    text = canonical_json({"greeting": "héllo 日本 😀"})
    assert "héllo 日本 😀" in text
    assert "\\u" not in text


def test_canonical_json_accepts_pydantic_models_and_matches_dump() -> None:
    manifest = Manifest(
        tools=[
            ToolSpec(
                name="sap.get_order",
                description="Fetch an order",
                policy=ToolPolicy(replay="safe"),
            )
        ],
        skills=[SkillSpec(name="sap_order_change", description="SOP", content="# Steps")],
    )
    from_model = canonical_json(manifest)
    from_dump = canonical_json(manifest.model_dump(mode="json"))
    assert from_model == from_dump
    assert from_model.startswith('{"skills":[')


def test_nested_pydantic_models_are_canonicalized() -> None:
    response = ChatResponse(
        id="gen-1",
        choices=[Choice(message=ChatMessage(role="assistant", content="ok"))],
        usage=Usage(prompt_tokens=2, completion_tokens=3, total_tokens=5, cost=0.5),
    )
    assert canonical_json(response) == canonical_json(response.model_dump(mode="json"))
    ref = ArtifactRef(artifact_id="a", mime_type="text/plain", size_bytes=3, sha256="abc")
    assert canonical_json(ref) == (
        '{"artifact_id":"a","mime_type":"text/plain","sha256":"abc","size_bytes":3}'
    )


def test_args_hash_covers_tool_and_args() -> None:
    first = args_hash("sap.get_order", {"order_id": "1", "items": [1, 2]})
    reordered = args_hash("sap.get_order", {"items": [1, 2], "order_id": "1"})
    other_tool = args_hash("sap.list_orders", {"order_id": "1", "items": [1, 2]})
    other_args = args_hash("sap.get_order", {"order_id": "2", "items": [1, 2]})
    assert first == reordered
    assert first != other_tool
    assert first != other_args
    assert first == sha256_hex(
        {"tool": "sap.get_order", "args": {"order_id": "1", "items": [1, 2]}}
    )
    assert len(first) == 64
