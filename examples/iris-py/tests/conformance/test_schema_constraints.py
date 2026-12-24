"""The exported schema carries the envelope and text rules of SPEC 2 and 2.8."""

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator, validators
from jsonschema import ValidationError as SchemaError
from pydantic import ValidationError

from iris.core import types
from scripts.export_schema import build_schema

CASES_PATH = Path(__file__).resolve().parents[4] / "spec" / "conformance" / "schema_cases.json"
CASES: list[dict[str, Any]] = json.loads(CASES_PATH.read_text(encoding="utf-8"))["cases"]
DEFS: dict[str, Any] = build_schema()["$defs"]
_REQUIRED_VALUES: dict[str, dict[str, object]] = {
    "UserMessage": {"text": "x"},
    "ToolSpec": {"name": "x"},
}


def _whole_string_pattern(
    _validator: object, pattern: str, instance: object, _schema: object
) -> Iterator[SchemaError]:
    """JSON Schema `pattern` with ECMA-262 anchoring: the whole string must match.

    Python's `re.search` lets `$` match before a trailing newline, which ECMA-262 and Rust
    do not, so the stock keyword would accept `"abc\\n"` for an identifier.
    """
    if isinstance(instance, str) and re.fullmatch(pattern, instance) is None:
        yield SchemaError(f"{instance!r} does not match {pattern!r}")


_EcmaValidator = validators.extend(Draft202012Validator, {"pattern": _whole_string_pattern})


def _schema_accepts(name: str, field: str, value: str) -> bool:
    """Validate one field against the exported schema with whole-string pattern matching."""
    validator = _EcmaValidator(DEFS[name]["properties"][field])
    return next(iter(validator.iter_errors(value)), None) is None


@pytest.mark.parametrize("case", CASES, ids=[f"{c['def']}-{i}" for i, c in enumerate(CASES)])
def test_schema_and_model_agree(case: dict[str, Any]) -> None:
    name, field, value = case["def"], case["field"], case["value"]
    assert _schema_accepts(name, field, value) is case.get("schema_valid", case["valid"])
    data = {**_REQUIRED_VALUES.get(name, {}), field: value}
    if name == "UserMessage":
        data["principal"] = {"tenant_id": "t", "actor_id": "a"}
    try:
        getattr(types, name).model_validate(data)
    except ValidationError:
        accepted = False
    else:
        accepted = True
    assert accepted is case["valid"]


def test_exported_schema_is_portable_and_loads_in_a_stock_validator() -> None:
    schema = build_schema()
    assert r"\p{" not in (CASES_PATH.parents[1] / "schema.json").read_text(encoding="utf-8")
    Draft202012Validator.check_schema(schema)
    validator = _EcmaValidator({"$ref": "#/$defs/ToolSpec", "$defs": schema["$defs"]})
    validator.validate({"name": "sap.get_order"})
    assert not validator.is_valid({"name": "Заказ.получить"})
    assert not validator.is_valid({"name": "has space"})


def test_every_tagged_member_requires_type_and_v() -> None:
    tagged = [
        name
        for name, node in DEFS.items()
        if "v" in node.get("properties", {}) and "const" in node["properties"].get("type", {})
    ]
    assert {"TurnDone", "NoOp", "Cancel", "ExecuteResultRecord", "Completed"} <= set(tagged)
    for name in tagged:
        assert {"type", "v"} <= set(DEFS[name]["required"]), name


def test_every_pattern_is_anchored_and_free_of_lookahead_and_surrogates() -> None:
    text = (CASES_PATH.parents[1] / "schema.json").read_text(encoding="utf-8")
    patterns = set(re.findall(r'"pattern": "((?:[^"\\]|\\.)*)"', text))
    assert patterns == {r"^[^\\u0000]*$", r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$"}
    for pattern in patterns:
        decoded = json.loads(f'"{pattern}"')
        assert decoded.startswith("^")
        assert decoded.endswith("$")
        assert "(?" not in decoded
        assert "\\ud8" not in decoded.lower()


def test_schema_has_no_per_property_titles() -> None:
    for name, node in DEFS.items():
        for field, prop in node.get("properties", {}).items():
            assert "title" not in prop, f"{name}.{field}"
