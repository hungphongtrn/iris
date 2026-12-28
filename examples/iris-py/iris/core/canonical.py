"""Canonical JSON (iris profile of RFC 8785 / JCS) and SHA-256 hashing helpers.

Rules (must match across language ports):
  - Objects: keys sorted by UTF-16 code units; no whitespace; separators "," and ":".
  - Strings: minimal JSON escaping, UTF-8 output with ensure_ascii=False.
  - Numbers: NaN/Infinity are rejected. Integers render in base 10. Floats render like
    ECMAScript Number::toString (so 1.0 -> "1", 1e-7 -> "1e-7", 1e21 -> "1e+21").
  - Arrays preserve order. Only JSON-native types and Pydantic models are accepted.
"""

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, cast

from pydantic import BaseModel

_ECMA_MAX_FIXED_POINT = 21
_ECMA_MIN_FIXED_POINT = -6

MAX_JSON_DEPTH = 128
"""Deepest array/object nesting accepted as a JSON value from a tool or sandbox."""


class UnsafeTextError(ValueError):
    """A string cannot be represented in iris canonical JSON.

    Raised for NUL characters (\u0000, which jsonb and Postgres text reject) and
    for lone surrogates (which cannot be encoded as UTF-8). Catching this instead
    of a raw UnicodeEncodeError lets hosts map the failure to a validation error.

    SPEC §2.8.
    """


def _encode_string(value: str) -> str:
    """Encode a string as minimal JSON text, preserving non-ASCII characters.

    Raises:
        UnsafeTextError: The string contains NUL or a lone surrogate.
    """
    if "\x00" in value:
        msg = "NUL characters are not canonicalizable"
        raise UnsafeTextError(msg)
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        msg = "lone surrogates are not canonicalizable"
        raise UnsafeTextError(msg) from exc
    return json.dumps(value, ensure_ascii=False)


def sanitize_text(value: str) -> str:
    """Apply the one replacement rule to text from outside (SPEC 2.8).

    U+0000 and every unpaired surrogate become U+FFFD; a high surrogate followed by
    a low one is the character it encodes. Nothing else changes.

    Args:
        value: Untrusted text.

    Returns:
        The same text when safe, otherwise a sanitized copy.

    SPEC §2.8.
    """
    if "\x00" not in value:
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            pass
        else:
            return value
    paired = value.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    return paired.replace("\x00", "\ufffd")


@dataclass(frozen=True, slots=True)
class SanitizeMark:
    """Audit marker journaled next to text the replacement rule changed."""

    sanitized: bool = False
    raw_sha256: str | None = None


def sanitize_mark(value: object) -> SanitizeMark:
    """Marker for `value` as received: whether sanitizing changes it, and its digest.

    The digest is for audit only and plays no part in replay.

    SPEC §2.8.
    """
    if not _is_unsafe(value):
        return SanitizeMark()
    try:
        text = json.dumps(value, ensure_ascii=True, sort_keys=True, default=repr)
    except Exception:  # noqa: BLE001  # keys of mixed types, a cycle: the mark goes without digest
        return SanitizeMark(sanitized=True)
    return SanitizeMark(sanitized=True, raw_sha256=hashlib.sha256(text.encode("ascii")).hexdigest())


def _is_unsafe(value: object) -> bool:
    """True when any string or key inside a value would be changed."""
    stack: list[object] = [value]
    seen: set[int] = set()
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            if sanitize_text(item) != item:
                return True
        elif isinstance(item, (dict, list, tuple)) and id(item) not in seen:
            seen.add(id(item))
            if isinstance(item, dict):
                mapping = cast("dict[Any, Any]", item)
                stack.extend(mapping.keys())
                stack.extend(mapping.values())
            else:
                stack.extend(cast("list[Any]", item))
    return False


def _utf16_order(key: str) -> bytes:
    """Bytes whose order is the UTF-16 code unit order of `key` (lone surrogates kept)."""
    return key.encode("utf-16-be", "surrogatepass")


def _sanitize_mapping(mapping: dict[Any, Any]) -> dict[str, object]:
    """Sanitize keys and values; of keys that collide, the greatest original key wins.

    "Greatest" compares UTF-16 code units, so the result never depends on the order
    the mapping happens to iterate in.
    """
    result: dict[str, object] = {}
    winners: dict[str, bytes] = {}
    for key, item in mapping.items():
        original = str(key)
        clean = sanitize_text(original)
        order = _utf16_order(original)
        if clean in winners and order < winners[clean]:
            continue
        winners[clean] = order
        result[clean] = sanitize_json(item)
    return result


def sanitize_json(value: object) -> object:
    """Recursively sanitize strings (and object keys) inside a JSON-like value.

    Args:
        value: Any JSON-like value produced by a model, tool or sandbox.

    Returns:
        A structurally identical value whose strings are all journalable.

    SPEC §2.8.
    """
    if isinstance(value, str):
        return sanitize_text(value)
    if isinstance(value, BaseModel):
        return sanitize_json(value.model_dump(mode="json"))
    if isinstance(value, dict):
        return _sanitize_mapping(cast("dict[Any, Any]", value))
    if isinstance(value, (list, tuple)):
        items = cast("list[Any] | tuple[Any, ...]", value)
        return [sanitize_json(item) for item in items]
    return value


def json_value(value: object) -> object:
    """Admit an untrusted tool or sandbox value into the journal (SPEC 2.8).

    Strings are sanitized. Anything that is still not a JSON value (a non-finite
    number, a foreign object, a cycle or nesting beyond `MAX_JSON_DEPTH`) is rejected.

    Args:
        value: Untrusted value.

    Returns:
        The sanitized JSON value.

    Raises:
        ValueError: The value cannot be represented as JSON; the message names the
            offending type and its path.

    SPEC §2.8.
    """
    problem = _non_json_part(value)
    if problem is not None:
        msg = f"value is not a JSON value: {problem}"
        raise ValueError(msg)
    try:
        clean = sanitize_json(value)
        canonical_json(clean)
    except (TypeError, ValueError, RecursionError) as exc:
        msg = f"value is not a JSON value: {type(exc).__name__}"
        raise ValueError(msg) from exc
    return clean


def canonical_order(value: object) -> object:
    """A copy of a JSON value as every store hands it back to a replay.

    Stores keep neither the order of object keys nor the sign of zero, so both are
    fixed here: keys by UTF-16 code units (§4 rule 1), and -0.0 as 0.0.
    """
    if isinstance(value, dict):
        mapping = cast("dict[str, object]", value)
        return {key: canonical_order(mapping[key]) for key in sorted(mapping, key=_utf16_order)}
    if isinstance(value, list):
        return [canonical_order(item) for item in cast("list[object]", value)]
    if isinstance(value, float) and value == 0:
        return 0.0
    return value


def _non_json_part(value: object) -> str | None:
    """Describe the first part of `value` that is not JSON, as "<what> at <path>"."""
    stack: list[tuple[object, str, int]] = [(value, "$", 1)]
    while stack:
        item, path, depth = stack.pop()
        if isinstance(item, BaseModel):
            item = item.model_dump(mode="json")
        if item is None or isinstance(item, (str, int)):
            continue
        if isinstance(item, float):
            if not math.isfinite(item):
                return f"non-finite float at {path}"
            continue
        if isinstance(item, dict):
            mapping = cast("dict[Any, Any]", item)
            if any(not isinstance(key, str) for key in mapping):
                return f"key that is not a string at {path}"
            children = [(child, f"{path}.{sanitize_text(key)}") for key, child in mapping.items()]
        elif isinstance(item, (list, tuple)):
            children = [(child, f"{path}[{i}]") for i, child in enumerate(cast("list[Any]", item))]
        else:
            return f"{type(item).__name__} at {path}"
        if depth > MAX_JSON_DEPTH:
            return f"nesting deeper than {MAX_JSON_DEPTH} levels at {path[:200]}"
        stack.extend((child, where, depth + 1) for child, where in reversed(children))
    return None


def _encode_float(value: float) -> str:
    """Format a finite float using ECMAScript Number::toString rules."""
    if not math.isfinite(value):
        msg = f"Non-finite float is not canonicalizable: {value!r}"
        raise ValueError(msg)
    if value == 0:
        return "0"
    sign = "-" if value < 0 else ""
    text = repr(abs(value)).lower()
    if "e" in text:
        mantissa, exp_text = text.split("e")
        exp = int(exp_text)
    else:
        mantissa, exp = text, 0
    if "." in mantissa:
        int_part, frac_part = mantissa.split(".")
    else:
        int_part, frac_part = mantissa, ""
    raw_digits = int_part + frac_part
    stripped_leading = raw_digits.lstrip("0")
    leading_zeros = len(raw_digits) - len(stripped_leading)
    digits = stripped_leading.rstrip("0")
    decimal_exp = len(int_part) - 1 - leading_zeros + exp
    count = len(digits)
    point = decimal_exp + 1
    if count <= point <= _ECMA_MAX_FIXED_POINT:
        body = digits + "0" * (point - count)
    elif 0 < point <= _ECMA_MAX_FIXED_POINT:
        body = digits[:point] + "." + digits[point:]
    elif _ECMA_MIN_FIXED_POINT < point <= 0:
        body = "0." + "0" * (-point) + digits
    else:
        exponent = point - 1
        exp_sign = "+" if exponent >= 0 else "-"
        mantissa_out = digits if count == 1 else digits[0] + "." + digits[1:]
        body = f"{mantissa_out}e{exp_sign}{abs(exponent)}"
    return sign + body


def _sorted_items(mapping: dict[str, Any]) -> list[tuple[str, Any]]:
    """Return object entries sorted by UTF-16 code units of their string keys."""
    for key in mapping:
        if not isinstance(key, str):
            msg = f"Object keys must be strings, got {type(key).__name__}"
            raise TypeError(msg)
    return sorted(mapping.items(), key=lambda item: item[0].encode("utf-16-be"))


def _encode_primitive(value: object) -> str:
    """Encode a JSON scalar primitive."""
    if isinstance(value, str):
        return _encode_string(value)
    if isinstance(value, float):
        return _encode_float(value)
    return str(value)


def _encode_object(mapping: dict[str, Any]) -> str:
    """Encode a JSON object with canonically sorted keys."""
    parts = [
        _encode_string(key) + ":" + _encode_value(item) for key, item in _sorted_items(mapping)
    ]
    return "{" + ",".join(parts) + "}"


def _encode_value(value: object) -> str:
    """Encode a JSON-native value or Pydantic model as canonical JSON text."""
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float, str)):
        return _encode_primitive(value)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_encode_value(item) for item in value) + "]"
    if isinstance(value, dict):
        return _encode_object(cast("dict[str, Any]", value))
    msg = f"Value of type {type(value).__name__} is not canonicalizable"
    raise TypeError(msg)


def canonical_json(value: object) -> str:
    """Return the canonical JSON text for a JSON-native value or Pydantic model.

    Args:
        value: JSON-native object (dict/list/str/int/float/bool/None) or BaseModel.

    Returns:
        Canonical JSON text (sorted keys, compact separators, UTF-8 friendly).

    Raises:
        TypeError: If value is not JSON-native.
        ValueError: If a float is NaN or infinite, or a dict key is not a string.

    SPEC §4.
    """
    return _encode_value(value)


def sha256_hex(value: object) -> str:
    """Return the lowercase SHA-256 hex digest of the canonical JSON UTF-8 bytes.

    SPEC §4.
    """
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def args_hash(tool: str, args: object) -> str:
    """Hash a tool name and its arguments for step.started / replay verification.

    The digest covers `{"tool": tool, "args": args}` in canonical JSON so a replayed
    call with a different tool or arguments fails closed as replay_diverged.

    Args:
        tool: Registered tool name.
        args: JSON-native arguments mapping passed to the tool.

    Returns:
        Lowercase SHA-256 hex digest.

    SPEC §4.
    """
    return sha256_hex({"tool": tool, "args": args})
