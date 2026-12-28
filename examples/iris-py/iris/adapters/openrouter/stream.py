"""What a reply carries: the accumulator of a streamed one, usage and error classification."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

from iris.core.types import (
    ChatMessage,
    ChatResponse,
    Choice,
    FunctionCall,
    ModelGenerationAborted,
    ModelTextDelta,
    ToolCall,
    Usage,
)

if TYPE_CHECKING:
    from typing import Any

    from iris.core.types import ModelEvent

_BUSY_STATUSES = frozenset({408, 409, 429})
_HTTP_SERVER_ERROR = 500
_HTTP_SERVER_ERROR_MAX = 600
_BUSY_CODES = frozenset(
    {
        "overloaded_error",
        "rate_limit_error",
        "rate_limit_exceeded",
        "server_error",
        "api_error",
        "timeout_error",
    }
)
_EMPTY_BALANCE = frozenset({"insufficient_quota", "billing_error"})


def is_retryable_status(status_code: int) -> bool:
    """Return True for HTTP 408, 409, 429 and 5xx responses."""
    return status_code in _BUSY_STATUSES or (
        _HTTP_SERVER_ERROR <= status_code < _HTTP_SERVER_ERROR_MAX
    )


def is_empty_balance(error: object) -> bool:
    """True when the account has no money left, which waiting does not mend (even as 429)."""
    if not isinstance(error, dict):
        return False
    error_dict = cast("dict[str, object]", error)
    return any(str(error_dict.get(key)) in _EMPTY_BALANCE for key in ("code", "type"))


def _count(value: object) -> int | None:
    """Read a token count; None when it is not a finite number of zero or more."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        count = int(value)
    except (ValueError, OverflowError):
        return None
    return count if count >= 0 else None


def _float_field(value: object) -> float | None:
    """Coerce an optional usage cost field to a finite float."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        number = float(value)
    except (ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _cost(usage: dict[str, object]) -> float | None:
    """What the call cost: with the customer's own provider key, the router's fee and theirs."""
    cost = _float_field(usage.get("cost"))
    details = usage.get("cost_details")
    if usage.get("is_byok") is not True or not isinstance(details, dict):
        return cost
    upstream = _float_field(cast("dict[str, object]", details).get("upstream_inference_cost"))
    return cost if upstream is None else (cost or 0.0) + upstream


def parse_usage(raw: object) -> Usage | None:
    """Parse an OpenRouter usage object including optional cost and cached input."""
    if not isinstance(raw, dict):
        return None
    usage_dict = cast("dict[str, object]", raw)
    prompt_tokens = _count(usage_dict.get("prompt_tokens")) or 0
    completion_tokens = _count(usage_dict.get("completion_tokens")) or 0
    total_raw = usage_dict.get("total_tokens")
    total_tokens = (
        prompt_tokens + completion_tokens if total_raw is None else _count(total_raw) or 0
    )
    details = usage_dict.get("prompt_tokens_details")
    cached = (
        cast("dict[str, object]", details).get("cached_tokens")
        if isinstance(details, dict)
        else None
    )
    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cost=_cost(usage_dict),
        cached_tokens=_count(cached),
    )


def reply_text(message: dict[str, object]) -> object:
    """A message's or delta's content; a refusal is the reply when there is none."""
    content = message.get("content")
    refusal = message.get("refusal")
    return refusal if not content and isinstance(refusal, str) else content


def classify_error(error: object) -> tuple[bool, bool]:
    """Read an error reported inside a 200 reply as (retryable, worth waiting for)."""
    if is_empty_balance(error):
        return False, False
    if isinstance(error, dict):
        code = cast("dict[str, object]", error).get("code")
        if isinstance(code, str):
            lowered = code.lower()
            if lowered in _BUSY_CODES:
                return True, True
            try:
                code = int(code)
            except ValueError:
                return not lowered.startswith(("invalid", "auth", "permission", "not_found")), False
        if isinstance(code, int) and not isinstance(code, bool):
            busy = is_retryable_status(code)
            return busy, busy
    return True, False


def _stream_error_message(error: object) -> str:
    """Extract a message from an in-stream OpenRouter error object."""
    if isinstance(error, dict):
        error_dict = cast("dict[str, object]", error)
        message = error_dict.get("message")
        if isinstance(message, str) and message:
            return f"OpenRouter stream error: {message}"
        code = error_dict.get("code")
        if code is not None:
            return f"OpenRouter stream error code {code}"
    return "OpenRouter stream error"


@dataclass(slots=True)
class _ToolCallParts:
    """Accumulated streaming tool-call fragments for one choice index."""

    call_id: str | None = None
    name: str | None = None
    arguments: list[str] = field(default_factory=list)


class StreamAccumulator:
    """Aggregate OpenRouter SSE chunks into events and a ChatResponse."""

    def __init__(self) -> None:
        """Initialize empty streaming state."""
        self.events: list[ModelEvent] = []
        self.saw_chunk = False
        self.text_parts: list[str] = []
        self.tool_calls: dict[int, _ToolCallParts] = {}
        self.response_id: str | None = None
        self.model: str | None = None
        self.created: int | None = None
        self.finish_reason: str | None = None
        self.usage: Usage | None = None
        self.saw_done = False
        self.error_message: str | None = None
        self.error_payload: object = None
        self.error_retryable = True
        self.error_busy = False

    def process_line(self, raw_line: str) -> None:
        """Process one SSE line from the upstream response."""
        line = raw_line.rstrip("\r\n")
        if not line.startswith("data:"):
            return
        payload = line[5:].removeprefix(" ").strip()
        if not payload:
            return
        if payload == "[DONE]":
            self.saw_done = True
            return
        self._handle_payload(payload)

    def _handle_payload(self, payload: str) -> None:
        """Parse one SSE data payload as JSON and apply it."""
        try:
            parsed = json.loads(payload)
        except ValueError as exc:
            self._set_error(f"invalid SSE JSON: {exc}", None, retryable=True)
            return
        if not isinstance(parsed, dict):
            self._set_error("invalid SSE chunk: expected JSON object", parsed, retryable=True)
            return
        chunk = cast("dict[str, object]", parsed)
        if "error" in chunk:
            error = chunk.get("error")
            retryable, busy = classify_error(error)
            self._set_error(_stream_error_message(error), error, retryable=retryable, busy=busy)
            return
        self._apply_chunk(chunk)

    def _set_error(
        self, message: str, payload: object, *, retryable: bool, busy: bool = False
    ) -> None:
        """Record an in-stream error and stop consuming chunks."""
        self.error_message = message
        self.error_payload = payload
        self.error_retryable = retryable
        self.error_busy = busy

    def _apply_chunk(self, chunk: dict[str, object]) -> None:
        """Apply one parsed OpenRouter chat.completion.chunk object."""
        self.saw_chunk = True
        chunk_id = chunk.get("id")
        if isinstance(chunk_id, str):
            self.response_id = chunk_id
        model = chunk.get("model")
        if isinstance(model, str):
            self.model = model
        created = chunk.get("created")
        if isinstance(created, int) and not isinstance(created, bool):
            self.created = created
        usage = parse_usage(chunk.get("usage"))
        if usage is not None:
            self.usage = usage
        choices = chunk.get("choices")
        if isinstance(choices, list) and choices:
            choice = choices[0]
            if isinstance(choice, dict):
                self._apply_choice(cast("dict[str, object]", choice))

    def _apply_choice(self, choice: dict[str, object]) -> None:
        """Apply one choice's delta and finish_reason."""
        delta = choice.get("delta")
        if isinstance(delta, dict):
            self._apply_delta(cast("dict[str, object]", delta))
        finish_reason = choice.get("finish_reason")
        if isinstance(finish_reason, str):
            self.finish_reason = finish_reason

    def _apply_delta(self, delta: dict[str, object]) -> None:
        """Apply assistant text/tool-call fragments from a delta object."""
        content = reply_text(delta)
        if isinstance(content, str) and content:
            self.text_parts.append(content)
            self.events.append(ModelTextDelta(text=content))
        raw_calls = delta.get("tool_calls")
        if isinstance(raw_calls, list):
            for position, raw_call in enumerate(raw_calls):
                if isinstance(raw_call, dict):
                    self._apply_tool_call(position, cast("dict[str, object]", raw_call))

    def _apply_tool_call(self, position: int, call: dict[str, object]) -> None:
        """Merge one tool_call delta fragment by its index."""
        index_raw = call.get("index")
        index = (
            index_raw
            if isinstance(index_raw, int) and not isinstance(index_raw, bool)
            else position
        )
        parts = self.tool_calls.setdefault(index, _ToolCallParts())
        call_id = call.get("id")
        if isinstance(call_id, str) and call_id:
            parts.call_id = call_id
        function = call.get("function")
        if isinstance(function, dict):
            function_dict = cast("dict[str, object]", function)
            name = function_dict.get("name")
            if isinstance(name, str) and name:
                parts.name = name
            arguments = function_dict.get("arguments")
            if isinstance(arguments, str):
                parts.arguments.append(arguments)

    def text(self) -> str:
        """Return accumulated assistant text."""
        return "".join(self.text_parts)

    def build_tool_calls(self) -> list[ToolCall]:
        """Return assembled tool calls sorted by streaming index."""
        calls: list[ToolCall] = []
        for index in sorted(self.tool_calls):
            parts = self.tool_calls[index]
            calls.append(
                ToolCall(
                    id=parts.call_id or f"call_{index}",
                    function=FunctionCall(
                        name=parts.name or "",
                        arguments="".join(parts.arguments),
                    ),
                )
            )
        return calls

    def build_response(self) -> ChatResponse:
        """Build the aggregated ChatResponse from streamed chunks."""
        message = ChatMessage(
            role="assistant",
            content=self.text() or None,
            tool_calls=self.build_tool_calls() or None,
        )
        choices = (
            [Choice(index=0, message=message, finish_reason=self.finish_reason)]
            if self.saw_chunk
            else []
        )
        return ChatResponse(
            id=self.response_id,
            model=self.model,
            created=self.created,
            choices=choices,
            usage=self.usage,
        )

    def raw_response(self) -> dict[str, Any]:
        """Build the raw audit JSON for a streamed response (the assembled reply)."""
        return self.build_response().model_dump(mode="json", exclude_none=True)

    def error_response(self) -> dict[str, Any]:
        """Build raw audit JSON for an in-stream error."""
        return {**self.raw_response(), "error": self.error_payload}

    def events_for_abort(self, reason: str) -> list[ModelEvent]:
        """Return partial events plus a ModelGenerationAborted notice."""
        return [*self.events, ModelGenerationAborted(reason=reason)]

    def cost_usd(self) -> float | None:
        """Return the upstream-reported cost in USD when available."""
        if self.usage is None:
            return None
        return self.usage.cost
