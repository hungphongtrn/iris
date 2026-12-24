"""Scripted ModelClient: canned responses, optional failures, zero network."""

import json
from collections.abc import Callable
from typing import Any, override

from iris.core.errors import ModelCallError
from iris.core.protocols import ModelClient, ModelResult
from iris.core.types import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    Choice,
    FunctionCall,
    ModelGenerationAborted,
    ModelTextDelta,
    ToolCall,
    Usage,
)

Step = ChatResponse | ModelResult | Exception | Callable[[ChatRequest], Any]
"""One scripted model step: a reply, a full result, a raised error or a callable."""


def chat_response(
    content: str | None = None,
    tool_calls: list[ToolCall] | None = None,
    *,
    finish_reason: str | None = None,
    usage: Usage | None = None,
    model: str = "mock/model",
) -> ChatResponse:
    """Build a one-choice ChatResponse for scripting."""
    return ChatResponse(
        id="mock-response",
        model=model,
        choices=[
            Choice(
                index=0,
                message=ChatMessage(role="assistant", content=content, tool_calls=tool_calls),
                finish_reason=finish_reason,
            )
        ],
        usage=usage,
    )


def execute_call(call_id: str, code: str, *, arguments: str | None = None) -> ToolCall:
    """Build an `execute` tool call from Python source."""
    return ToolCall(
        id=call_id,
        function=FunctionCall(
            name="execute",
            arguments=arguments if arguments is not None else json.dumps({"code": code}),
        ),
    )


class MockModelClient(ModelClient):
    """Deterministic ModelClient driven by a scripted list of steps."""

    def __init__(self, steps: list[Step], *, repeat_last: bool = False) -> None:
        """Script the client; every complete() consumes one step (or raises it)."""
        self._steps = list(steps)
        self._repeat_last = repeat_last
        self._index = 0
        self.requests: list[ChatRequest] = []

    @override
    def complete(self, request: ChatRequest) -> ModelResult:
        """Return the next scripted step, recording the request."""
        self.requests.append(request)
        step = self._next_step()
        if isinstance(step, Exception):
            raise step
        if not isinstance(step, (ChatResponse, ModelResult)):
            step = step(request)
        if isinstance(step, ModelResult):
            return step
        return self._to_result(request, step)

    def _next_step(self) -> Step:
        if self._index < len(self._steps):
            step = self._steps[self._index]
            self._index += 1
            return step
        if self._repeat_last and self._steps:
            return self._steps[-1]
        msg = "no scripted model response left"
        raise ModelCallError(msg, retryable=False)

    def _to_result(self, request: ChatRequest, response: ChatResponse) -> ModelResult:
        events = []
        choice = response.choices[0] if response.choices else None
        content = choice.message.content if choice is not None else None
        if content is not None and len(content) > 0:
            events.append(ModelTextDelta(text=content))
        if choice is not None and choice.finish_reason == "aborted":
            events.append(ModelGenerationAborted(reason="scripted abort"))
        return ModelResult(
            raw_request=request.model_dump(mode="json", exclude_none=True),
            raw_response=response.model_dump(mode="json", exclude_none=True),
            response=response,
            events=events,
            cost_usd=response.usage.cost if response.usage is not None else None,
        )
