"""One model call: the hooks a client is given, and the reply text they stream.

SPEC §3.4, §5.3.
"""

import inspect
from collections.abc import Callable
from datetime import datetime
from typing import Any, cast

from iris.core.bridge import SessionLog
from iris.core.canonical import sanitize_text
from iris.core.errors import ModelCallError
from iris.core.protocols import ModelClient, ModelResult
from iris.core.types import (
    ChatRequest,
    ClientStreamEvent,
    GenerationAborted,
    ModelGenerationAborted,
    TextDelta,
)

_HIGH_SURROGATES = ("\ud800", "\udbff")
MISMATCH = "streamed text does not match the reply"


class LiveGeneration:
    """Commits each piece of reply text as it arrives and watches the cancel flag."""

    def __init__(
        self, log: SessionLog, generation_id: str, cancel_requested: Callable[[], bool]
    ) -> None:
        """Track one generation of the open run."""
        self._log = log
        self._generation_id = generation_id
        self._cancel_requested = cancel_requested
        self._held = ""
        self._chunks = 0
        self.text = ""
        """Reply text committed to the stream so far, sanitized."""
        self.interrupted = False
        """The client was told the run's cancel flag is set."""
        self._raised: BaseException | None = None

    def on_text(self, piece: str) -> None:
        """Commit one piece as a `text.delta`, holding back half a surrogate pair."""
        self._guarded(lambda: self._commit(piece))

    def cancelled(self) -> bool:
        """True once the run's cancel flag is set."""
        return self._guarded(self._flagged)

    def _guarded[T](self, hook: Callable[[], T]) -> T:
        """Run a hook; what one of them raised is raised again by every later one."""
        self._reraise()
        try:
            return hook()
        except BaseException as exc:
            self._raised = exc
            raise

    def _reraise(self) -> None:
        if self._raised is not None:
            raise self._raised

    def _commit(self, piece: str) -> None:
        piece = self._held + piece
        self._held = ""
        if piece and _HIGH_SURROGATES[0] <= piece[-1] <= _HIGH_SURROGATES[1]:
            piece, self._held = piece[:-1], piece[-1]
        delta = sanitize_text(piece)
        if not delta:
            return
        self._log.append(
            [],
            [TextDelta(generation_id=self._generation_id, delta=delta)],
            key=f"text.delta:{self._generation_id}:{self._chunks}",
        )
        self._chunks += 1
        self.text += delta

    def _flagged(self) -> bool:
        if not self.interrupted and self._cancel_requested():
            self.interrupted = True
        return self.interrupted

    def call(
        self, model: ModelClient, request: ChatRequest, deadline_at: datetime | None
    ) -> ModelResult:
        """Call the model, passing each optional argument only to a client that declares it.

        Raises:
            ModelCallError: The call failed, or its reply does not continue the text
                already streamed.
        """
        offered: dict[str, object] = {"on_text": self.on_text, "cancelled": self.cancelled}
        if deadline_at is not None:
            offered["deadline_at"] = deadline_at
        complete = cast("Callable[..., ModelResult]", model.complete)
        try:
            result = complete(
                request, **{k: v for k, v in offered.items() if k in _declared(model)}
            )
        finally:
            # Whatever the client did with a hook's error, it ends the call.
            self._reraise()
        if not _reply_text(result).startswith(self.text):
            raise ModelCallError(MISMATCH, raw_request=result.raw_request, retryable=True)
        return result

    def closing_events(self, result: ModelResult) -> list[ClientStreamEvent]:
        """Stream events of a successful reply: the text not yet sent, then the client's aborts.

        `model.text_delta` events are ignored: text comes from `on_text` and the reply.
        """
        events: list[ClientStreamEvent] = []
        rest = _reply_text(result)[len(self.text) :]
        if rest:
            events.append(TextDelta(generation_id=self._generation_id, delta=rest))
        events.extend(
            GenerationAborted(
                generation_id=self._generation_id,
                reason=None if event.reason is None else sanitize_text(event.reason),
            )
            for event in result.events
            if isinstance(event, ModelGenerationAborted)
        )
        return events


def _reply_text(result: ModelResult) -> str:
    """Sanitized assistant text of a reply."""
    choices = result.response.choices
    content = choices[0].message.content if choices else None
    return sanitize_text(content or "")


def _declared(model: ModelClient) -> Any:  # noqa: ANN401  # a read-only view of parameter names
    """Parameter names `model.complete` declares."""
    try:
        return inspect.signature(model.complete).parameters
    except (TypeError, ValueError):
        return ()
