"""What vectors cannot express about live text and spilled values (SPEC §3.4, §5.3, §5.10)."""

from collections.abc import Callable
from typing import override

import pytest

from iris.adapters.memory import MockModelClient, chat_response
from iris.core.errors import IrisError, LeaseError
from iris.core.protocols import ModelResult
from iris.core.spill import load_artifact
from iris.core.types import ArtifactRef, ChatRequest, SessionBusy
from tests.core.test_turns import user
from tests.support import make_harness


class _Streaming(MockModelClient):
    """Hands over two pieces, running `between` after the first."""

    def __init__(self, between: Callable[[], None] = lambda: None) -> None:
        super().__init__([chat_response(content="ab")])
        self.between = between
        self.errors: list[BaseException] = []

    @override
    def complete(
        self, request: ChatRequest, *, on_text: Callable[[str], None] | None = None
    ) -> ModelResult:
        assert on_text is not None
        try:
            on_text("a")
            self.between()
            on_text("b")
        except BaseException as exc:
            self.errors.append(exc)
            raise
        return super().complete(request)


def test_each_piece_is_committed_under_its_own_idempotency_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = make_harness(model=_Streaming())
    keys: list[str] = []
    append = harness.journal.append

    def recording(*args: object) -> object:
        keys.append(str(args[3]))
        return append(*args)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(harness.journal, "append", recording)
    harness.drive("s1", user())
    assert [key[key.index("text.delta:") :] for key in keys if ":text.delta:" in key] == [
        "text.delta:generation-1:0",
        "text.delta:generation-1:1",
    ]


def test_a_lease_lost_while_streaming_passes_through_the_client() -> None:
    harness = make_harness()

    def take_over() -> None:
        harness.advance(3600)
        harness.journal.acquire_lease("s1", 60, harness.clock.now())

    model = _Streaming(take_over)
    harness.model = model
    outcome = harness.drive("s1", user())
    assert isinstance(outcome, SessionBusy)
    assert outcome.reason == "lease_lost"
    assert [type(error) for error in model.errors] == [LeaseError]
    assert harness.stream_types("s1") == ["turn.started", "text.delta"]


def test_loading_an_artifact_verifies_its_digest() -> None:
    artifacts = make_harness().artifacts
    ref = artifacts.put(b"value", "application/json")
    assert load_artifact(artifacts, ref) == b"value"
    other = ArtifactRef(
        artifact_id=ref.artifact_id, sha256="0" * 64, mime_type=ref.mime_type, size_bytes=5
    )
    with pytest.raises(IrisError, match="sha256"):
        load_artifact(artifacts, other)
