"""llm.request stays small and hashes the sent messages; the full audit is optional."""

import json
from dataclasses import replace
from typing import override

import pytest

from iris.adapters.memory import InMemoryArtifactStore, MockModelClient, chat_response
from iris.core.canonical import canonical_json, sha256_hex
from iris.core.loop import drive
from iris.core.types import ArtifactRef, LlmRequest, UserMessage
from tests.support import DEFAULT_PRINCIPAL, Harness, make_harness


def _turn(harness: Harness, text: str, *, audit: bool = False) -> None:
    harness.model = MockModelClient([chat_response(content="ok")])
    deps = harness.deps()
    if audit:
        deps = replace(deps, audit_requests=True)
    drive("s1", UserMessage(principal=DEFAULT_PRINCIPAL, text=text), deps, harness.budget)


def test_llm_request_size_does_not_grow_with_history() -> None:
    harness = make_harness()
    for _ in range(40):
        _turn(harness, "abcdefghij" * 20)
    records = harness.records_of("s1", LlmRequest)
    sizes = [
        len(canonical_json(r.model_dump(mode="json", exclude={"offset", "run_id", "ts"})))
        for r in records
    ]
    assert records[-1].message_count == 80
    assert max(sizes) - min(sizes) <= 4
    assert records[-1].audit is None


def test_message_hash_covers_the_whole_list() -> None:
    harness = make_harness()
    _turn(harness, "one")
    harness.model = MockModelClient([chat_response(content="ok")])
    harness.drive("s1", UserMessage(principal=DEFAULT_PRINCIPAL, text="two"))
    record = harness.records_of("s1", LlmRequest)[-1]
    sent = [
        m.model_dump(mode="json", exclude_none=True) for m in harness.model.requests[0].messages
    ]
    assert (record.message_count, record.messages_sha256) == (len(sent), sha256_hex(sent))
    assert "messages" not in record.request


def test_audit_stores_the_full_request() -> None:
    harness = make_harness()
    _turn(harness, "hi", audit=True)
    record = harness.records_of("s1", LlmRequest)[0]
    assert record.audit is not None
    stored = json.loads(harness.artifacts.get(record.audit.artifact_id))
    assert stored == harness.model.requests[0].model_dump(mode="json", exclude_none=True)


class _FailingStore(InMemoryArtifactStore):
    @override
    def put(self, data: bytes, mime_type: str) -> ArtifactRef:
        msg = "store unavailable"
        raise OSError(msg)


def test_failed_audit_store_fails_the_invocation_before_the_model_call() -> None:
    harness = make_harness()
    harness.artifacts = _FailingStore()
    with pytest.raises(OSError, match="unavailable"):
        _turn(harness, "hi", audit=True)
    assert harness.records_of("s1", LlmRequest) == []
    assert harness.model.requests == []
