"""Tests for S3ArtifactStore using a stub S3 client (never real AWS)."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

from iris.adapters.artifacts import S3ArtifactStore
from iris.adapters.artifacts import s3 as s3_module
from iris.core.errors import ArtifactNotFoundError

if TYPE_CHECKING:
    from collections.abc import Mapping


class _FakeClientError(Exception):
    """Stub stand-in for botocore.exceptions.ClientError."""

    def __init__(self, response: dict[str, object]) -> None:
        self.response = response
        super().__init__("fake s3 error")


class FakeBody:
    """Stub StreamingBody with a read() method."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self.read_calls = 0

    def read(self) -> bytes:
        """Return the stored bytes and count calls."""
        self.read_calls += 1
        return self._data


class FakeS3Client:
    """In-memory stub matching the S3 client methods used by S3ArtifactStore."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], dict[str, object]] = {}
        self.put_calls: list[dict[str, object]] = []
        self.get_calls: list[dict[str, object]] = []
        self.raise_on_get: Exception | None = None
        self.omit_body = False

    def put_object(
        self,
        *,
        Bucket: str,  # noqa: N803  # boto3 keyword name
        Key: str,  # noqa: N803  # boto3 keyword name
        Body: bytes,  # noqa: N803  # boto3 keyword name
        ContentType: str,  # noqa: N803  # boto3 keyword name
        Metadata: dict[str, str],  # noqa: N803  # boto3 keyword name
    ) -> object:
        """Store an object in memory."""
        key = (Bucket, Key)
        self.objects[key] = {
            "Body": Body,
            "ContentType": ContentType,
            "Metadata": dict(Metadata),
        }
        self.put_calls.append(
            {
                "Bucket": Bucket,
                "Key": Key,
                "Body": Body,
                "ContentType": ContentType,
                "Metadata": dict(Metadata),
            }
        )
        return {"ETag": "fake-etag"}

    def get_object(
        self,
        *,
        Bucket: str,  # noqa: N803  # boto3 keyword name
        Key: str,  # noqa: N803  # boto3 keyword name
    ) -> Mapping[str, object]:
        """Fetch an object from memory or raise a stub error."""
        self.get_calls.append({"Bucket": Bucket, "Key": Key})
        if self.raise_on_get is not None:
            raise self.raise_on_get
        obj = self.objects.get((Bucket, Key))
        if obj is None:
            raise _FakeClientError(
                {
                    "Error": {"Code": "NoSuchKey", "Message": "missing"},
                    "ResponseMetadata": {"HTTPStatusCode": 404},
                }
            )
        if self.omit_body:
            return {"ContentType": obj["ContentType"]}
        return {
            "Body": FakeBody(cast("bytes", obj["Body"])),
            "ContentType": obj["ContentType"],
            "Metadata": obj["Metadata"],
        }


def test_put_and_get_roundtrip_with_stub_client() -> None:
    stub = FakeS3Client()
    store = S3ArtifactStore("my-bucket", client=stub, prefix="/artifacts/")
    data = b"s3 artifact payload"
    ref = store.put(data, "application/json")

    digest = hashlib.sha256(data).hexdigest()
    assert ref.artifact_id == digest
    assert ref.sha256 == digest
    assert ref.size_bytes == len(data)
    assert ref.mime_type == "application/json"
    assert ("my-bucket", f"artifacts/{digest}") in stub.objects
    put_call = stub.put_calls[0]
    assert put_call["Bucket"] == "my-bucket"
    assert put_call["Key"] == f"artifacts/{digest}"
    assert put_call["Body"] == data
    assert put_call["ContentType"] == "application/json"
    assert put_call["Metadata"] == {"sha256": digest, "size-bytes": str(len(data))}
    assert store.get(ref.artifact_id) == data
    assert stub.get_calls == [{"Bucket": "my-bucket", "Key": f"artifacts/{digest}"}]


def test_empty_prefix_uses_bare_digest_key() -> None:
    stub = FakeS3Client()
    store = S3ArtifactStore("bucket", client=stub)
    ref = store.put(b"x", "text/plain")
    assert stub.put_calls[0]["Key"] == ref.sha256


def test_missing_key_maps_to_artifact_not_found() -> None:
    stub = FakeS3Client()
    store = S3ArtifactStore("bucket", client=stub)
    missing = "a" * 64
    with pytest.raises(ArtifactNotFoundError):
        store.get(missing)


def test_response_metadata_404_maps_to_not_found() -> None:
    stub = FakeS3Client()
    stub.raise_on_get = _FakeClientError(
        {"Error": {"Code": "Unknown"}, "ResponseMetadata": {"HTTPStatusCode": 404}}
    )
    store = S3ArtifactStore("bucket", client=stub)
    with pytest.raises(ArtifactNotFoundError):
        store.get("b" * 64)


def test_file_not_found_error_maps_to_artifact_not_found() -> None:
    stub = FakeS3Client()
    stub.raise_on_get = FileNotFoundError("nope")
    store = S3ArtifactStore("bucket", client=stub)
    with pytest.raises(ArtifactNotFoundError):
        store.get("c" * 64)


def test_other_errors_propagate() -> None:
    stub = FakeS3Client()
    stub.raise_on_get = _FakeClientError({"Error": {"Code": "AccessDenied"}})
    store = S3ArtifactStore("bucket", client=stub)
    with pytest.raises(_FakeClientError):
        store.get("d" * 64)


def test_invalid_artifact_id_does_not_call_s3() -> None:
    stub = FakeS3Client()
    store = S3ArtifactStore("bucket", client=stub)
    with pytest.raises(ArtifactNotFoundError):
        store.get("../other")
    assert stub.get_calls == []


def test_missing_body_maps_to_artifact_not_found() -> None:
    stub = FakeS3Client()
    stub.omit_body = True
    store = S3ArtifactStore("bucket", client=stub)
    store.put(b"bodyless", "text/plain")
    with pytest.raises(ArtifactNotFoundError):
        store.get(hashlib.sha256(b"bodyless").hexdigest())


def test_unreadable_body_raises_type_error() -> None:
    stub = FakeS3Client()
    stub.objects[("bucket", "e" * 64)] = {"Body": 123, "ContentType": "text/plain", "Metadata": {}}
    store = S3ArtifactStore("bucket", client=stub)
    with pytest.raises(TypeError, match="read\\(\\) returned"):
        store.get("e" * 64)


def test_boto3_is_not_imported_when_client_stub_is_supplied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_import(name: str) -> object:
        msg = f"unexpected import: {name}"
        raise AssertionError(msg)

    monkeypatch.setattr(s3_module.importlib, "import_module", fail_import)
    stub = FakeS3Client()
    store = S3ArtifactStore("bucket", client=stub)
    assert store.get(store.put(b"lazy", "text/plain").artifact_id) == b"lazy"


def test_missing_boto3_raises_actionable_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing_module(_name: str) -> object:
        msg = "boto3 missing"
        raise ModuleNotFoundError(msg)

    monkeypatch.setattr(s3_module.importlib, "import_module", missing_module)
    with pytest.raises(ImportError, match=r"iris\[aws\]"):
        S3ArtifactStore("bucket")


def test_malformed_boto3_module_raises_type_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(s3_module.importlib, "import_module", lambda _name: SimpleNamespace())
    with pytest.raises(TypeError, match="client factory"):
        S3ArtifactStore("bucket")


def test_default_client_factory_is_used_when_present(monkeypatch: pytest.MonkeyPatch) -> None:
    stub = FakeS3Client()
    calls: list[str] = []

    def factory(service: str) -> FakeS3Client:
        calls.append(service)
        return stub

    monkeypatch.setattr(
        s3_module.importlib, "import_module", lambda _name: SimpleNamespace(client=factory)
    )
    store = S3ArtifactStore("bucket-from-factory")
    ref = store.put(b"via factory", "text/plain")
    assert calls == ["s3"]
    assert store.get(ref.artifact_id) == b"via factory"


def test_empty_bucket_is_rejected() -> None:
    with pytest.raises(ValueError, match="bucket"):
        S3ArtifactStore("", client=FakeS3Client())
