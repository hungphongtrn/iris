"""S3 content-addressed ArtifactStore with lazy boto3 import and injectable client."""

from __future__ import annotations

import hashlib
import importlib
from typing import TYPE_CHECKING, Protocol, cast

from iris.adapters.artifacts._common import validate_artifact_id
from iris.core.errors import ArtifactNotFoundError
from iris.core.types import ArtifactRef

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from iris.core.protocols import ArtifactStore

_NOT_FOUND_CODES = frozenset({"NoSuchKey", "NoSuchBucket", "NotFoundException", "404", "NotFound"})
_HTTP_NOT_FOUND = 404


class S3Client(Protocol):
    """Minimal boto3 S3 client surface used by S3ArtifactStore (stub-friendly)."""

    def put_object(
        self,
        *,
        Bucket: str,  # noqa: N803  # boto3 keyword argument name
        Key: str,  # noqa: N803  # boto3 keyword argument name
        Body: bytes,  # noqa: N803  # boto3 keyword argument name
        ContentType: str,  # noqa: N803  # boto3 keyword argument name
        Metadata: dict[str, str],  # noqa: N803  # boto3 keyword argument name
    ) -> object:
        """Store an object in S3."""

    def get_object(
        self,
        *,
        Bucket: str,  # noqa: N803  # boto3 keyword argument name
        Key: str,  # noqa: N803  # boto3 keyword argument name
    ) -> Mapping[str, object]:
        """Fetch an object from S3, returning a mapping with a Body stream."""


class _ReadableBody(Protocol):
    """Streaming body returned by boto3 get_object."""

    def read(self) -> bytes:
        """Read all bytes from the body stream."""


def _load_default_client() -> S3Client:
    """Import boto3 lazily and create a default S3 client."""
    try:
        module = importlib.import_module("boto3")
    except ImportError as exc:
        msg = "S3ArtifactStore requires boto3; install the optional 'aws' extra (iris[aws])"
        raise ImportError(msg) from exc
    factory = vars(module).get("client")
    if not callable(factory):
        msg = "boto3 module has no client factory"
        raise TypeError(msg)
    factory_callable = cast("Callable[[str], object]", factory)
    return cast("S3Client", factory_callable("s3"))


def _is_not_found(exc: Exception) -> bool:
    """Detect botocore/stub not-found errors without importing botocore."""
    response = getattr(exc, "response", None)
    if not isinstance(response, dict):
        return isinstance(exc, FileNotFoundError)
    response_dict = cast("dict[str, object]", response)
    error = response_dict.get("Error")
    if isinstance(error, dict):
        code = cast("dict[str, object]", error).get("Code")
        if isinstance(code, str) and code in _NOT_FOUND_CODES:
            return True
        if code == _HTTP_NOT_FOUND:
            return True
    metadata = response_dict.get("ResponseMetadata")
    if isinstance(metadata, dict):
        status = cast("dict[str, object]", metadata).get("HTTPStatusCode")
        return status == _HTTP_NOT_FOUND
    return False


def _read_body(body: object) -> bytes:
    """Read bytes from a boto3 StreamingBody or a stub object with read()."""
    if isinstance(body, bytes):
        return body
    if isinstance(body, bytearray):
        return bytes(body)
    read_attribute = getattr(body, "read", None)
    if not callable(read_attribute):
        msg = f"S3 get_object response Body is not readable: {type(body).__name__}"
        raise TypeError(msg)
    reader = cast("_ReadableBody", body)
    data = reader.read()
    if isinstance(data, bytes):
        return data
    if isinstance(data, bytearray):
        return bytes(data)
    msg = f"S3 Body.read() returned {type(data).__name__}, expected bytes"
    raise TypeError(msg)


class S3ArtifactStore:
    """Content-addressed ArtifactStore backed by one S3 bucket (boto3 client)."""

    def __init__(
        self,
        bucket: str,
        *,
        client: S3Client | None = None,
        prefix: str = "",
    ) -> None:
        """Create a store for `bucket`; uses boto3 only when `client` is omitted."""
        if not bucket:
            msg = "bucket must not be empty"
            raise ValueError(msg)
        self._bucket = bucket
        self._client: S3Client = _load_default_client() if client is None else client
        self._prefix = prefix.strip("/")

    def _key_for(self, artifact_id: str) -> str:
        """Return the bucket key for a validated artifact id."""
        validate_artifact_id(artifact_id)
        if self._prefix:
            return f"{self._prefix}/{artifact_id}"
        return artifact_id

    def put(self, data: bytes, mime_type: str) -> ArtifactRef:
        """Upload bytes under their SHA-256 digest and return an ArtifactRef."""
        digest = hashlib.sha256(data).hexdigest()
        key = self._key_for(digest)
        self._client.put_object(
            Bucket=self._bucket,
            Key=key,
            Body=data,
            ContentType=mime_type,
            Metadata={"sha256": digest, "size-bytes": str(len(data))},
        )
        return ArtifactRef(
            artifact_id=digest,
            mime_type=mime_type,
            size_bytes=len(data),
            sha256=digest,
        )

    def get(self, artifact_id: str) -> bytes:
        """Download bytes by artifact id, mapping missing objects to ArtifactNotFoundError."""
        key = self._key_for(artifact_id)
        try:
            response = self._client.get_object(Bucket=self._bucket, Key=key)
        except Exception as exc:
            if _is_not_found(exc):
                raise ArtifactNotFoundError(artifact_id) from exc
            raise
        if "Body" not in response:
            raise ArtifactNotFoundError(artifact_id)
        return _read_body(response["Body"])


def _assert_protocol_conformance(store: ArtifactStore) -> ArtifactStore:
    """Static-only helper documenting protocol conformance."""
    return store
