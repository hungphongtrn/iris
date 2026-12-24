"""Content-addressed in-memory ArtifactStore."""

import hashlib
from typing import override

from iris.core.errors import ArtifactNotFoundError
from iris.core.protocols import ArtifactStore
from iris.core.types import ArtifactRef


class InMemoryArtifactStore(ArtifactStore):
    """Immutable blob map keyed by lowercase SHA-256 hex digest."""

    def __init__(self) -> None:
        """Create an empty store."""
        self._blobs: dict[str, bytes] = {}
        self._mime: dict[str, str] = {}

    @override
    def put(self, data: bytes, mime_type: str) -> ArtifactRef:
        """Store bytes and return their content-addressed ArtifactRef."""
        digest = hashlib.sha256(data).hexdigest()
        self._blobs[digest] = bytes(data)
        self._mime[digest] = mime_type
        return ArtifactRef(
            artifact_id=digest,
            mime_type=mime_type,
            size_bytes=len(data),
            sha256=digest,
        )

    @override
    def get(self, artifact_id: str) -> bytes:
        """Fetch stored bytes or raise ArtifactNotFoundError."""
        try:
            return self._blobs[artifact_id]
        except KeyError:
            msg = f"unknown artifact {artifact_id}"
            raise ArtifactNotFoundError(msg) from None

    def mime_type(self, artifact_id: str) -> str | None:
        """MIME type recorded at put() time (test helper)."""
        return self._mime.get(artifact_id)
