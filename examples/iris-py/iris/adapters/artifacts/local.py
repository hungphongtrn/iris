"""Local-disk content-addressed ArtifactStore for development and tests."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from iris.adapters.artifacts._common import validate_artifact_id
from iris.core.errors import ArtifactNotFoundError
from iris.core.types import ArtifactRef

if TYPE_CHECKING:
    from iris.core.protocols import ArtifactStore


class LocalDiskArtifactStore:
    """Content-addressed blob store writing `<sha256>.blob` files under a root dir."""

    def __init__(self, root: str | Path) -> None:
        """Store blobs under `root` (created lazily on first put)."""
        self.root = Path(root)

    def _path_for(self, artifact_id: str) -> Path:
        """Validate an artifact id and return its blob path."""
        validate_artifact_id(artifact_id)
        return self.root / f"{artifact_id}.blob"

    def put(self, data: bytes, mime_type: str) -> ArtifactRef:
        """Write bytes atomically under their SHA-256 digest and return an ArtifactRef."""
        digest = hashlib.sha256(data).hexdigest()
        self.root.mkdir(parents=True, exist_ok=True)
        target = self.root / f"{digest}.blob"
        if not target.exists():
            fd, tmp_name = tempfile.mkstemp(dir=self.root, prefix=f".{digest}.", suffix=".tmp")
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(data)
                tmp_path.replace(target)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
        return ArtifactRef(
            artifact_id=digest,
            mime_type=mime_type,
            size_bytes=len(data),
            sha256=digest,
        )

    def get(self, artifact_id: str) -> bytes:
        """Read bytes by artifact id, raising ArtifactNotFoundError when missing."""
        path = self._path_for(artifact_id)
        try:
            return path.read_bytes()
        except FileNotFoundError as exc:
            raise ArtifactNotFoundError(artifact_id) from exc


# Compile-time check that LocalDiskArtifactStore satisfies ArtifactStore.
def _assert_protocol_conformance(store: ArtifactStore) -> ArtifactStore:
    """Static-only helper documenting protocol conformance."""
    return store
