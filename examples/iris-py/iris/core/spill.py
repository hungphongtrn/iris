"""Values too large to journal inline go to the ArtifactStore (SPEC §5.10)."""

import hashlib

from iris.core.errors import IrisError
from iris.core.protocols import ArtifactStore
from iris.core.types import ArtifactRef

DEFAULT_INLINE_LIMIT_BYTES = 262_144
PREVIEW_CHARS = 1024


def load_artifact(artifacts: ArtifactStore, ref: ArtifactRef) -> bytes:
    """Fetch the bytes behind a reference the core journaled, verified by digest.

    Raises:
        IrisError: The stored bytes do not match `ref.sha256`.

    SPEC §5.10.
    """
    data = artifacts.get(ref.artifact_id)
    if hashlib.sha256(data).hexdigest() != ref.sha256:
        msg = f"artifact {ref.artifact_id}: stored bytes do not match their sha256"
        raise IrisError(msg)
    return data


def cap_content(
    artifacts: ArtifactStore, text: str, max_bytes: int, keep: dict[str, object]
) -> tuple[object, ArtifactRef | None]:
    """Content of an `execute.result`: `text` itself, or a preview of it past the byte cap.

    A spilled result keeps the `keep` entries at the top level, outside the preview,
    so large output can never hide them.

    SPEC §5.10.
    """
    data = text.encode("utf-8")
    if len(data) <= max_bytes:
        return text, None
    ref = artifacts.put(data, "application/json")
    content = {
        "truncated": True,
        "artifact": ref.model_dump(mode="json"),
        "original_bytes": len(data),
        "preview": text[:PREVIEW_CHARS],
        **keep,
    }
    return content, ref
