"""Shared helpers for artifact store adapters."""

from __future__ import annotations

from iris.core.errors import ArtifactNotFoundError

_SHA256_HEX_LENGTH = 64
_HEX_DIGITS = frozenset("0123456789abcdef")


def validate_artifact_id(artifact_id: str) -> None:
    """Reject artifact ids that are not lowercase hex SHA-256 digests."""
    if len(artifact_id) != _SHA256_HEX_LENGTH or any(
        char not in _HEX_DIGITS for char in artifact_id
    ):
        raise ArtifactNotFoundError(artifact_id)
