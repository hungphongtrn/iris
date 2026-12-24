"""Tests for LocalDiskArtifactStore."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, cast

import pytest

from iris.adapters.artifacts import LocalDiskArtifactStore
from iris.core.errors import ArtifactNotFoundError

if TYPE_CHECKING:
    from pathlib import Path

    from iris.core.protocols import ArtifactStore


def test_put_is_content_addressed_and_get_roundtrips(tmp_path: Path) -> None:
    store = LocalDiskArtifactStore(tmp_path / "nested" / "artifacts")
    data = b"hello artifact bytes"
    ref = store.put(data, "text/plain")

    digest = hashlib.sha256(data).hexdigest()
    assert ref.artifact_id == digest
    assert ref.sha256 == digest
    assert ref.size_bytes == len(data)
    assert ref.mime_type == "text/plain"
    assert store.get(ref.artifact_id) == data
    blob_path = store.root / f"{digest}.blob"
    assert blob_path.exists()
    assert blob_path.read_bytes() == data


def test_put_same_bytes_twice_is_idempotent(tmp_path: Path) -> None:
    store = LocalDiskArtifactStore(tmp_path)
    first = store.put(b"same", "application/octet-stream")
    second = store.put(b"same", "application/octet-stream")
    assert first == second
    assert len(list(tmp_path.glob("*.blob"))) == 1
    assert not list(tmp_path.glob(".*.tmp"))


def test_empty_and_binary_payloads(tmp_path: Path) -> None:
    store = LocalDiskArtifactStore(tmp_path)
    empty = store.put(b"", "text/plain")
    assert empty.size_bytes == 0
    assert empty.artifact_id == hashlib.sha256(b"").hexdigest()
    assert store.get(empty.artifact_id) == b""

    binary = bytes(range(256)) * 4
    ref = store.put(binary, "application/octet-stream")
    assert store.get(ref.artifact_id) == binary
    assert ref.size_bytes == len(binary)


def test_missing_artifact_raises(tmp_path: Path) -> None:
    store = LocalDiskArtifactStore(tmp_path)
    missing = "0" * 64
    with pytest.raises(ArtifactNotFoundError):
        store.get(missing)


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        "abc",
        "A" * 64,
        "g" * 64,
        "../etc/passwd",
        "0" * 63,
        "0" * 65,
        "0" * 64 + "/../x",
    ],
)
def test_invalid_artifact_ids_raise_without_touching_disk(tmp_path: Path, bad_id: str) -> None:
    store = LocalDiskArtifactStore(tmp_path)
    with pytest.raises(ArtifactNotFoundError):
        store.get(bad_id)


def test_store_root_is_created_lazily(tmp_path: Path) -> None:
    root = tmp_path / "does-not-exist-yet"
    store = LocalDiskArtifactStore(root)
    assert not root.exists()
    store.put(b"x", "text/plain")
    assert root.is_dir()


def test_store_is_usable_through_protocol_type(tmp_path: Path) -> None:
    store = cast("ArtifactStore", LocalDiskArtifactStore(tmp_path))
    ref = store.put(b"protocol", "text/plain")
    assert store.get(ref.artifact_id) == b"protocol"
