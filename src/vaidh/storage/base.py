"""Pluggable object storage contracts, server-side opaque key generation, and exceptions."""

from __future__ import annotations

import hashlib
import re
import uuid
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from typing import BinaryIO

DEFAULT_CHUNK_SIZE = 65536
MAX_OBJECT_KEY_LENGTH = 512

_ID_SEGMENT_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}$")
_LEAF_SEGMENT_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}(?:\.[a-z0-9]{1,8})?$")
_EXT_RE = re.compile(r"^[a-z0-9]{1,8}$")
_SHA256_RE = re.compile(r"^[a-fA-F0-9]{64}$")


class StorageError(Exception):
    """Base exception for storage failures (messages must never leak host paths or secrets)."""


class StorageConfigurationError(StorageError):
    """Raised when storage backend configuration is invalid or unsupported."""


class InvalidObjectKeyError(StorageError):
    """Raised when an object key violates format rules or attempts path/symlink escape."""


class ObjectAlreadyExistsError(StorageError):
    """Raised when attempting to write to an object key that already exists."""


class ObjectNotFoundError(StorageError):
    """Raised when a requested object key does not exist in storage."""


class StorageIntegrityError(StorageError):
    """Raised when SHA-256 verification fails during write, read, or metadata inspection."""


class StorageIOError(StorageError):
    """Raised when the underlying storage backend encounters an unrecoverable I/O failure."""


@dataclass(frozen=True)
class StoredObjectMetadata:
    """Backend-agnostic metadata describing a stored private object (never contains host paths)."""

    backend: str
    object_key: str
    sha256: str
    byte_size: int
    content_type: str
    created_at: datetime


def normalize_sha256(expected_sha256: str | None) -> str | None:
    """Validate and normalize an optional 64-char hex SHA-256 digest."""
    if expected_sha256 is None:
        return None
    cleaned = expected_sha256.strip().lower()
    if not _SHA256_RE.match(cleaned):
        raise StorageIntegrityError("Expected SHA-256 digest must be a valid 64-character hex string.")
    return cleaned


def _validate_id_segment(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not _ID_SEGMENT_RE.match(value):
        raise InvalidObjectKeyError(f"Invalid {field_name} segment for object storage key.")
    return value


def generate_object_key(
    *,
    organization_id: str,
    matter_id: str,
    document_id: str,
    version_id: str,
    extension: str = "pdf",
) -> str:
    """Generate a server-controlled opaque UUID-backed key scoped by org, matter, doc, and version."""
    org = _validate_id_segment(organization_id, "organization_id")
    matter = _validate_id_segment(matter_id, "matter_id")
    doc = _validate_id_segment(document_id, "document_id")
    ver = _validate_id_segment(version_id, "version_id")

    ext_clean = extension.strip().lower().lstrip(".")
    if not _EXT_RE.match(ext_clean):
        raise InvalidObjectKeyError("Invalid object extension format.")

    key = f"orgs/{org}/matters/{matter}/documents/{doc}/versions/{ver}/{uuid.uuid4().hex}.{ext_clean}"
    validate_object_key(key)
    return key


def validate_object_key(object_key: str) -> tuple[str, ...]:
    """Strictly validate canonical tenant-scoped object key without trusting paths or user filenames."""
    if not isinstance(object_key, str) or not object_key:
        raise InvalidObjectKeyError("Object key must be a non-empty string.")
    if len(object_key) > MAX_OBJECT_KEY_LENGTH:
        raise InvalidObjectKeyError("Object key exceeds maximum allowed length.")
    if any(ch in object_key for ch in ("\x00", "\\", ":", "?", "#", " ")):
        raise InvalidObjectKeyError("Object key contains forbidden control, separator, or scheme characters.")
    if object_key.startswith("/") or object_key.endswith("/") or "//" in object_key:
        raise InvalidObjectKeyError("Object key must be relative without leading, trailing, or empty slashes.")

    parts = tuple(object_key.split("/"))
    if len(parts) != 9:
        raise InvalidObjectKeyError("Object key does not match required canonical hierarchy.")
    if (parts[0], parts[2], parts[4], parts[6]) != ("orgs", "matters", "documents", "versions"):
        raise InvalidObjectKeyError("Object key prefix does not match required tenant hierarchy.")

    for idx in (1, 3, 5, 7):
        seg = parts[idx]
        if seg in {".", ".."} or ".." in seg or not _ID_SEGMENT_RE.match(seg):
            raise InvalidObjectKeyError("Object key contains invalid hierarchy identifier.")

    leaf = parts[8]
    if leaf in {".", ".."} or ".." in leaf or not _LEAF_SEGMENT_RE.match(leaf):
        raise InvalidObjectKeyError("Object key contains invalid leaf object identifier.")

    return parts


class ObjectStorageBackend(ABC):
    """Abstract binary object store enabling seamless switching between local FS and S3/MinIO."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Short backend identifier ('local' or 's3')."""

    @abstractmethod
    def put_object(
        self,
        object_key: str,
        data: BinaryIO | Iterable[bytes],
        *,
        content_type: str = "application/pdf",
        expected_sha256: str | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> StoredObjectMetadata:
        """Atomically stream and persist an object without loading all bytes into RAM."""

    @abstractmethod
    def open_object(
        self,
        object_key: str,
        *,
        expected_sha256: str | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> Iterator[bytes]:
        """Stream stored bytes in bounded chunks, verifying expected_sha256 if provided."""

    @abstractmethod
    def delete_object(self, object_key: str) -> bool:
        """Safely delete object_key inside storage boundary; returns False if already missing."""

    @abstractmethod
    def object_exists(self, object_key: str) -> bool:
        """Return True iff object_key exists as a valid object in storage."""

    @abstractmethod
    def get_object_metadata(self, object_key: str) -> StoredObjectMetadata:
        """Return verified metadata (including SHA-256 and byte_size) or raise ObjectNotFoundError."""

    def read_object(
        self,
        object_key: str,
        *,
        expected_sha256: str | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> bytes:
        """Read bounded object bytes while verifying integrity end-to-end."""
        buf = bytearray()
        for chunk in self.open_object(object_key, expected_sha256=expected_sha256, chunk_size=chunk_size):
            buf.extend(chunk)
        return bytes(buf)

    def verify_object(self, object_key: str, expected_sha256: str) -> StoredObjectMetadata:
        """Stream-verify stored object bytes against expected_sha256 without retaining bytes in RAM."""
        norm = normalize_sha256(expected_sha256)
        assert norm is not None
        meta = self.get_object_metadata(object_key)
        if meta.sha256 != norm:
            raise StorageIntegrityError("Stored object checksum verification failed.")
        return meta
