"""Persistent tenant-isolated object storage abstraction for Vaidh Phase 2A+."""

from vaidh.storage.base import (
    DEFAULT_CHUNK_SIZE,
    InvalidObjectKeyError,
    ObjectAlreadyExistsError,
    ObjectNotFoundError,
    ObjectStorageBackend,
    StorageConfigurationError,
    StorageError,
    StorageIntegrityError,
    StorageIOError,
    StoredObjectMetadata,
    generate_object_key,
    validate_object_key,
)
from vaidh.storage.factory import create_storage_backend
from vaidh.storage.local import LocalFilesystemStorage

__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "InvalidObjectKeyError",
    "LocalFilesystemStorage",
    "ObjectAlreadyExistsError",
    "ObjectNotFoundError",
    "ObjectStorageBackend",
    "StorageConfigurationError",
    "StorageError",
    "StorageIOError",
    "StorageIntegrityError",
    "StoredObjectMetadata",
    "create_storage_backend",
    "generate_object_key",
    "validate_object_key",
]
