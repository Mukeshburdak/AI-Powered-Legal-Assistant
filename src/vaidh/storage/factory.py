"""Factory resolving configured ObjectStorageBackend without leaking internal paths."""

from __future__ import annotations

from vaidh.config.runtime import RuntimeConfig
from vaidh.storage.base import ObjectStorageBackend, StorageConfigurationError
from vaidh.storage.local import LocalFilesystemStorage


def create_storage_backend(runtime_config: RuntimeConfig) -> ObjectStorageBackend:
    """Instantiate configured object storage backend."""
    backend = runtime_config.storage_backend.strip().lower()
    if backend == "local":
        return LocalFilesystemStorage(runtime_config.storage_root)
    if backend == "s3":
        raise StorageConfigurationError(
            "S3/MinIO object storage backend is not yet enabled; configure VAIDH_STORAGE_BACKEND=local."
        )
    raise StorageConfigurationError(f"Unsupported storage backend configured: {backend!r}.")
