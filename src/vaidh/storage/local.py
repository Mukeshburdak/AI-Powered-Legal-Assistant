"""Hardened local persistent filesystem backend for ObjectStorageBackend."""

from __future__ import annotations

import hashlib
import logging
import os
import pathlib
import stat
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import BinaryIO

from vaidh.storage.base import (
    DEFAULT_CHUNK_SIZE,
    InvalidObjectKeyError,
    ObjectAlreadyExistsError,
    ObjectNotFoundError,
    ObjectStorageBackend,
    StorageConfigurationError,
    StorageError,
    StorageIOError,
    StorageIntegrityError,
    StoredObjectMetadata,
    normalize_sha256,
    validate_object_key,
)

logger = logging.getLogger("vaidh.storage.local")

_USE_DIR_FD = os.name == "posix" and hasattr(os, "O_DIRECTORY") and (os.open in os.supports_dir_fd)


def _iter_data_chunks(data: BinaryIO | Iterable[bytes], chunk_size: int) -> Iterator[bytes]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if hasattr(data, "read"):
        while True:
            chunk = data.read(chunk_size)  # type: ignore[union-attr]
            if not chunk:
                break
            if not isinstance(chunk, (bytes, bytearray, memoryview)):
                raise StorageIOError("Stream read did not return bytes.")
            yield bytes(chunk)
    else:
        for item in data:
            if not isinstance(item, (bytes, bytearray, memoryview)):
                raise StorageIOError("Stream iterable yielded non-bytes chunk.")
            if item:
                yield bytes(item)


class LocalFilesystemStorage(ObjectStorageBackend):
    """Stores private legal objects on disk with traversal, symlink, atomic-write, and hash checks.

    Platform security notes:
    - On POSIX (Linux/macOS), directory traversal, file creation, atomic hard-link commit,
      reads, and deletes use directory-descriptor-relative syscalls (`dir_fd`) with
      `O_DIRECTORY | O_NOFOLLOW` so parent directory components cannot be swapped for symlinks
      after path validation.
    - On Windows/NTFS, Python lacks `dir_fd` support and `O_NOFOLLOW`; protection relies on
      per-segment symlink/junction/realpath checks before each operation, `O_EXCL` temporary file
      creation, and kernel-atomic `os.link` non-overwriting commit. Restrictive host ACLs on the
      storage root remain mandatory on Windows.
    - Writes NEVER fall back to an unsafe `exists()` + `os.replace()` pattern if hard links are
      unsupported; the write fails safely with `StorageIOError`.
    """

    def __init__(
        self,
        storage_root: pathlib.Path | str,
        *,
        default_chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> None:
        raw_str = str(storage_root).strip()
        if not raw_str or "\x00" in raw_str:
            raise StorageConfigurationError("Invalid local storage root configuration.")
        raw_path = pathlib.Path(raw_str)
        if raw_path.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(raw_path)):
            raise StorageConfigurationError("Local storage root must not be a symbolic link or junction.")

        try:
            raw_path.mkdir(parents=True, exist_ok=True)
            if os.name == "posix":
                os.chmod(raw_path, 0o700)
            resolved_root = pathlib.Path(os.path.realpath(raw_path))
            root_st = os.lstat(resolved_root)
            if stat.S_ISLNK(root_st.st_mode) or not stat.S_ISDIR(root_st.st_mode):
                raise StorageConfigurationError("Local storage root must be a real directory.")
        except StorageConfigurationError:
            raise
        except OSError as exc:
            raise StorageConfigurationError("Unable to initialize configured local storage root.") from exc

        if os.path.normcase(str(resolved_root)) != os.path.normcase(str(raw_path.absolute())):
            try:
                st = os.lstat(raw_path)
                if stat.S_ISLNK(st.st_mode):
                    raise StorageConfigurationError("Local storage root cannot reference a symlink.")
            except OSError as exc:
                raise StorageConfigurationError("Unable to inspect configured local storage root.") from exc

        self._root = resolved_root
        self._root_dev_ino = (root_st.st_dev, root_st.st_ino)
        self._default_chunk_size = max(1024, int(default_chunk_size))

    @property
    def backend_name(self) -> str:
        return "local"

    def _assert_no_symlink_segment(self, path_obj: pathlib.Path) -> None:
        try:
            if path_obj.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(path_obj)):
                raise InvalidObjectKeyError("Symbolic links or junctions are forbidden inside object storage hierarchy.")
            st = os.lstat(path_obj)
            if stat.S_ISLNK(st.st_mode):
                raise InvalidObjectKeyError("Symbolic links are forbidden inside object storage hierarchy.")
            real_candidate = pathlib.Path(os.path.realpath(path_obj))
            if os.path.normcase(os.path.commonpath([str(self._root), str(real_candidate)])) != os.path.normcase(
                str(self._root)
            ):
                raise InvalidObjectKeyError("Storage path escapes configured root boundary.")
        except FileNotFoundError:
            return
        except InvalidObjectKeyError:
            raise
        except OSError as exc:
            raise StorageIOError("Unable to verify object path containment.") from exc

    def _resolve_safe_path(self, object_key: str) -> pathlib.Path:
        segments = validate_object_key(object_key)
        cur = self._root
        for seg in segments:
            cur = cur / seg
            self._assert_no_symlink_segment(cur)

        resolved_parent = pathlib.Path(os.path.realpath(cur.parent))
        try:
            in_root = os.path.normcase(
                os.path.commonpath([str(self._root), str(resolved_parent)])
            ) == os.path.normcase(str(self._root))
        except ValueError as exc:
            raise InvalidObjectKeyError("Object key resolved outside configured storage root.") from exc
        if not in_root:
            raise InvalidObjectKeyError("Object key resolved outside configured storage root.")
        return cur

    def _ensure_parent_dirs(self, target_dir: pathlib.Path) -> None:
        rel_parts = target_dir.relative_to(self._root).parts
        cur = self._root
        for part in rel_parts:
            cur = cur / part
            self._assert_no_symlink_segment(cur)
            if cur.exists() and not cur.is_dir():
                raise StorageIOError("Invalid non-directory component encountered in storage tree.")
            if not cur.exists():
                cur.mkdir(mode=0o700, exist_ok=True)
                if os.name == "posix":
                    os.chmod(cur, 0o700)

    @contextmanager
    def _open_parent_dir_fd(self, dir_segments: tuple[str, ...], *, create_missing: bool = False) -> Iterator[int | None]:
        """On POSIX, pin each directory hop with O_DIRECTORY | O_NOFOLLOW to prevent TOCTOU swaps."""
        if not _USE_DIR_FD:
            yield None
            return

        dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        try:
            cur_fd = os.open(self._root, dir_flags)
        except OSError as exc:
            raise StorageConfigurationError("Unable to open configured storage root safely.") from exc

        try:
            st_root = os.fstat(cur_fd)
            if self._root_dev_ino[1] and (st_root.st_dev, st_root.st_ino) != self._root_dev_ino:
                raise StorageConfigurationError("Storage root identity changed unexpectedly.")

            for seg in dir_segments:
                if create_missing:
                    try:
                        os.mkdir(seg, 0o700, dir_fd=cur_fd)
                    except FileExistsError:
                        pass
                try:
                    next_fd = os.open(seg, dir_flags, dir_fd=cur_fd)
                except FileNotFoundError:
                    raise
                except OSError as exc:
                    raise InvalidObjectKeyError(
                        "Invalid or symbolic-link directory encountered in object storage path."
                    ) from exc
                os.close(cur_fd)
                cur_fd = next_fd
                if create_missing:
                    os.fchmod(cur_fd, 0o700)

            yield cur_fd
        finally:
            try:
                os.close(cur_fd)
            except OSError:
                pass

    def _atomic_link_no_overwrite(self, *, parent_fd: int | None, tmp_name: str, dest_name: str, tmp_path: pathlib.Path, dest: pathlib.Path, object_key: str) -> None:
        """Atomically publish tmp file to destination without overwriting an existing object.

        - POSIX: Uses kernel-atomic `os.link` + `unlink` (inside `parent_fd`); never falls back to
          `os.rename`/`os.replace` because both overwrite existing targets on POSIX.
        - Windows (`nt`): Uses `os.link`; if hardlinks are disallowed by sandbox/FS policy (`OSError`),
          uses `os.rename` (Win32 `MoveFileExW(..., 0)` without `MOVEFILE_REPLACE_EXISTING`), which
          is kernel-atomic and fails with `FileExistsError` if `dest` already exists. Never calls
          `os.replace`.
        """
        if parent_fd is not None or os.name == "posix":
            try:
                if parent_fd is not None:
                    kwargs: dict[str, object] = {"src_dir_fd": parent_fd, "dst_dir_fd": parent_fd}
                    if os.link in os.supports_follow_symlinks:
                        kwargs["follow_symlinks"] = False
                    os.link(tmp_name, dest_name, **kwargs)  # type: ignore[arg-type]
                    os.unlink(tmp_name, dir_fd=parent_fd)
                else:
                    os.link(tmp_path, dest)
                    tmp_path.unlink(missing_ok=True)
                return
            except FileExistsError as exc:
                raise ObjectAlreadyExistsError(f"Object already exists for key '{object_key}'.") from exc
            except OSError as exc:
                logger.error("Atomic no-overwrite link rejected for key '%s': %s", object_key, type(exc).__name__)
                raise StorageIOError(
                    "Filesystem cannot guarantee atomic no-overwrite persistence for object storage."
                ) from exc

        # Windows ('nt') path: try hard link first, then non-replacing Win32 MoveFileExW(0) via os.rename
        try:
            os.link(tmp_path, dest)
            tmp_path.unlink(missing_ok=True)
            return
        except FileExistsError as exc:
            raise ObjectAlreadyExistsError(f"Object already exists for key '{object_key}'.") from exc
        except OSError:
            pass

        try:
            # On Windows, os.rename() calls MoveFileExW without MOVEFILE_REPLACE_EXISTING
            os.rename(tmp_path, dest)
            return
        except FileExistsError as exc:
            raise ObjectAlreadyExistsError(f"Object already exists for key '{object_key}'.") from exc
        except OSError as exc:
            logger.error("Atomic no-overwrite publish rejected for key '%s': %s", object_key, type(exc).__name__)
            raise StorageIOError(
                "Filesystem cannot guarantee atomic no-overwrite persistence for object storage."
            ) from exc

    def put_object(
        self,
        object_key: str,
        data: BinaryIO | Iterable[bytes],
        *,
        content_type: str = "application/pdf",
        expected_sha256: str | None = None,
        chunk_size: int | None = None,
    ) -> StoredObjectMetadata:
        eff_chunk_size = chunk_size if chunk_size is not None else self._default_chunk_size
        expected_norm = normalize_sha256(expected_sha256)
        segments = validate_object_key(object_key)
        dest = self._resolve_safe_path(object_key)

        if dest.exists() or dest.is_symlink():
            raise ObjectAlreadyExistsError(f"Object already exists for key '{object_key}'.")

        if not _USE_DIR_FD:
            self._ensure_parent_dirs(dest.parent)

        tmp_name = f".tmp.{os.getpid()}.{uuid.uuid4().hex}"
        tmp_path = dest.parent / tmp_name
        leaf_name = segments[-1]
        hasher = hashlib.sha256()
        total_bytes = 0
        committed = False

        with self._open_parent_dir_fd(segments[:-1], create_missing=True) as parent_fd:
            try:
                open_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
                if parent_fd is not None:
                    # Reject pre-existing destination inside the pinned parent inode before streaming
                    try:
                        os.lstat(leaf_name, dir_fd=parent_fd)
                        raise ObjectAlreadyExistsError(f"Object already exists for key '{object_key}'.")
                    except FileNotFoundError:
                        pass
                    fd = os.open(tmp_name, open_flags, 0o600, dir_fd=parent_fd)
                else:
                    fd = os.open(tmp_path, open_flags, 0o600)

                with os.fdopen(fd, "wb") as handle:
                    for chunk in _iter_data_chunks(data, eff_chunk_size):
                        handle.write(chunk)
                        hasher.update(chunk)
                        total_bytes += len(chunk)
                    handle.flush()
                    os.fsync(handle.fileno())

                actual_sha256 = hasher.hexdigest()
                if expected_norm is not None and actual_sha256 != expected_norm:
                    raise StorageIntegrityError("Uploaded stream SHA-256 did not match expected checksum.")

                if parent_fd is None:
                    self._assert_no_symlink_segment(dest)
                else:
                    try:
                        st_leaf = os.lstat(leaf_name, dir_fd=parent_fd)
                        if stat.S_ISLNK(st_leaf.st_mode):
                            raise InvalidObjectKeyError("Symbolic links are forbidden inside object storage hierarchy.")
                        raise ObjectAlreadyExistsError(f"Object already exists for key '{object_key}'.")
                    except FileNotFoundError:
                        pass

                self._atomic_link_no_overwrite(
                    parent_fd=parent_fd,
                    tmp_name=tmp_name,
                    dest_name=leaf_name,
                    tmp_path=tmp_path,
                    dest=dest,
                    object_key=object_key,
                )
                committed = True

                if os.name == "posix" and parent_fd is not None:
                    try:
                        ro_fd = os.open(leaf_name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=parent_fd)
                        try:
                            os.fchmod(ro_fd, 0o600)
                        finally:
                            os.close(ro_fd)
                    except OSError:
                        pass

                return StoredObjectMetadata(
                    backend=self.backend_name,
                    object_key=object_key,
                    sha256=actual_sha256,
                    byte_size=total_bytes,
                    content_type=content_type,
                    created_at=datetime.now(timezone.utc),
                )
            except (StorageError, ValueError):
                raise
            except OSError as exc:
                logger.error("Local storage write failed for key '%s': %s", object_key, type(exc).__name__)
                raise StorageIOError("Failed to persist object to local storage.") from exc
            finally:
                if not committed:
                    try:
                        if parent_fd is not None:
                            os.unlink(tmp_name, dir_fd=parent_fd)
                        else:
                            tmp_path.unlink(missing_ok=True)
                    except OSError:
                        pass

    def open_object(
        self,
        object_key: str,
        *,
        expected_sha256: str | None = None,
        chunk_size: int | None = None,
    ) -> Iterator[bytes]:
        eff_chunk_size = chunk_size if chunk_size is not None else self._default_chunk_size
        if eff_chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        expected_norm = normalize_sha256(expected_sha256)
        segments = validate_object_key(object_key)
        target = self._resolve_safe_path(object_key)

        if target.is_dir():
            raise InvalidObjectKeyError("Target object key refers to a directory.")

        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        try:
            if _USE_DIR_FD:
                with self._open_parent_dir_fd(segments[:-1], create_missing=False) as parent_fd:
                    fd = os.open(segments[-1], flags, dir_fd=parent_fd)
            else:
                fd = os.open(target, flags)
        except FileNotFoundError as exc:
            raise ObjectNotFoundError(f"Object not found for key '{object_key}'.") from exc
        except InvalidObjectKeyError:
            raise
        except OSError as exc:
            if target.is_symlink():
                raise InvalidObjectKeyError("Symbolic links are forbidden inside object storage hierarchy.") from exc
            raise StorageIOError("Unable to open stored object.") from exc

        handle = os.fdopen(fd, "rb")

        def _stream() -> Iterator[bytes]:
            hasher = hashlib.sha256()
            try:
                while True:
                    chunk = handle.read(eff_chunk_size)
                    if not chunk:
                        break
                    hasher.update(chunk)
                    yield chunk
                if expected_norm is not None and hasher.hexdigest() != expected_norm:
                    raise StorageIntegrityError("Stored object checksum verification failed during read.")
            finally:
                handle.close()

        return _stream()

    def delete_object(self, object_key: str) -> bool:
        segments = validate_object_key(object_key)
        target = self._resolve_safe_path(object_key)
        self._assert_no_symlink_segment(target)

        if _USE_DIR_FD:
            try:
                with self._open_parent_dir_fd(segments[:-1], create_missing=False) as parent_fd:
                    leaf = segments[-1]
                    try:
                        st = os.lstat(leaf, dir_fd=parent_fd)
                    except FileNotFoundError:
                        return False
                    if stat.S_ISLNK(st.st_mode):
                        raise InvalidObjectKeyError("Symbolic links are forbidden inside object storage hierarchy.")
                    if stat.S_ISDIR(st.st_mode):
                        raise InvalidObjectKeyError("Refusing to delete a directory target.")
                    os.unlink(leaf, dir_fd=parent_fd)
                    return True
            except FileNotFoundError:
                return False
            except InvalidObjectKeyError:
                raise
            except OSError as exc:
                logger.error("Local storage delete failed for key '%s': %s", object_key, type(exc).__name__)
                raise StorageIOError("Unable to delete stored object.") from exc

        if not target.exists():
            return False
        if target.is_dir():
            raise InvalidObjectKeyError("Refusing to delete a directory target.")
        try:
            target.unlink()
            return True
        except FileNotFoundError:
            return False
        except OSError as exc:
            logger.error("Local storage delete failed for key '%s': %s", object_key, type(exc).__name__)
            raise StorageIOError("Unable to delete stored object.") from exc

    def object_exists(self, object_key: str) -> bool:
        segments = validate_object_key(object_key)
        target = self._resolve_safe_path(object_key)
        if _USE_DIR_FD:
            try:
                with self._open_parent_dir_fd(segments[:-1], create_missing=False) as parent_fd:
                    st = os.lstat(segments[-1], dir_fd=parent_fd)
                    return stat.S_ISREG(st.st_mode)
            except FileNotFoundError:
                return False
        return target.is_file() and not target.is_symlink()

    def get_object_metadata(self, object_key: str) -> StoredObjectMetadata:
        segments = validate_object_key(object_key)
        target = self._resolve_safe_path(object_key)
        if not self.object_exists(object_key):
            if target.exists() and target.is_dir():
                raise InvalidObjectKeyError("Target object key refers to a directory.")
            raise ObjectNotFoundError(f"Object not found for key '{object_key}'.")

        hasher = hashlib.sha256()
        total_bytes = 0
        for chunk in self.open_object(object_key):
            hasher.update(chunk)
            total_bytes += len(chunk)

        if _USE_DIR_FD:
            with self._open_parent_dir_fd(segments[:-1], create_missing=False) as parent_fd:
                stat_res = os.lstat(segments[-1], dir_fd=parent_fd)
        else:
            stat_res = os.lstat(target)

        created_dt = datetime.fromtimestamp(stat_res.st_mtime, tz=timezone.utc)
        return StoredObjectMetadata(
            backend=self.backend_name,
            object_key=object_key,
            sha256=hasher.hexdigest(),
            byte_size=total_bytes,
            content_type="application/pdf" if object_key.endswith(".pdf") else "application/octet-stream",
            created_at=created_dt,
        )
