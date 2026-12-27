"""Phase 2A.1 tests: Pluggable ObjectStorageBackend, LocalFilesystemStorage hardening, & RuntimeConfig."""

from __future__ import annotations

import errno
import hashlib
import io
import os
import pathlib
import stat
import sys
import threading
import tracemalloc
from concurrent.futures import ThreadPoolExecutor

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from vaidh.config.runtime import RuntimeConfig
from vaidh.storage import (
    InvalidObjectKeyError,
    LocalFilesystemStorage,
    ObjectAlreadyExistsError,
    ObjectNotFoundError,
    StorageConfigurationError,
    StorageIOError,
    StorageIntegrityError,
    create_storage_backend,
    generate_object_key,
    validate_object_key,
)


def _sample_key(suffix: str = "blob.pdf") -> str:
    return f"orgs/org-1/matters/mat-1/documents/doc-1/versions/v1/{suffix}"


def _create_dir_link(link_path: pathlib.Path, target_dir: pathlib.Path) -> bool:
    """Create a real directory symlink or NTFS junction; returns False if OS denies privilege."""
    try:
        os.symlink(target_dir, link_path, target_is_directory=True)
        return True
    except OSError:
        if os.name == "nt":
            try:
                import _winapi

                _winapi.CreateJunction(str(target_dir), str(link_path))
                return True
            except OSError:
                return False
        return False


def test_01_write_and_read_roundtrip(tmp_path: pathlib.Path) -> None:
    storage = LocalFilesystemStorage(tmp_path / "vault_root")
    key = generate_object_key(
        organization_id="org-alpha",
        matter_id="mat-99",
        document_id="doc-01",
        version_id="v1",
        extension="pdf",
    )
    payload = b"%PDF-1.7\nSynthetic private contract clause 74 content.\n%%EOF\n"

    meta = storage.put_object(key, io.BytesIO(payload), content_type="application/pdf")
    assert meta.backend == "local"
    assert meta.object_key == key
    assert not hasattr(meta, "path")
    assert storage.object_exists(key) is True

    chunks = list(storage.open_object(key, chunk_size=16))
    assert len(chunks) > 1
    assert b"".join(chunks) == payload
    assert storage.read_object(key) == payload


def test_02_sha256_and_byte_size_correctness(tmp_path: pathlib.Path) -> None:
    storage = LocalFilesystemStorage(tmp_path / "vault_root")
    payload = b"%PDF-1.5\nLiquidated damages INR 5,00,000 exact bytes check.\n" * 17
    expected_sha = hashlib.sha256(payload).hexdigest()
    key = _sample_key("checksum_ok.pdf")

    meta = storage.put_object(key, io.BytesIO(payload), expected_sha256=expected_sha.upper())
    assert meta.sha256 == expected_sha
    assert meta.byte_size == len(payload)
    assert storage.get_object_metadata(key).sha256 == expected_sha
    assert storage.get_object_metadata(key).byte_size == len(payload)

    # Mismatched caller-provided checksum must reject write and clean up
    bad_key = _sample_key("checksum_bad.pdf")
    with pytest.raises(StorageIntegrityError):
        storage.put_object(bad_key, io.BytesIO(payload), expected_sha256="0" * 64)
    assert storage.object_exists(bad_key) is False


def test_03_atomic_write_not_visible_mid_stream(tmp_path: pathlib.Path) -> None:
    storage = LocalFilesystemStorage(tmp_path / "vault_root")
    key = _sample_key("atomic.pdf")

    def _chunk_gen():
        yield b"%PDF-1.4\npart1-"
        assert storage.object_exists(key) is False
        yield b"part2-end\n%%EOF"
        assert storage.object_exists(key) is False

    meta = storage.put_object(key, _chunk_gen())
    assert storage.object_exists(key) is True
    assert storage.read_object(key, expected_sha256=meta.sha256) == b"%PDF-1.4\npart1-part2-end\n%%EOF"


def test_04_duplicate_object_key_rejected_without_overwrite(tmp_path: pathlib.Path) -> None:
    storage = LocalFilesystemStorage(tmp_path / "vault_root")
    key = _sample_key("immutable.pdf")
    orig = b"%PDF-1.7\nOriginal immutable version bytes.\n"
    new = b"%PDF-1.7\nAttempted silent overwrite bytes.\n"

    meta = storage.put_object(key, io.BytesIO(orig))
    with pytest.raises(ObjectAlreadyExistsError):
        storage.put_object(key, io.BytesIO(new))

    assert storage.read_object(key, expected_sha256=meta.sha256) == orig


def test_05_missing_object_handling(tmp_path: pathlib.Path) -> None:
    storage = LocalFilesystemStorage(tmp_path / "vault_root")
    missing_key = _sample_key("does_not_exist.pdf")

    assert storage.object_exists(missing_key) is False
    assert storage.delete_object(missing_key) is False
    with pytest.raises(ObjectNotFoundError):
        storage.open_object(missing_key)
    with pytest.raises(ObjectNotFoundError):
        storage.read_object(missing_key)
    with pytest.raises(ObjectNotFoundError):
        storage.get_object_metadata(missing_key)


def test_06_safe_deletion(tmp_path: pathlib.Path) -> None:
    root = tmp_path / "vault_root"
    storage = LocalFilesystemStorage(root)
    k1 = _sample_key("obj1.pdf")
    k2 = _sample_key("obj2.pdf")

    storage.put_object(k1, io.BytesIO(b"one"))
    storage.put_object(k2, io.BytesIO(b"two"))

    assert storage.delete_object(k1) is True
    assert storage.object_exists(k1) is False
    assert storage.delete_object(k1) is False
    assert storage.object_exists(k2) is True
    assert storage.read_object(k2) == b"two"
    assert root.exists()


def test_07_path_traversal_rejection(tmp_path: pathlib.Path) -> None:
    storage = LocalFilesystemStorage(tmp_path / "vault_root")
    bad_keys = [
        "../outside.pdf",
        "../../etc/passwd",
        "orgs/org-1/matters/mat-1/documents/doc-1/versions/v1/../../escape.pdf",
        "orgs/org-1/matters/../mat-2/documents/doc-1/versions/v1/a.pdf",
        "orgs/org-1/matters/mat-1/documents/doc-1/versions/v1/a..b.pdf",
        "orgs/org-1/matters/mat-1/documents/doc-1/versions/v1/.",
        "orgs/org-1/matters/mat-1/documents/doc-1/versions/v1/..",
    ]
    for bad in bad_keys:
        with pytest.raises(InvalidObjectKeyError):
            validate_object_key(bad)
        with pytest.raises(InvalidObjectKeyError):
            storage.put_object(bad, io.BytesIO(b"evil"))
        with pytest.raises(InvalidObjectKeyError):
            storage.open_object(bad)
        with pytest.raises(InvalidObjectKeyError):
            storage.delete_object(bad)
        with pytest.raises(InvalidObjectKeyError):
            storage.object_exists(bad)


def test_08_absolute_path_and_scheme_rejection(tmp_path: pathlib.Path) -> None:
    storage = LocalFilesystemStorage(tmp_path / "vault_root")
    abs_target = (tmp_path / "outside_secret.pdf").as_posix()
    bad_keys = [
        "/etc/passwd",
        abs_target,
        "C:\\Windows\\win.ini",
        "C:/Windows/win.ini",
        "\\\\server\\share\\file.pdf",
        "file:///etc/passwd",
        "s3://bucket/key.pdf",
        "vault://org/matter/doc.pdf",
        "orgs/org-1/matters/mat-1/documents/doc-1/versions/v1/has\x00null.pdf",
    ]
    for bad in bad_keys:
        with pytest.raises(InvalidObjectKeyError):
            storage.put_object(bad, io.BytesIO(b"evil"))
        with pytest.raises(InvalidObjectKeyError):
            storage.open_object(bad)
        with pytest.raises(InvalidObjectKeyError):
            storage.delete_object(bad)


def test_09_symlink_and_junction_escape_rejected(tmp_path: pathlib.Path, monkeypatch) -> None:
    root = tmp_path / "vault_root"
    outside = tmp_path / "outside_host_dir"
    outside.mkdir(parents=True)
    secret_file = outside / "secret.pdf"
    secret_file.write_bytes(b"SECRET_OUTSIDE_DATA")

    storage = LocalFilesystemStorage(root)
    parent = root / "orgs" / "org-1" / "matters" / "mat-1" / "documents" / "doc-1" / "versions"
    parent.mkdir(parents=True)
    escaped_ver_dir = parent / "v_escaped"
    linked_root = tmp_path / "linked_root"

    created_real_link = _create_dir_link(escaped_ver_dir, outside)
    if created_real_link:
        _create_dir_link(linked_root, outside)
    else:
        # Unprivileged Windows sandbox blocks creating OS symlinks/junctions; test actual guard branches directly
        escaped_ver_dir.mkdir(parents=True, exist_ok=True)
        linked_root.mkdir(parents=True, exist_ok=True)
        orig_is_symlink = pathlib.Path.is_symlink
        orig_realpath = os.path.realpath

        def _fake_is_symlink(self_path: pathlib.Path) -> bool:
            if os.path.normcase(str(self_path)) in {
                os.path.normcase(str(escaped_ver_dir)),
                os.path.normcase(str(linked_root)),
            }:
                return True
            return orig_is_symlink(self_path)

        def _fake_realpath(p) -> str:
            if os.path.normcase(str(p)) == os.path.normcase(str(escaped_ver_dir)):
                return str(outside)
            return orig_realpath(p)

        monkeypatch.setattr(pathlib.Path, "is_symlink", _fake_is_symlink)
        monkeypatch.setattr(os.path, "realpath", _fake_realpath)

    escape_key = "orgs/org-1/matters/mat-1/documents/doc-1/versions/v_escaped/secret.pdf"
    with pytest.raises(InvalidObjectKeyError):
        storage.open_object(escape_key)
    with pytest.raises(InvalidObjectKeyError):
        storage.put_object(
            "orgs/org-1/matters/mat-1/documents/doc-1/versions/v_escaped/new.pdf",
            io.BytesIO(b"should_not_write_outside"),
        )
    with pytest.raises(InvalidObjectKeyError):
        storage.delete_object(escape_key)
    assert secret_file.exists() and secret_file.read_bytes() == b"SECRET_OUTSIDE_DATA"

    # Storage root itself cannot be a symlink/junction
    with pytest.raises(StorageConfigurationError):
        LocalFilesystemStorage(linked_root)


def test_10_interrupted_write_cleans_up_temp_files(tmp_path: pathlib.Path) -> None:
    root = tmp_path / "vault_root"
    storage = LocalFilesystemStorage(root)
    key = _sample_key("interrupted.pdf")

    def _failing_stream():
        yield b"%PDF-1.7\nchunk-1"
        yield b"chunk-2"
        raise RuntimeError("Simulated mid-upload network drop")

    with pytest.raises(RuntimeError, match="Simulated"):
        storage.put_object(key, _failing_stream())

    assert storage.object_exists(key) is False
    leftovers = [p for p in root.rglob("*") if p.is_file()]
    assert leftovers == []


def test_11_tampered_file_checksum_detection(tmp_path: pathlib.Path) -> None:
    root = tmp_path / "vault_root"
    storage = LocalFilesystemStorage(root)
    key = _sample_key("integrity.pdf")
    orig = b"%PDF-1.7\nOriginal unmodified legal evidence.\n"
    meta = storage.put_object(key, io.BytesIO(orig))

    # Simulate silent disk tampering outside storage abstraction
    disk_file = root / key
    assert disk_file.exists()
    disk_file.write_bytes(b"%PDF-1.7\nTampered legal evidence amount!!\n")

    with pytest.raises(StorageIntegrityError):
        storage.read_object(key, expected_sha256=meta.sha256)
    with pytest.raises(StorageIntegrityError):
        storage.verify_object(key, meta.sha256)
    assert storage.get_object_metadata(key).sha256 != meta.sha256


def test_12_large_streamed_input_bounded_memory(tmp_path: pathlib.Path) -> None:
    storage = LocalFilesystemStorage(tmp_path / "vault_root", default_chunk_size=65536)
    key = _sample_key("large_10mib.pdf")
    block = b"A" * 65536
    block_count = 160  # 10 MiB total

    expected_hasher = hashlib.sha256()
    for _ in range(block_count):
        expected_hasher.update(block)
    expected_sha = expected_hasher.hexdigest()

    def _large_gen():
        for _ in range(block_count):
            yield block

    tracemalloc.start()
    try:
        meta = storage.put_object(key, _large_gen())
        _, write_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert meta.byte_size == len(block) * block_count
    assert meta.sha256 == expected_sha
    # Streaming write must stay well below total 10 MiB object size
    assert write_peak < 2 * 1024 * 1024

    tracemalloc.start()
    try:
        read_bytes = 0
        for chunk in storage.open_object(key, expected_sha256=expected_sha, chunk_size=65536):
            read_bytes += len(chunk)
        _, read_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert read_bytes == meta.byte_size
    assert read_peak < 2 * 1024 * 1024


def test_13_concurrent_writes_with_opaque_keys(tmp_path: pathlib.Path) -> None:
    storage = LocalFilesystemStorage(tmp_path / "vault_root")

    def _worker(idx: int) -> tuple[str, str, bytes]:
        # User filename is intentionally malicious/irrelevant; generated key ignores it
        key = generate_object_key(
            organization_id="org-concurrent",
            matter_id=f"mat-{idx % 3}",
            document_id=f"doc-{idx}",
            version_id="v1",
            extension="pdf",
        )
        assert "evil" not in key
        data = f"%PDF-1.7\nConcurrent document #{idx}\n".encode("utf-8")
        meta = storage.put_object(key, io.BytesIO(data))
        return key, meta.sha256, data

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(16)))

    keys = [r[0] for r in results]
    assert len(set(keys)) == 16
    for key, sha, expected_bytes in results:
        assert storage.read_object(key, expected_sha256=sha) == expected_bytes


def test_14_runtime_config_and_storage_factory_validation(tmp_path: pathlib.Path, monkeypatch) -> None:
    with monkeypatch.context() as mp:
        mp.setenv("VAIDH_ENV", "development")
        mp.setenv("VAIDH_STORAGE_BACKEND", "local")
        mp.setenv("VAIDH_STORAGE_ROOT", "custom_private_docs")
        rt = RuntimeConfig.from_env(tmp_path)
        assert rt.storage_backend == "local"
        assert rt.storage_root == (tmp_path / "custom_private_docs").resolve()
        # storage_root must never appear in repr(RuntimeConfig)
        assert "custom_private_docs" not in repr(rt)

        backend = create_storage_backend(rt)
        assert isinstance(backend, LocalFilesystemStorage)
        assert backend.backend_name == "local"

    with monkeypatch.context() as mp:
        mp.setenv("VAIDH_STORAGE_BACKEND", "ftp_invalid")
        with pytest.raises(RuntimeError, match="VAIDH_STORAGE_BACKEND"):
            RuntimeConfig.from_env(tmp_path)

    with monkeypatch.context() as mp:
        mp.setenv("VAIDH_STORAGE_BACKEND", "local")
        mp.setenv("VAIDH_STORAGE_ROOT", "   ")
        with pytest.raises(RuntimeError, match="VAIDH_STORAGE_ROOT"):
            RuntimeConfig.from_env(tmp_path)

    with monkeypatch.context() as mp:
        mp.setenv("VAIDH_STORAGE_BACKEND", "s3")
        rt_s3 = RuntimeConfig.from_env(tmp_path)
        with pytest.raises(StorageConfigurationError, match="S3/MinIO"):
            create_storage_backend(rt_s3)


def test_15_unsupported_hardlinks_fails_safely_no_overwrite(tmp_path: pathlib.Path, monkeypatch) -> None:
    root = tmp_path / "vault_root"
    storage = LocalFilesystemStorage(root)

    # Assert os.replace is never called as an unsafe overwrite fallback
    def _forbid_replace(*_args, **_kwargs):
        raise AssertionError("Unsafe os.replace fallback must never be called by put_object.")

    monkeypatch.setattr(os, "replace", _forbid_replace)

    key_existing = _sample_key("preexisting.pdf")
    orig_bytes = b"%PDF-1.7\nOriginal existing object bytes that must survive.\n"
    orig_meta = storage.put_object(key_existing, io.BytesIO(orig_bytes))

    def _always_eperm(*_args, **_kwargs):
        raise OSError(errno.EPERM, "Hard links not permitted on this filesystem")

    monkeypatch.setattr(os, "link", _always_eperm)

    # 1. Existing object remains protected and untouched when hard links fail with EPERM
    with pytest.raises(ObjectAlreadyExistsError):
        storage.put_object(key_existing, io.BytesIO(b"%PDF-1.7\nAttacker overwrite!\n"))
    assert storage.read_object(key_existing, expected_sha256=orig_meta.sha256) == orig_bytes

    # 2. Mid-stream concurrent write race while hardlinks fail with EPERM must never overwrite winner
    key_race = _sample_key("race_eperm.pdf")
    race_bytes = b"%PDF-1.7\nConcurrent winner bytes created mid-stream.\n"

    def _racy_gen():
        yield b"%PDF-1.7\nsecond-writer-part"
        dest_file = root / key_race
        dest_file.parent.mkdir(parents=True, exist_ok=True)
        dest_file.write_bytes(race_bytes)

    with pytest.raises((ObjectAlreadyExistsError, StorageIOError)):
        storage.put_object(key_race, _racy_gen())
    assert (root / key_race).read_bytes() == race_bytes

    # 3. When filesystem cannot provide ANY safe atomic no-overwrite primitive (POSIX EPERM, or both
    # link + non-replacing rename unavailable on Windows), put_object fails safely with StorageIOError.
    if os.name == "nt":
        monkeypatch.setattr(os, "rename", _always_eperm)
    key_new = _sample_key("no_atomic_commit.pdf")
    with pytest.raises(StorageIOError, match="atomic no-overwrite"):
        storage.put_object(key_new, io.BytesIO(b"%PDF-1.7\nShould fail cleanly.\n"))
    assert storage.object_exists(key_new) is False
    assert [p for p in root.rglob(".tmp.*")] == []


def test_16_concurrent_same_key_write_exactly_one_wins(tmp_path: pathlib.Path) -> None:
    root = tmp_path / "vault_root"
    storage = LocalFilesystemStorage(root)
    same_key = _sample_key("same_key_race.pdf")
    workers = 8
    barrier = threading.Barrier(workers)

    def _racer(idx: int) -> tuple[str, object]:
        payload = f"%PDF-1.7\nConcurrent writer #{idx} payload.\n".encode("utf-8")
        barrier.wait(timeout=10)
        try:
            meta = storage.put_object(same_key, io.BytesIO(payload))
            return ("ok", (meta, payload))
        except ObjectAlreadyExistsError as exc:
            return ("conflict", exc)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        outcomes = list(pool.map(_racer, range(workers)))

    wins = [val for kind, val in outcomes if kind == "ok"]
    conflicts = [val for kind, val in outcomes if kind == "conflict"]
    assert len(wins) == 1
    assert len(conflicts) == workers - 1

    winner_meta, winner_payload = wins[0]  # type: ignore[misc]
    assert storage.read_object(same_key, expected_sha256=winner_meta.sha256) == winner_payload
    assert [p for p in root.rglob(".tmp.*")] == []


def test_17_posix_permissions_symlinks_and_dir_fd_behavior(tmp_path: pathlib.Path) -> None:
    root = tmp_path / "vault_root"
    storage = LocalFilesystemStorage(root)
    key = generate_object_key(
        organization_id="org-posix",
        matter_id="mat-1",
        document_id="doc-1",
        version_id="v1",
        extension="pdf",
    )
    payload = b"%PDF-1.7\nPOSIX dir_fd and restrictive permission check.\n"
    meta = storage.put_object(key, io.BytesIO(payload))
    assert storage.read_object(key, expected_sha256=meta.sha256) == payload

    if os.name == "posix":
        # Verify restrictive permissions on root, nested dir, and leaf file
        assert stat.S_IMODE(os.lstat(root).st_mode) == 0o700
        leaf_path = root / key
        assert stat.S_IMODE(os.lstat(leaf_path.parent).st_mode) == 0o700
        assert stat.S_IMODE(os.lstat(leaf_path).st_mode) == 0o600

        # Real POSIX file symlink inside storage tree must be rejected on read/delete/metadata
        outside_file = tmp_path / "outside_target.pdf"
        outside_file.write_bytes(b"OUTSIDE_SECRET")
        symlink_leaf_key = _sample_key("real_symlink.pdf")
        symlink_leaf = root / symlink_leaf_key
        symlink_leaf.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(outside_file, symlink_leaf)

        with pytest.raises(InvalidObjectKeyError):
            storage.open_object(symlink_leaf_key)
        with pytest.raises(InvalidObjectKeyError):
            storage.delete_object(symlink_leaf_key)
        with pytest.raises(InvalidObjectKeyError):
            storage.get_object_metadata(symlink_leaf_key)
        with pytest.raises(InvalidObjectKeyError):
            storage.put_object(symlink_leaf_key, io.BytesIO(b"should_not_follow"))
        assert outside_file.read_bytes() == b"OUTSIDE_SECRET"

        # Real POSIX intermediate directory symlink rejected even for new sibling write
        outside_dir = tmp_path / "outside_dir_posix"
        outside_dir.mkdir()
        dir_link_parent = root / "orgs" / "org-sym" / "matters" / "mat-1" / "documents" / "doc-1" / "versions"
        dir_link_parent.mkdir(parents=True, exist_ok=True)
        os.symlink(outside_dir, dir_link_parent / "v_link")
        escaped_key = "orgs/org-sym/matters/mat-1/documents/doc-1/versions/v_link/secret.pdf"
        with pytest.raises(InvalidObjectKeyError):
            storage.put_object(escaped_key, io.BytesIO(b"blocked"))
        assert list(outside_dir.iterdir()) == []
    else:
        # Windows non-POSIX check: mid-stream destination created via real os.link raises ObjectAlreadyExistsError
        race_key = _sample_key("win_midstream_link.pdf")
        winner_payload = b"%PDF-1.7\nFirst writer wins via real os.link.\n"

        def _midstream_race():
            yield b"%PDF-1.7\nSecond writer slower"
            other_key = _sample_key("win_second_src.pdf")
            if not storage.object_exists(race_key):
                storage.put_object(race_key, io.BytesIO(winner_payload))
                _ = other_key

        with pytest.raises(ObjectAlreadyExistsError):
            storage.put_object(race_key, _midstream_race())
        assert storage.read_object(race_key) == winner_payload
