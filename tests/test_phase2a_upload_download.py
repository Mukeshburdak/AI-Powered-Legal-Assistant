"""Phase 2A.3 tests: streamed PDF validation, persistent upload, verified download, and failure recovery."""

from __future__ import annotations

import hashlib
import io
import logging
import os
import pathlib
import sys
import tempfile
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import BinaryIO

import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.exc import OperationalError
from starlette.datastructures import Headers, UploadFile

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vaidh.api.app import create_app
from vaidh.api.document_service import reconcile_staging_uploads, renew_upload_lease, upload_matter_document
from vaidh.config.runtime import RuntimeConfig
from vaidh.db.models import Document, DocumentVersion, OrganizationMembership, SecurityAuditEvent, User
from vaidh.db.session import create_db_engine, create_session_factory
from vaidh.ingestion.pdf_validator import (
    DEFAULT_MAX_PDF_PAGES,
    DEFAULT_MAX_UPLOAD_BYTES,
    PDFPageLimitError,
    PDFSizeLimitError,
    PDFValidationError,
    build_content_disposition,
    sanitize_upload_filename,
    validate_and_stage_pdf,
)
from vaidh.storage.base import ObjectStorageBackend, StorageError, StoredObjectMetadata, generate_object_key
from vaidh.storage.local import LocalFilesystemStorage


def _build_pdf_bytes(
    *,
    num_pages: int = 1,
    text_prefix: str = "Vaidh synthetic PDF page",
    encrypt_user_pw: str | None = None,
) -> bytes:
    doc = pymupdf.open()
    for idx in range(num_pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"{text_prefix} {idx + 1}")
    save_kwargs: dict = {}
    if encrypt_user_pw is not None:
        save_kwargs = {
            "encryption": pymupdf.PDF_ENCRYPT_AES_256,
            "user_pw": encrypt_user_pw,
            "owner_pw": f"{encrypt_user_pw}-owner",
        }
    data = doc.tobytes(**save_kwargs)
    doc.close()
    return data


def _make_runtime(
    tmp_path: pathlib.Path,
    *,
    max_upload_file_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    max_pdf_pages: int = DEFAULT_MAX_PDF_PAGES,
) -> RuntimeConfig:
    db_file = tmp_path / "phase2a3_test.sqlite3"
    storage_root = tmp_path / "private_docs"
    return RuntimeConfig(
        env="test",
        demo_mode=False,
        database_url=f"sqlite+pysqlite:///{db_file.as_posix()}",
        session_secret="test-only-phase2a3-hmac-secret-key-0123456789abcdef",
        session_ttl_hours=24,
        cookie_secure=False,
        cors_origins=("http://localhost:8501",),
        api_host="127.0.0.1",
        api_port=8000,
        storage_backend="local",
        storage_root=storage_root,
        max_upload_file_bytes=max_upload_file_bytes,
        max_pdf_pages=max_pdf_pages,
    )


def _register_and_auth_headers(client: TestClient, email: str, org_name: str | None = None) -> tuple[dict, dict[str, str]]:
    payload = {
        "email": email,
        "password": "StrongLegalPassword!2026",
        "full_name": email.split("@", 1)[0].title(),
    }
    if org_name is not None:
        payload["organization_name"] = org_name
    resp = client.post("/api/v1/auth/register", json=payload)
    assert resp.status_code == 201, resp.text
    body = resp.json()
    return body, {"Authorization": f"Bearer {body['access_token']}"}


def _create_matter(client: TestClient, headers: dict[str, str], org_id: str, code: str) -> dict:
    resp = client.post(
        "/api/v1/matters",
        json={"organization_id": org_id, "matter_code": code, "title": f"Matter {code}"},
        headers=headers,
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


class _CountingOverflowStream(io.RawIOBase):
    """Stream yielding valid PDF header followed by filler beyond max_bytes, counting read bytes."""

    def __init__(self, total_size: int) -> None:
        self._remaining = total_size
        self._sent_header = False
        self.bytes_read = 0

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if self._remaining <= 0:
            return b""
        take = self._remaining if size is None or size < 0 else min(size, self._remaining)
        if not self._sent_header:
            self._sent_header = True
            header = b"%PDF-1.7\n"
            chunk = header[:take] if take < len(header) else header + (b"0" * (take - len(header)))
        else:
            chunk = b"0" * take
        self._remaining -= len(chunk)
        self.bytes_read += len(chunk)
        return chunk


class _FailingPutStorage(ObjectStorageBackend):
    backend_name = "local"

    def __init__(self, inner: LocalFilesystemStorage) -> None:
        self._inner = inner

    def put_object(self, object_key: str, stream: BinaryIO, *, content_type: str = "application/pdf", expected_sha256: str | None = None) -> StoredObjectMetadata:
        raise StorageError("Simulated backend write failure.")

    def open_object(self, object_key: str, *, expected_sha256: str | None = None):
        return self._inner.open_object(object_key, expected_sha256=expected_sha256)

    def delete_object(self, object_key: str) -> bool:
        return self._inner.delete_object(object_key)

    def object_exists(self, object_key: str) -> bool:
        return self._inner.object_exists(object_key)

    def verify_object(self, object_key: str, expected_sha256: str) -> StoredObjectMetadata:
        return self._inner.verify_object(object_key, expected_sha256)

    def get_object_metadata(self, object_key: str) -> StoredObjectMetadata:
        return self._inner.get_object_metadata(object_key)


# ---------------------------------------------------------------------------
# PDF Validator Unit Tests
# ---------------------------------------------------------------------------

def test_pdf_validator_accepts_valid_pdf_and_bounds_200_pages() -> None:
    data = _build_pdf_bytes(num_pages=2)
    staged = validate_and_stage_pdf(
        io.BytesIO(data),
        original_filename="pleading.pdf",
        declared_content_type="application/pdf; charset=binary",
    )
    try:
        assert staged.page_count == 2
        assert staged.byte_size == len(data)
        assert staged.sha256 == hashlib.sha256(data).hexdigest()
        assert staged.sanitized_filename == "pleading.pdf"
        assert staged.content_type == "application/pdf"
        assert staged.staging_path.exists()
    finally:
        staged.cleanup()
    assert not staged.staging_path.exists()

    # Exact 200-page PDF accepted at boundary; 201-page PDF rejected
    ok_200 = _build_pdf_bytes(num_pages=DEFAULT_MAX_PDF_PAGES, text_prefix="P")
    staged_200 = validate_and_stage_pdf(
        io.BytesIO(ok_200),
        original_filename="max200.pdf",
        declared_content_type="application/pdf",
        max_pages=DEFAULT_MAX_PDF_PAGES,
    )
    try:
        assert staged_200.page_count == DEFAULT_MAX_PDF_PAGES
    finally:
        staged_200.cleanup()

    over_201 = _build_pdf_bytes(num_pages=DEFAULT_MAX_PDF_PAGES + 1, text_prefix="P")
    with pytest.raises(PDFPageLimitError):
        validate_and_stage_pdf(
            io.BytesIO(over_201),
            original_filename="over201.pdf",
            declared_content_type="application/pdf",
            max_pages=DEFAULT_MAX_PDF_PAGES,
        )


def test_pdf_validator_rejects_bad_mime_ext_garbage_empty_truncated_encrypted() -> None:
    valid_pdf = _build_pdf_bytes(num_pages=1)

    with pytest.raises(PDFValidationError):
        validate_and_stage_pdf(io.BytesIO(valid_pdf), original_filename="doc.pdf", declared_content_type="text/plain")

    with pytest.raises(PDFValidationError):
        validate_and_stage_pdf(io.BytesIO(valid_pdf), original_filename="doc.txt", declared_content_type="application/pdf")

    with pytest.raises(PDFValidationError):
        validate_and_stage_pdf(io.BytesIO(b"\x89PNG\r\n\x1a\nfake image"), original_filename="fake.pdf", declared_content_type="application/pdf")

    with pytest.raises(PDFValidationError):
        validate_and_stage_pdf(io.BytesIO(b""), original_filename="empty.pdf", declared_content_type="application/pdf")

    # Truncated PDF missing %%EOF
    truncated = valid_pdf[: max(20, len(valid_pdf) // 2)]
    assert b"%%EOF" not in truncated[-64:]
    with pytest.raises(PDFValidationError):
        validate_and_stage_pdf(io.BytesIO(truncated), original_filename="trunc.pdf", declared_content_type="application/pdf")

    # Encrypted / password-protected PDF
    encrypted = _build_pdf_bytes(num_pages=1, encrypt_user_pw="secret123")
    with pytest.raises(PDFValidationError, match="Encrypted"):
        validate_and_stage_pdf(io.BytesIO(encrypted), original_filename="locked.pdf", declared_content_type="application/pdf")


def test_pdf_validator_size_limit_aborts_stream_early_and_sanitizes_filenames() -> None:
    # 50 MiB logical stream capped at 256 KiB stops reading near 256 KiB + 1 chunk (not full 50 MiB)
    stream = _CountingOverflowStream(total_size=50 * 1024 * 1024)
    limit = 256 * 1024
    with pytest.raises(PDFSizeLimitError):
        validate_and_stage_pdf(
            stream,
            original_filename="huge.pdf",
            declared_content_type="application/pdf",
            max_bytes=limit,
        )
    assert stream.bytes_read <= limit + 65536

    # Verify default 20 MiB constant & sanitize traversal filenames safely
    assert DEFAULT_MAX_UPLOAD_BYTES == 20 * 1024 * 1024
    assert sanitize_upload_filename("../../etc/../../petition.pdf") == "petition.pdf"
    assert sanitize_upload_filename(r'C:\Windows\System32\bad"name;1.pdf') == "bad_name_1.pdf"
    with pytest.raises(PDFValidationError):
        sanitize_upload_filename("bad\x00.pdf")
    disp = build_content_disposition('my "motion";\r\nfinal.pdf')
    assert "\r" not in disp and "\n" not in disp and disp.startswith('attachment; filename="')


# ---------------------------------------------------------------------------
# Upload & Download API Integration Tests (SQLite + LocalFilesystemStorage)
# ---------------------------------------------------------------------------

def test_upload_and_verified_download_roundtrip_and_persistence(tmp_path: pathlib.Path, caplog) -> None:
    rt = _make_runtime(tmp_path)
    app = create_app(runtime_config=rt)
    pdf_bytes = _build_pdf_bytes(num_pages=2, text_prefix="Client confidential annex")
    expected_sha = hashlib.sha256(pdf_bytes).hexdigest()

    caplog.set_level(logging.INFO)
    with TestClient(app) as client:
        owner, owner_headers = _register_and_auth_headers(client, "owner@firm.example", org_name="Alpha Law")
        org_id = owner["organizations"][0]["id"]
        matter = _create_matter(client, owner_headers, org_id, "MAT-101")
        matter_id = matter["id"]

        # Viewer granted org + matter access to verify viewer cannot upload (403) but CAN download (200)
        viewer, viewer_headers = _register_and_auth_headers(client, "viewer@firm.example")
        with app.state.session_factory() as db:
            db.add(OrganizationMembership(organization_id=org_id, user_id=viewer["user"]["id"], role="member"))
            db.commit()
        grant_resp = client.post(
            f"/api/v1/matters/{matter_id}/members",
            json={"email": viewer["user"]["email"], "role": "viewer"},
            headers=owner_headers,
        )
        assert grant_resp.status_code == 201, grant_resp.text

        denied_viewer_upload = client.post(
            f"/api/v1/matters/{matter_id}/documents/upload",
            files={"file": ("viewer.pdf", pdf_bytes, "application/pdf")},
            headers=viewer_headers,
        )
        assert denied_viewer_upload.status_code == 403

        # Upload with traversal filename & attempted spoofed storage_uri / object_key form fields
        up_resp = client.post(
            f"/api/v1/matters/{matter_id}/documents/upload",
            data={
                "title": "Petition Annex",
                "document_key": "petition-annex",
                "document_type": "petition",
                "object_key": "../../outside/spoofed.pdf",
                "storage_uri": "file:///etc/passwd",
            },
            files={"file": ("../../secret/../../motion_draft.pdf", pdf_bytes, "application/pdf")},
            headers=owner_headers,
        )
        assert up_resp.status_code == 201, up_resp.text
        up = up_resp.json()
        assert up["matter_id"] == matter_id
        assert up["organization_id"] == org_id
        assert up["document_key"] == "petition-annex"
        assert up["filename"] == "motion_draft.pdf"
        assert up["mime_type"] == "application/pdf"
        assert up["sha256"] == expected_sha
        assert up["byte_size"] == len(pdf_bytes)
        assert up["page_count"] == 2
        assert up["storage_backend"] == "local"
        assert up["upload_status"] == "stored"
        assert up["processing_status"] == "pending"
        assert up["is_active"] is True
        assert up["uploaded_by_user_id"] == owner["user"]["id"]
        assert "object_key" not in up and "storage_uri" not in up
        assert str(rt.storage_root) not in up_resp.text

        doc_id = up["document_id"]
        ver_id = up["version_id"]

        # Verify DB fields directly
        with app.state.session_factory() as db:
            ver_row = db.scalar(select(DocumentVersion).where(DocumentVersion.id == ver_id))
            doc_row = db.scalar(select(Document).where(Document.id == doc_id))
            assert ver_row is not None and doc_row is not None
            assert doc_row.active_version_id == ver_id
            assert ver_row.object_key is not None
            assert ver_row.object_key.startswith(f"orgs/{org_id}/matters/{matter_id}/documents/{doc_id}/versions/{ver_id}/")
            assert "motion_draft" not in ver_row.object_key
            assert app.state.storage_backend.object_exists(ver_row.object_key)

    # Restart simulation: fresh app pointing at same SQLite DB & storage root still downloads verified PDF
    app_restarted = create_app(runtime_config=rt, auto_migrate=False)
    with TestClient(app_restarted) as client2:
        login = client2.post(
            "/api/v1/auth/login",
            json={"email": "viewer@firm.example", "password": "StrongLegalPassword!2026"},
        )
        assert login.status_code == 200
        v_headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
        dl_resp = client2.get(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{ver_id}/download?object_key=/etc/passwd",
            headers=v_headers,
        )
        assert dl_resp.status_code == 200
        assert dl_resp.content == pdf_bytes
        assert dl_resp.headers["content-type"].startswith("application/pdf")
        assert dl_resp.headers["x-content-type-options"] == "nosniff"
        assert "no-store" in dl_resp.headers["cache-control"]
        assert 'attachment; filename="motion_draft.pdf"' in dl_resp.headers["content-disposition"]
        assert int(dl_resp.headers["content-length"]) == len(pdf_bytes)

    # Ensure no filesystem storage root path was logged
    assert str(rt.storage_root) not in caplog.text


def test_upload_requires_auth_csrf_and_enforces_cross_tenant_isolation(tmp_path: pathlib.Path) -> None:
    rt = _make_runtime(tmp_path)
    app = create_app(runtime_config=rt)
    pdf_bytes = _build_pdf_bytes(num_pages=1)

    with TestClient(app) as client:
        owner_a, headers_a = _register_and_auth_headers(client, "alice@orga.example", org_name="Org A")
        org_a = owner_a["organizations"][0]["id"]
        matter_a = _create_matter(client, headers_a, org_a, "MA-1")

        # 1. Unauthenticated upload & download rejected (401) - clear cookies set by register
        client.cookies.clear()
        assert (
            client.post(
                f"/api/v1/matters/{matter_a['id']}/documents/upload",
                files={"file": ("a.pdf", pdf_bytes, "application/pdf")},
            ).status_code
            == 401
        )
        assert (
            client.get(
                f"/api/v1/matters/{matter_a['id']}/documents/d-fake/versions/v-fake/download"
            ).status_code
            == 401
        )

        # 2. Cookie upload requires valid X-CSRF-Token; valid CSRF succeeds
        login_resp = client.post(
            "/api/v1/auth/login",
            json={"email": "alice@orga.example", "password": "StrongLegalPassword!2026"},
        )
        assert login_resp.status_code == 200
        csrf_val = login_resp.json()["csrf_token"]
        client.cookies.clear()
        client.cookies.set("vaidh_session", login_resp.json()["access_token"])
        client.cookies.set("vaidh_csrf", csrf_val)

        no_csrf = client.post(
            f"/api/v1/matters/{matter_a['id']}/documents/upload",
            files={"file": ("cookie_nocsrf.pdf", pdf_bytes, "application/pdf")},
        )
        assert no_csrf.status_code == 403

        ok_csrf = client.post(
            f"/api/v1/matters/{matter_a['id']}/documents/upload",
            files={"file": ("cookie_ok.pdf", pdf_bytes, "application/pdf")},
            headers={"X-CSRF-Token": csrf_val},
        )
        assert ok_csrf.status_code == 201
        uploaded = ok_csrf.json()
        client.cookies.clear()

        # 3. User B from Org B cannot upload to or download from Matter A, AND failed attempt leaves 0 extra files
        before_files = list(rt.storage_root.rglob("*"))
        _, headers_b = _register_and_auth_headers(client, "bob@orgb.example", org_name="Org B")

        cross_up = client.post(
            f"/api/v1/matters/{matter_a['id']}/documents/upload",
            files={"file": ("intruder.pdf", pdf_bytes, "application/pdf")},
            headers=headers_b,
        )
        assert cross_up.status_code == 403
        assert list(rt.storage_root.rglob("*")) == before_files

        cross_dl = client.get(
            f"/api/v1/matters/{matter_a['id']}/documents/{uploaded['document_id']}/versions/{uploaded['version_id']}/download",
            headers=headers_b,
        )
        assert cross_dl.status_code == 403

        # 4. Authorized Matter A2 cannot download Matter A1's document by guessing doc/version UUIDs -> 404
        matter_a2 = _create_matter(client, headers_a, org_a, "MA-2")
        wrong_matter_dl = client.get(
            f"/api/v1/matters/{matter_a2['id']}/documents/{uploaded['document_id']}/versions/{uploaded['version_id']}/download",
            headers=headers_a,
        )
        assert wrong_matter_dl.status_code == 404


def test_upload_oversized_and_malformed_requests_return_clean_errors_with_no_orphans(tmp_path: pathlib.Path) -> None:
    # Tight 4 KiB PDF byte limit to test streaming enforcement beyond Content-Length fast-fail
    rt = _make_runtime(tmp_path, max_upload_file_bytes=4096, max_pdf_pages=2)
    app = create_app(runtime_config=rt)

    with TestClient(app) as client:
        owner, headers = _register_and_auth_headers(client, "limits@firm.example", org_name="Limit Firm")
        org_id = owner["organizations"][0]["id"]
        matter = _create_matter(client, headers, org_id, "ML-1")

        # 1. Middleware Content-Length limit (> max_upload_file_bytes + 524_288) -> 413
        oversized_for_mw = b"%PDF-1.7\n" + (b"A" * 600_000)
        resp_mw = client.post(
            f"/api/v1/matters/{matter['id']}/documents/upload",
            files={"file": ("big_mw.pdf", oversized_for_mw, "application/pdf")},
            headers=headers,
        )
        assert resp_mw.status_code == 413

        # 2. Passes middleware (under max + 512 KiB) but exceeds max_upload_file_bytes (4096) in stream validator -> 413
        over_stream_limit = b"%PDF-1.7\n" + (b"B" * 8000)
        resp_stream = client.post(
            f"/api/v1/matters/{matter['id']}/documents/upload",
            files={"file": ("big_stream.pdf", over_stream_limit, "application/pdf")},
            headers=headers,
        )
        assert resp_stream.status_code == 413

        # 3. Exceeds max_pdf_pages -> 422
        three_page_pdf = _build_pdf_bytes(num_pages=3)
        resp_pages = client.post(
            f"/api/v1/matters/{matter['id']}/documents/upload",
            files={"file": ("three_pages.pdf", three_page_pdf, "application/pdf")},
            headers=headers,
        )
        assert resp_pages.status_code == 422

        # 4. Non-PDF bytes & encrypted PDF -> 422
        assert (
            client.post(
                f"/api/v1/matters/{matter['id']}/documents/upload",
                files={"file": ("bad.pdf", b"not a pdf at all", "application/pdf")},
                headers=headers,
            ).status_code
            == 422
        )
        assert (
            client.post(
                f"/api/v1/matters/{matter['id']}/documents/upload",
                files={"file": ("enc.pdf", _build_pdf_bytes(encrypt_user_pw="pw"), "application/pdf")},
                headers=headers,
            ).status_code
            == 422
        )

    stored_files = [p for p in rt.storage_root.rglob("*") if p.is_file()]
    assert stored_files == []


def test_upload_storage_and_db_failure_recovery_leaves_zero_orphans(tmp_path: pathlib.Path) -> None:
    rt = _make_runtime(tmp_path)
    real_storage = LocalFilesystemStorage(rt.storage_root)
    failing_storage = _FailingPutStorage(real_storage)
    pdf_bytes = _build_pdf_bytes(num_pages=1)

    # Case A: Storage put_object raises StorageError -> staging row marked 'failed', zero blobs, durable audit
    app_fail_storage = create_app(runtime_config=rt, storage_backend=failing_storage)
    with TestClient(app_fail_storage) as client:
        owner, headers = _register_and_auth_headers(client, "rec@firm.example", org_name="Recovery Law")
        org_id = owner["organizations"][0]["id"]
        matter = _create_matter(client, headers, org_id, "MR-1")

        resp = client.post(
            f"/api/v1/matters/{matter['id']}/documents/upload",
            files={"file": ("fail_storage.pdf", pdf_bytes, "application/pdf")},
            headers=headers,
        )
        assert resp.status_code == 500
        assert str(rt.storage_root) not in resp.text

    with app_fail_storage.state.session_factory() as db:
        docs_a = db.scalars(select(Document)).all()
        vers_a = db.scalars(select(DocumentVersion)).all()
        assert len(docs_a) == 1 and docs_a[0].active_version_id is None
        assert len(vers_a) == 1 and vers_a[0].upload_status == "failed" and vers_a[0].is_active is False
        failed_audits = db.scalars(
            select(SecurityAuditEvent).where(SecurityAuditEvent.event_type == "document_upload_failed")
        ).all()
        assert len(failed_audits) == 1

    # Case B: Tx1 commits staging & storage succeeds, then Tx2 final commit raises OperationalError ->
    # compensating delete removes blob AND isolated audit session still persists failure audit & status!
    app_real = create_app(runtime_config=rt, auto_migrate=False)
    orig_session_factory = app_real.state.session_factory

    class _FailSecondCommitSession:
        def __init__(self, inner) -> None:
            self._inner = inner
            self._fail_next_commit = False

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def flush(self, *args, **kwargs):
            if any(
                isinstance(obj, DocumentVersion) and obj.upload_status == "stored"
                for obj in self._inner.dirty
            ):
                self._fail_next_commit = True
            return self._inner.flush(*args, **kwargs)

        def commit(self) -> None:
            if self._fail_next_commit or any(
                isinstance(obj, DocumentVersion) and obj.upload_status == "stored"
                for obj in self._inner.dirty
            ):
                self._fail_next_commit = False
                raise OperationalError("UPDATE", {}, Exception("simulated Tx2 finalize crash"))
            self._inner.commit()

    from vaidh.api.deps import get_db

    with TestClient(app_real) as client:
        login = client.post("/api/v1/auth/login", json={"email": "rec@firm.example", "password": "StrongLegalPassword!2026"})
        assert login.status_code == 200
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

        def _override_db():
            db = orig_session_factory()
            try:
                yield _FailSecondCommitSession(db)
            finally:
                db.close()

        app_real.dependency_overrides[get_db] = _override_db
        resp = client.post(
            f"/api/v1/matters/{matter['id']}/documents/upload",
            files={"file": ("commit_crash.pdf", pdf_bytes, "application/pdf")},
            headers=headers,
        )
        assert resp.status_code == 500
        assert str(rt.storage_root) not in resp.text

    # Zero leftover blobs in storage root; both attempts marked 'failed' with durable audit events
    stored_files = [p for p in rt.storage_root.rglob("*") if p.is_file()]
    assert stored_files == []
    with orig_session_factory() as db:
        vers_b = db.scalars(select(DocumentVersion)).all()
        assert len(vers_b) == 2
        assert all(v.upload_status == "failed" and v.is_active is False for v in vers_b)
        failed_audits = db.scalars(
            select(SecurityAuditEvent).where(SecurityAuditEvent.event_type == "document_upload_failed")
        ).all()
        assert len(failed_audits) == 2


def test_download_detects_missing_tampered_and_non_stored_objects_before_streaming(tmp_path: pathlib.Path) -> None:
    rt = _make_runtime(tmp_path)
    app = create_app(runtime_config=rt)
    pdf_bytes = _build_pdf_bytes(num_pages=1, text_prefix="Original intact content")

    with TestClient(app) as client:
        owner, headers = _register_and_auth_headers(client, "tamper@firm.example", org_name="Integrity Firm")
        org_id = owner["organizations"][0]["id"]
        matter = _create_matter(client, headers, org_id, "MT-1")

        up = client.post(
            f"/api/v1/matters/{matter['id']}/documents/upload",
            files={"file": ("intact.pdf", pdf_bytes, "application/pdf")},
            headers=headers,
        )
        assert up.status_code == 201
        info = up.json()
        doc_id, ver_id = info["document_id"], info["version_id"]

        with app.state.session_factory() as db:
            ver = db.scalar(select(DocumentVersion).where(DocumentVersion.id == ver_id))
            assert ver is not None and ver.object_key is not None
            blob_path = rt.storage_root / ver.object_key

        # 1. Tamper stored bytes preserving exact byte length -> checksum check fails BEFORE streaming
        original_blob = blob_path.read_bytes()
        tampered_blob = b"X" + original_blob[1:]
        assert len(tampered_blob) == len(original_blob)
        os.chmod(blob_path, 0o600)
        blob_path.write_bytes(tampered_blob)

        tamper_dl = client.get(
            f"/api/v1/matters/{matter['id']}/documents/{doc_id}/versions/{ver_id}/download",
            headers=headers,
        )
        assert tamper_dl.status_code == 500
        assert b"%PDF-" not in tamper_dl.content
        assert str(rt.storage_root) not in tamper_dl.text

        # 2. Restore bytes, then test byte_size mismatch in DB metadata
        blob_path.write_bytes(original_blob)
        with app.state.session_factory() as db:
            ver = db.scalar(select(DocumentVersion).where(DocumentVersion.id == ver_id))
            assert ver is not None
            ver.byte_size = len(original_blob) + 10
            db.commit()

        size_mismatch_dl = client.get(
            f"/api/v1/matters/{matter['id']}/documents/{doc_id}/versions/{ver_id}/download",
            headers=headers,
        )
        assert size_mismatch_dl.status_code == 500
        assert b"%PDF-" not in size_mismatch_dl.content

        # 3. Restore byte_size, delete blob from disk -> safe 404
        with app.state.session_factory() as db:
            ver = db.scalar(select(DocumentVersion).where(DocumentVersion.id == ver_id))
            assert ver is not None
            ver.byte_size = len(original_blob)
            db.commit()
        blob_path.unlink()

        missing_dl = client.get(
            f"/api/v1/matters/{matter['id']}/documents/{doc_id}/versions/{ver_id}/download",
            headers=headers,
        )
        assert missing_dl.status_code == 404
        assert str(rt.storage_root) not in missing_dl.text

        # 4. Non-stored ('staging') version rejected with 404
        with app.state.session_factory() as db:
            ver = db.scalar(select(DocumentVersion).where(DocumentVersion.id == ver_id))
            assert ver is not None
            ver.upload_status = "staging"
            db.commit()
        assert (
            client.get(
                f"/api/v1/matters/{matter['id']}/documents/{doc_id}/versions/{ver_id}/download",
                headers=headers,
            ).status_code
            == 404
        )


# ---------------------------------------------------------------------------
# Phase 2A.3 Hardening Tests: Crash Recovery, Audit Durability, Limits, PDF Edges
# ---------------------------------------------------------------------------

def test_crash_after_storage_publication_and_safe_reconcile_recovery(tmp_path: pathlib.Path) -> None:
    rt = _make_runtime(tmp_path)
    real_storage = LocalFilesystemStorage(rt.storage_root)
    pdf_bytes = _build_pdf_bytes(num_pages=1, text_prefix="Crash interruption test")

    class _SimulatedCrash(RuntimeError):
        pass

    class _CrashAfterPutStorage(ObjectStorageBackend):
        backend_name = "local"

        def put_object(self, object_key, stream, *, content_type="application/pdf", expected_sha256=None):
            real_storage.put_object(object_key, stream, content_type=content_type, expected_sha256=expected_sha256)
            raise _SimulatedCrash("Simulated process interruption immediately after object publication")

        def open_object(self, object_key, *, expected_sha256=None):
            return real_storage.open_object(object_key, expected_sha256=expected_sha256)

        def delete_object(self, object_key):
            return real_storage.delete_object(object_key)

        def object_exists(self, object_key):
            return real_storage.object_exists(object_key)

        def verify_object(self, object_key, expected_sha256):
            return real_storage.verify_object(object_key, expected_sha256)

        def get_object_metadata(self, object_key):
            return real_storage.get_object_metadata(object_key)

    app_crash = create_app(runtime_config=rt, storage_backend=_CrashAfterPutStorage())
    with TestClient(app_crash) as client:
        owner, headers = _register_and_auth_headers(client, "crash@firm.example", org_name="Crash Firm")
        org_id = owner["organizations"][0]["id"]
        matter = _create_matter(client, headers, org_id, "MC-1")

        with pytest.raises(_SimulatedCrash):
            client.post(
                f"/api/v1/matters/{matter['id']}/documents/upload",
                files={"file": ("crashed.pdf", pdf_bytes, "application/pdf")},
                headers=headers,
            )

    # Durable staging record + published blob exist on disk even after process interruption
    with app_crash.state.session_factory() as db:
        staging_vers = db.scalars(select(DocumentVersion).where(DocumentVersion.upload_status == "staging")).all()
        assert len(staging_vers) == 1
        crashed_ver = staging_vers[0]
        assert crashed_ver.object_key is not None
        assert real_storage.object_exists(crashed_ver.object_key)

        # Within active upload lease / grace period: recovery skips without deleting or touching it
        early_report = reconcile_staging_uploads(db, storage=real_storage, min_age_seconds=300)
        assert (early_report.skipped_active_grace + early_report.skipped_active_lease) == 1
        assert early_report.recovered_stored == 0
        assert real_storage.object_exists(crashed_ver.object_key)

        # Age past BOTH grace period AND active upload lease expiry: recovery promotes intact blob -> stored + active
        crashed_ver.created_at = datetime.now(timezone.utc) - timedelta(seconds=600)
        db.commit()

        rec_report = reconcile_staging_uploads(
            db,
            storage=real_storage,
            min_age_seconds=300,
            now=datetime.now(timezone.utc) + timedelta(seconds=600),
        )
        assert rec_report.recovered_stored == 1
        db.refresh(crashed_ver)
        crashed_doc = db.scalar(select(Document).where(Document.id == crashed_ver.document_id))
        assert crashed_ver.upload_status == "stored"
        assert crashed_ver.is_active is True
        assert crashed_doc is not None and crashed_doc.active_version_id == crashed_ver.id
        rec_audits = db.scalars(
            select(SecurityAuditEvent).where(SecurityAuditEvent.event_type == "document_upload_recovered")
        ).all()
        assert len(rec_audits) == 1

    # Recovered upload downloads cleanly
    app_ok = create_app(runtime_config=rt, auto_migrate=False)
    with TestClient(app_ok) as client2:
        login = client2.post("/api/v1/auth/login", json={"email": "crash@firm.example", "password": "StrongLegalPassword!2026"})
        hdr2 = {"Authorization": f"Bearer {login.json()['access_token']}"}
        dl = client2.get(
            f"/api/v1/matters/{matter['id']}/documents/{crashed_ver.document_id}/versions/{crashed_ver.id}/download",
            headers=hdr2,
        )
        assert dl.status_code == 200 and dl.content == pdf_bytes


def test_reconcile_refuses_foreign_tenant_key_and_cleans_corrupt_owned_staging(tmp_path: pathlib.Path) -> None:
    rt = _make_runtime(tmp_path)
    storage = LocalFilesystemStorage(rt.storage_root)
    app = create_app(runtime_config=rt)
    pdf_a = _build_pdf_bytes(num_pages=1, text_prefix="Victim Tenant A document")

    with TestClient(app) as client:
        owner_a, hdr_a = _register_and_auth_headers(client, "vic@orga.example", org_name="Victim Org")
        org_a = owner_a["organizations"][0]["id"]
        matter_a = _create_matter(client, hdr_a, org_a, "MV-1")
        up_a = client.post(
            f"/api/v1/matters/{matter_a['id']}/documents/upload",
            files={"file": ("victim.pdf", pdf_a, "application/pdf")},
            headers=hdr_a,
        )
        assert up_a.status_code == 201
        ver_a_id = up_a.json()["version_id"]

        owner_b, hdr_b = _register_and_auth_headers(client, "att@orgb.example", org_name="Other Org")
        org_b = owner_b["organizations"][0]["id"]
        matter_b = _create_matter(client, hdr_b, org_b, "MB-1")

    with app.state.session_factory() as db:
        ver_a = db.scalar(select(DocumentVersion).where(DocumentVersion.id == ver_a_id))
        assert ver_a is not None and ver_a.object_key is not None
        victim_key = ver_a.object_key

        # 1. Stale staging record inside Org B referencing Victim Org A's object_key prefix (dropped partial uniqueness check skipped by custom key if ever bypassed)
        foreign_doc = Document(
            organization_id=org_b,
            matter_id=matter_b["id"],
            document_key="forged-ref",
            title="Forged",
            document_type="client_document",
            created_by_user_id=owner_b["user"]["id"],
        )
        db.add(foreign_doc)
        db.flush()
        # Use a valid canonical object_key belonging to Org A's tenant hierarchy (never Org B's)
        foreign_prefix_key = generate_object_key(
            organization_id=org_a,
            matter_id=matter_a["id"],
            document_id=str(uuid.uuid4()),
            version_id=str(uuid.uuid4()),
            extension="pdf",
        )
        storage.put_object(foreign_prefix_key, io.BytesIO(pdf_a), expected_sha256=ver_a.sha256)
        forged_ver = DocumentVersion(
            document_id=foreign_doc.id,
            organization_id=org_b,
            matter_id=matter_b["id"],
            version_label="v1",
            filename="forged.pdf",
            storage_uri=f"local://{foreign_prefix_key}",
            storage_backend="local",
            object_key=foreign_prefix_key,
            mime_type="application/pdf",
            byte_size=len(pdf_a),
            page_count=1,
            sha256=ver_a.sha256,
            is_active=False,
            upload_status="staging",
            processing_status="pending",
            uploaded_by_user_id=owner_b["user"]["id"],
            created_at=datetime.now(timezone.utc) - timedelta(seconds=600),
        )
        db.add(forged_ver)

        # 2. Stale staging record with missing blob -> marked_failed_missing
        miss_doc = Document(
            organization_id=org_b,
            matter_id=matter_b["id"],
            document_key="missing-blob",
            title="Missing",
            document_type="client_document",
            created_by_user_id=owner_b["user"]["id"],
        )
        db.add(miss_doc)
        db.flush()
        miss_ver_id = "00000000-0000-4000-8000-000000000099"
        miss_key = f"orgs/{org_b}/matters/{matter_b['id']}/documents/{miss_doc.id}/versions/{miss_ver_id}/miss.pdf"
        db.add(
            DocumentVersion(
                id=miss_ver_id,
                document_id=miss_doc.id,
                organization_id=org_b,
                matter_id=matter_b["id"],
                version_label="v1",
                filename="miss.pdf",
                storage_uri=f"local://{miss_key}",
                storage_backend="local",
                object_key=miss_key,
                mime_type="application/pdf",
                byte_size=len(pdf_a),
                page_count=1,
                sha256=ver_a.sha256,
                is_active=False,
                upload_status="staging",
                processing_status="pending",
                uploaded_by_user_id=owner_b["user"]["id"],
                created_at=datetime.now(timezone.utc) - timedelta(seconds=600),
            )
        )

        # 3. Stale staging record belonging to Org B with corrupt bytes -> safely deleted & failed
        bad_doc = Document(
            organization_id=org_b,
            matter_id=matter_b["id"],
            document_key="corrupt-owned",
            title="Corrupt",
            document_type="client_document",
            created_by_user_id=owner_b["user"]["id"],
        )
        db.add(bad_doc)
        db.flush()
        bad_ver_id = "00000000-0000-4000-8000-000000000077"
        bad_key = f"orgs/{org_b}/matters/{matter_b['id']}/documents/{bad_doc.id}/versions/{bad_ver_id}/corrupt.pdf"
        storage.put_object(bad_key, io.BytesIO(b"corrupt-bytes"))
        db.add(
            DocumentVersion(
                id=bad_ver_id,
                document_id=bad_doc.id,
                organization_id=org_b,
                matter_id=matter_b["id"],
                version_label="v1",
                filename="corrupt.pdf",
                storage_uri=f"local://{bad_key}",
                storage_backend="local",
                object_key=bad_key,
                mime_type="application/pdf",
                byte_size=len(pdf_a),
                page_count=1,
                sha256=ver_a.sha256,
                is_active=False,
                upload_status="staging",
                processing_status="pending",
                uploaded_by_user_id=owner_b["user"]["id"],
                created_at=datetime.now(timezone.utc) - timedelta(seconds=600),
            )
        )
        db.commit()

        report = reconcile_staging_uploads(db, storage=storage, min_age_seconds=300)
        assert report.refused_ownership_mismatch == 1
        assert report.marked_failed_missing == 1
        assert report.cleaned_corrupt == 1

        # Foreign-prefixed object AND victim A object are UNTOUCHED; owned corrupt object WAS removed
        assert storage.object_exists(foreign_prefix_key) is True
        assert storage.object_exists(victim_key) is True
        assert storage.object_exists(bad_key) is False

        refused_audits = db.scalars(
            select(SecurityAuditEvent).where(SecurityAuditEvent.event_type == "document_upload_reconcile_refused")
        ).all()
        assert len(refused_audits) == 1


def test_multipart_chunked_streaming_field_file_limits_and_json_limit(tmp_path: pathlib.Path) -> None:
    rt = RuntimeConfig(
        env="test",
        demo_mode=False,
        database_url=f"sqlite+pysqlite:///{(tmp_path / 'limits.sqlite3').as_posix()}",
        session_secret="test-only-phase2a3-limits-secret-0123456789abcdef",
        session_ttl_hours=24,
        cookie_secure=False,
        cors_origins=("http://localhost:8501",),
        api_host="127.0.0.1",
        api_port=8000,
        storage_backend="local",
        storage_root=tmp_path / "docs",
        max_request_body_bytes=2_097_152,
        max_upload_file_bytes=4096,
        max_upload_multipart_overhead_bytes=4096,
        max_upload_multipart_files=1,
        max_upload_multipart_fields=4,
        max_upload_field_bytes=1024,
        max_pdf_pages=200,
    )
    app = create_app(runtime_config=rt)
    pdf_bytes = _build_pdf_bytes(num_pages=1)

    with TestClient(app) as client:
        owner, headers = _register_and_auth_headers(client, "mp@firm.example", org_name="Limit Org")
        org_id = owner["organizations"][0]["id"]
        matter = _create_matter(client, headers, org_id, "MP-1")
        url = f"/api/v1/matters/{matter['id']}/documents/upload"

        # 1. Chunked transfer upload WITHOUT Content-Length exceeding max_upload_file_bytes + overhead (8192) -> 413
        boundary = "----vaidhchunkbound"
        chunked_header = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="chunked.pdf"\r\n'
            "Content-Type: application/pdf\r\n\r\n"
        ).encode("utf-8")
        chunked_tail = f"\r\n--{boundary}--\r\n".encode("utf-8")

        def _oversized_chunk_iter():
            yield chunked_header
            yield b"%PDF-1.7\n"
            for _ in range(12):
                yield b"Z" * 1024  # > 12 KiB > 8192 envelope without Content-Length
            yield chunked_tail

        chunk_headers = {
            **headers,
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        }
        resp_chunk_big = client.post(url, content=_oversized_chunk_iter(), headers=chunk_headers)
        assert resp_chunk_big.status_code == 413

        # 2. Chunked upload WITHOUT Content-Length within envelope succeeds (201) + leaves uploaded audit
        def _valid_chunk_iter():
            yield chunked_header
            yield pdf_bytes[:128]
            yield pdf_bytes[128:]
            yield chunked_tail

        resp_chunk_ok = client.post(url, content=_valid_chunk_iter(), headers=chunk_headers)
        assert resp_chunk_ok.status_code == 201, resp_chunk_ok.text

        # 3. Excessive multipart files (2 files > max_files=1) rejected
        resp_two_files = client.post(
            url,
            files=[
                ("file", ("a.pdf", pdf_bytes, "application/pdf")),
                ("file", ("b.pdf", pdf_bytes, "application/pdf")),
            ],
            headers=headers,
        )
        assert resp_two_files.status_code in {400, 422}

        # 4. Excessive multipart fields (> max_fields=4) rejected
        many_fields = {f"extra_{i}": "v" for i in range(6)}
        resp_many_fields = client.post(
            url,
            data=many_fields,
            files={"file": ("a.pdf", pdf_bytes, "application/pdf")},
            headers=headers,
        )
        assert resp_many_fields.status_code in {400, 422}

        # 5. Multipart text field exceeding max_part_size (1024 bytes) rejected cleanly
        resp_huge_field = client.post(
            url,
            data={"title": "T" * 4096},
            files={"file": ("a.pdf", pdf_bytes, "application/pdf")},
            headers=headers,
        )
        assert resp_huge_field.status_code in {400, 413}

        # 6. Non-upload 2 MiB JSON request-body limit still enforced (>2 MiB rejected, under 2 MiB processed)
        huge_json = b'{"query": "' + (b"x" * 2_200_000) + b'"}'
        resp_json_big = client.post(
            "/api/v1/public/search",
            content=huge_json,
            headers={**headers, "Content-Type": "application/json"},
        )
        assert resp_json_big.status_code == 413

    with app.state.session_factory() as db:
        ok_audits = db.scalars(
            select(SecurityAuditEvent).where(SecurityAuditEvent.event_type == "document_uploaded")
        ).all()
        assert len(ok_audits) == 1


def test_pdf_validation_edge_cases_header_trailing_whitespace_warnings_and_temp_cleanup() -> None:
    valid_pdf = _build_pdf_bytes(num_pages=1, text_prefix="Edge validation doc")
    tmp_dir = pathlib.Path(tempfile.gettempdir())
    before_temps = set(tmp_dir.glob("vaidh_pdf_*.tmp"))

    # 1. PDF with UTF-8 BOM + leading whitespace/comment within first 1024 bytes + tiny 4-byte chunk stream -> accepted
    bom_prefixed = b"\xef\xbb\xbf   \r\n%comment-preamble\n" + valid_pdf
    class _TinyChunkStream(io.BytesIO):
        def read(self, size=-1):
            return super().read(4 if size is None or size < 0 or size > 4 else size)

    staged_bom = validate_and_stage_pdf(
        _TinyChunkStream(bom_prefixed),
        original_filename="bom_prefixed.pdf",
        declared_content_type="application/pdf",
    )
    try:
        assert staged_bom.page_count == 1
    finally:
        staged_bom.cleanup()

    # 2. Valid PDF with trailing whitespace and NUL padding after %%EOF -> accepted
    trailing_ws_pdf = valid_pdf + b"   \t\r\n\x00\x00   \n"
    staged_ws = validate_and_stage_pdf(
        io.BytesIO(trailing_ws_pdf),
        original_filename="trailing_ws.pdf",
        declared_content_type="application/pdf",
    )
    try:
        assert staged_ws.page_count == 1
    finally:
        staged_ws.cleanup()

    # 3. Polyglot non-PDF header before %PDF- (GIF89a / HTML) -> rejected
    with pytest.raises(PDFValidationError):
        validate_and_stage_pdf(
            io.BytesIO(b"<html><body>" + valid_pdf),
            original_filename="polyglot.pdf",
            declared_content_type="application/pdf",
        )

    # 4. Trailing non-whitespace corruption after %%EOF -> rejected
    with pytest.raises(PDFValidationError, match="trailing non-whitespace"):
        validate_and_stage_pdf(
            io.BytesIO(valid_pdf + b"\n999 0 obj\n<<truncated update"),
            original_filename="trunc_update.pdf",
            declared_content_type="application/pdf",
        )

    # 5. Unrecoverable structural corruption (broken xref / no objects) -> rejected
    broken_xref_pdf = valid_pdf.replace(b"xref", b"xxxx")
    with pytest.raises(PDFValidationError):
        validate_and_stage_pdf(
            io.BytesIO(broken_xref_pdf),
            original_filename="broken_xref.pdf",
            declared_content_type="application/pdf",
        )

    # Verify zero temporary staging files leaked across all accepted and rejected calls
    after_temps = set(tmp_dir.glob("vaidh_pdf_*.tmp"))
    assert after_temps - before_temps == set()


# ---------------------------------------------------------------------------
# Phase 2A.3 Concurrency & Fencing Hardening Tests (SQLite + Multi-Thread)
# ---------------------------------------------------------------------------

def test_live_upload_lease_protects_slow_upload_past_grace_and_prevents_deletion(tmp_path: pathlib.Path) -> None:
    """Tests 1, 2, 3: slow active upload exceeding grace period is protected from fail & delete."""
    rt = _make_runtime(tmp_path)
    real_storage = LocalFilesystemStorage(rt.storage_root)
    pdf_bytes = _build_pdf_bytes(num_pages=1, text_prefix="Long running upload")
    expected_sha = hashlib.sha256(pdf_bytes).hexdigest()

    in_put = threading.Event()
    allow_put_finish = threading.Event()
    put_entered_key: list[str] = []

    class _PausedPutStorage(ObjectStorageBackend):
        backend_name = "local"

        def put_object(self, object_key, stream, *, content_type="application/pdf", expected_sha256=None):
            # First upload succeeds normally; paused on the target PDF upload
            put_entered_key.append(object_key)
            if len(put_entered_key) == 1:
                # Plant corrupt intermediate bytes, signal recovery, wait BEFORE publishing good object
                real_storage.put_object(object_key, io.BytesIO(b"partial-unverified-bytes"))
                in_put.set()
                assert allow_put_finish.wait(timeout=10), "Timed out waiting for concurrent recovery check"
                real_storage.delete_object(object_key)
            return real_storage.put_object(object_key, stream, content_type=content_type, expected_sha256=expected_sha256)

        def open_object(self, object_key, *, expected_sha256=None):
            return real_storage.open_object(object_key, expected_sha256=expected_sha256)

        def delete_object(self, object_key):
            return real_storage.delete_object(object_key)

        def object_exists(self, object_key):
            return real_storage.object_exists(object_key)

        def verify_object(self, object_key, expected_sha256):
            return real_storage.verify_object(object_key, expected_sha256)

        def get_object_metadata(self, object_key):
            return real_storage.get_object_metadata(object_key)

    app = create_app(runtime_config=rt, storage_backend=_PausedPutStorage())
    with TestClient(app) as client:
        owner, headers = _register_and_auth_headers(client, "slow@firm.example", org_name="Slow Upload Firm")
        org_id = owner["organizations"][0]["id"]
        matter = _create_matter(client, headers, org_id, "MS-1")

        upload_result: list = []
        upload_exc: list[BaseException] = []

        def _run_upload() -> None:
            try:
                resp = client.post(
                    f"/api/v1/matters/{matter['id']}/documents/upload",
                    files={"file": ("slow.pdf", pdf_bytes, "application/pdf")},
                    headers=headers,
                )
                upload_result.append(resp)
            except BaseException as exc:
                upload_exc.append(exc)

        t_up = threading.Thread(target=_run_upload)
        t_up.start()
        assert in_put.wait(timeout=10)

        # Backdate created_at beyond 300s grace while upload holds active Tx1 lease (expires at t0 + 300s)
        target_key = put_entered_key[0]
        with app.state.session_factory() as db:
            ver = db.scalar(select(DocumentVersion).where(DocumentVersion.object_key == target_key))
            assert ver is not None
            ver.created_at = datetime.now(timezone.utc) - timedelta(seconds=600)
            db.commit()

            # Even past min_age_seconds (at +150s < +300s lease expiry), recovery MUST NOT fail, claim, or delete
            rep = reconcile_staging_uploads(
                db,
                storage=real_storage,
                min_age_seconds=300,
                now=datetime.now(timezone.utc) + timedelta(seconds=150),
            )
            assert rep.skipped_active_lease == 1
            assert rep.marked_failed_missing == 0
            assert rep.cleaned_corrupt == 0
            assert real_storage.object_exists(target_key) is True
            db.refresh(ver)
            assert ver.upload_status == "staging"

        allow_put_finish.set()
        t_up.join(timeout=10)
        assert not upload_exc
        assert len(upload_result) == 1 and upload_result[0].status_code == 201, upload_result[0].text
        assert upload_result[0].json()["sha256"] == expected_sha


def test_concurrent_recovery_claims_once_and_reclaims_expired_and_protects_stored(tmp_path: pathlib.Path) -> None:
    """Tests 4, 5, 6, 8: SQLite concurrent recovery claims, expired reclaim, and stored finalization safety."""
    rt = _make_runtime(tmp_path)
    real_storage = LocalFilesystemStorage(rt.storage_root)
    app = create_app(runtime_config=rt)
    pdf_bytes = _build_pdf_bytes(num_pages=1, text_prefix="Concurrent recovery safety")
    good_sha = hashlib.sha256(pdf_bytes).hexdigest()

    with TestClient(app) as client:
        owner, headers = _register_and_auth_headers(client, "conc@firm.example", org_name="Concurrent Firm")
        org_id = owner["organizations"][0]["id"]
        matter = _create_matter(client, headers, org_id, "MC-CONC")

    with app.state.session_factory() as db:
        # Record 1: Expired staging with corrupt blob for dual-worker race
        d1 = Document(
            organization_id=org_id,
            matter_id=matter["id"],
            document_key="race-corrupt",
            title="Race Corrupt",
            document_type="client_document",
            created_by_user_id=owner["user"]["id"],
        )
        db.add(d1)
        db.flush()
        v1_id = str(uuid.uuid4())
        k1 = generate_object_key(
            organization_id=org_id,
            matter_id=matter["id"],
            document_id=d1.id,
            version_id=v1_id,
            extension="pdf",
        )
        real_storage.put_object(k1, io.BytesIO(b"corrupt-payload"))
        db.add(
            DocumentVersion(
                id=v1_id,
                document_id=d1.id,
                organization_id=org_id,
                matter_id=matter["id"],
                version_label="v1",
                filename="race.pdf",
                storage_uri=f"local://{k1}",
                storage_backend="local",
                object_key=k1,
                mime_type="application/pdf",
                byte_size=len(pdf_bytes),
                page_count=1,
                sha256=good_sha,
                is_active=False,
                upload_status="staging",
                processing_status="pending",
                uploaded_by_user_id=owner["user"]["id"],
                metadata_json={
                    "upload_lease": {
                        "owner_kind": "upload",
                        "owner_token": "expired-tok",
                        "epoch": 1,
                        "expires_at": (datetime.now(timezone.utc) - timedelta(seconds=120)).isoformat(),
                    }
                },
                created_at=datetime.now(timezone.utc) - timedelta(seconds=600),
            )
        )
        db.commit()

    # Worker 1 pauses during Phase 2 verify_object while Worker 2 runs concurrently!
    w1_in_verify = threading.Event()
    w1_release = threading.Event()
    delete_lock = threading.Lock()
    delete_calls: list[str] = []
    verify_calls: list[str] = []

    class _CoordinatedStorage(ObjectStorageBackend):
        backend_name = "local"

        def put_object(self, object_key, stream, *, content_type="application/pdf", expected_sha256=None):
            return real_storage.put_object(object_key, stream, content_type=content_type, expected_sha256=expected_sha256)

        def open_object(self, object_key, *, expected_sha256=None):
            return real_storage.open_object(object_key, expected_sha256=expected_sha256)

        def delete_object(self, object_key):
            with delete_lock:
                delete_calls.append(object_key)
            return real_storage.delete_object(object_key)

        def object_exists(self, object_key):
            return real_storage.object_exists(object_key)

        def verify_object(self, object_key, expected_sha256):
            verify_calls.append(object_key)
            w1_in_verify.set()
            assert w1_release.wait(timeout=10)
            return real_storage.verify_object(object_key, expected_sha256)

        def get_object_metadata(self, object_key):
            return real_storage.get_object_metadata(object_key)

    reports: list = []

    def _run_w1() -> None:
        with app.state.session_factory() as s1:
            reports.append(("w1", reconcile_staging_uploads(s1, storage=_CoordinatedStorage(), min_age_seconds=300)))

    def _run_w2() -> None:
        with app.state.session_factory() as s2:
            reports.append(("w2", reconcile_staging_uploads(s2, storage=_CoordinatedStorage(), min_age_seconds=300)))

    t1 = threading.Thread(target=_run_w1)
    t1.start()
    assert w1_in_verify.wait(timeout=10)

    # Start Worker 2 while Worker 1 holds the active recovery claim in Phase 2
    t2 = threading.Thread(target=_run_w2)
    t2.start()
    t2.join(timeout=10)

    w1_release.set()
    t1.join(timeout=10)

    rep_map = dict(reports)
    assert rep_map["w2"].skipped_claimed == 1
    assert rep_map["w2"].cleaned_corrupt == 0
    assert rep_map["w1"].cleaned_corrupt == 1
    assert delete_calls == [k1]
    assert verify_calls == [k1]

    # Expired recovery claim reclaim + concurrent successful finalization protection
    with app.state.session_factory() as db:
        d2 = Document(
            organization_id=org_id,
            matter_id=matter["id"],
            document_key="expired-rec-claim",
            title="Expired Recovery Claim",
            document_type="client_document",
            created_by_user_id=owner["user"]["id"],
        )
        d3 = Document(
            organization_id=org_id,
            matter_id=matter["id"],
            document_key="concurrent-stored-win",
            title="Concurrent Stored Win",
            document_type="client_document",
            created_by_user_id=owner["user"]["id"],
        )
        db.add_all([d2, d3])
        db.flush()
        v2_id, v3_id = str(uuid.uuid4()), str(uuid.uuid4())
        k2 = generate_object_key(organization_id=org_id, matter_id=matter["id"], document_id=d2.id, version_id=v2_id, extension="pdf")
        k3 = generate_object_key(organization_id=org_id, matter_id=matter["id"], document_id=d3.id, version_id=v3_id, extension="pdf")
        real_storage.put_object(k2, io.BytesIO(pdf_bytes), expected_sha256=good_sha)
        real_storage.put_object(k3, io.BytesIO(b"stale-before-win"))
        db.add_all(
            [
                DocumentVersion(
                    id=v2_id,
                    document_id=d2.id,
                    organization_id=org_id,
                    matter_id=matter["id"],
                    version_label="v1",
                    filename="reclaim.pdf",
                    storage_uri=f"local://{k2}",
                    storage_backend="local",
                    object_key=k2,
                    mime_type="application/pdf",
                    byte_size=len(pdf_bytes),
                    page_count=1,
                    sha256=good_sha,
                    is_active=False,
                    upload_status="staging",
                    processing_status="pending",
                    uploaded_by_user_id=owner["user"]["id"],
                    metadata_json={
                        "upload_lease": {
                            "owner_kind": "recovery",
                            "owner_token": "crashed-worker-1",
                            "epoch": 2,
                            "expires_at": (datetime.now(timezone.utc) - timedelta(seconds=60)).isoformat(),
                        }
                    },
                    created_at=datetime.now(timezone.utc) - timedelta(seconds=900),
                ),
                DocumentVersion(
                    id=v3_id,
                    document_id=d3.id,
                    organization_id=org_id,
                    matter_id=matter["id"],
                    version_label="v1",
                    filename="storedwin.pdf",
                    storage_uri=f"local://{k3}",
                    storage_backend="local",
                    object_key=k3,
                    mime_type="application/pdf",
                    byte_size=len(pdf_bytes),
                    page_count=1,
                    sha256=good_sha,
                    is_active=False,
                    upload_status="staging",
                    processing_status="pending",
                    uploaded_by_user_id=owner["user"]["id"],
                    metadata_json={
                        "upload_lease": {
                            "owner_kind": "upload",
                            "owner_token": "up-3",
                            "epoch": 1,
                            "expires_at": (datetime.now(timezone.utc) - timedelta(seconds=60)).isoformat(),
                        }
                    },
                    created_at=datetime.now(timezone.utc) - timedelta(seconds=900),
                ),
            ]
        )
        db.commit()

        # Reclaim expired recovery claim on d2 while pausing d3 right BEFORE Phase 3 so concurrent Tx2 wins
        in_v3_verify = threading.Event()
        release_v3 = threading.Event()
        d3_deletes: list[str] = []

        class _V3RaceStorage(ObjectStorageBackend):
            backend_name = "local"

            def put_object(self, object_key, stream, *, content_type="application/pdf", expected_sha256=None):
                return real_storage.put_object(object_key, stream, content_type=content_type, expected_sha256=expected_sha256)

            def open_object(self, object_key, *, expected_sha256=None):
                return real_storage.open_object(object_key, expected_sha256=expected_sha256)

            def delete_object(self, object_key):
                d3_deletes.append(object_key)
                return real_storage.delete_object(object_key)

            def object_exists(self, object_key):
                return real_storage.object_exists(object_key)

            def verify_object(self, object_key, expected_sha256):
                if object_key == k3:
                    in_v3_verify.set()
                    assert release_v3.wait(timeout=10)
                return real_storage.verify_object(object_key, expected_sha256)

            def get_object_metadata(self, object_key):
                return real_storage.get_object_metadata(object_key)

        fin_reports: list = []

        def _run_rec_with_race() -> None:
            with app.state.session_factory() as s_rec:
                fin_reports.append(reconcile_staging_uploads(s_rec, storage=_V3RaceStorage(), min_age_seconds=300))

        t_race = threading.Thread(target=_run_rec_with_race)
        t_race.start()
        assert in_v3_verify.wait(timeout=10)

        # Simulate successful upload finalization winning before Phase 3 deletes k3
        with app.state.session_factory() as s_win:
            w_doc = s_win.scalar(select(Document).where(Document.id == d3.id))
            w_ver = s_win.scalar(select(DocumentVersion).where(DocumentVersion.id == v3_id))
            assert w_doc is not None and w_ver is not None
            real_storage.delete_object(k3)
            real_storage.put_object(k3, io.BytesIO(pdf_bytes), expected_sha256=good_sha)
            d3_deletes.clear()
            w_ver.upload_status = "stored"
            w_ver.is_active = True
            w_doc.active_version_id = w_ver.id
            s_win.commit()

        release_v3.set()
        t_race.join(timeout=10)

        # v2 reclaimed & recovered cleanly; v3 stayed 'stored' and recovery NEVER deleted k3!
        assert fin_reports[0].recovered_stored == 1
        assert fin_reports[0].skipped_claimed == 1
        assert d3_deletes == []
        db.expire_all()
        assert db.scalar(select(DocumentVersion.upload_status).where(DocumentVersion.id == v2_id)) == "stored"
        assert db.scalar(select(DocumentVersion.upload_status).where(DocumentVersion.id == v3_id)) == "stored"
        assert real_storage.object_exists(k3) is True


def test_streaming_heartbeats_protect_long_storage_write_past_300s_with_fake_clock(tmp_path: pathlib.Path) -> None:
    """Fake-clock stream test: >300s put_object stays leased via periodic heartbeats and skips recovery."""
    rt = RuntimeConfig(
        env="test",
        demo_mode=False,
        database_url=f"sqlite+pysqlite:///{(tmp_path / 'hb_clock.sqlite3').as_posix()}",
        session_secret="test-only-phase2a3-hb-clock-secret-0123456789abcd",
        session_ttl_hours=24,
        cookie_secure=False,
        cors_origins=("http://localhost:8501",),
        api_host="127.0.0.1",
        api_port=8000,
        storage_backend="local",
        storage_root=tmp_path / "hb_docs",
        upload_lease_ttl_seconds=300,
        upload_lease_heartbeat_seconds=60,
        stale_upload_grace_seconds=300,
    )
    real_storage = LocalFilesystemStorage(rt.storage_root)
    pdf_bytes = _build_pdf_bytes(num_pages=6, text_prefix="Periodic heartbeat streaming PDF page")
    expected_sha = hashlib.sha256(pdf_bytes).hexdigest()

    fake_clock_state = {"now": datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)}

    def _clock() -> datetime:
        return fake_clock_state["now"]

    mid_write_recovery_reports: list = []

    class _SlowChunkClockStorage(ObjectStorageBackend):
        backend_name = "local"

        def put_object(self, object_key, stream, *, content_type="application/pdf", expected_sha256=None):
            # Pull in 256-byte reads while advancing fake clock +90s per read until >450s total
            buf = bytearray()
            read_count = 0
            while True:
                fake_clock_state["now"] += timedelta(seconds=90)
                chunk = stream.read(256)
                if not chunk:
                    break
                buf.extend(chunk)
                read_count += 1
                # At t >= +360s (past 300s lease TTL), invoke recovery to verify active lease protection!
                if fake_clock_state["now"] >= datetime(2026, 6, 1, 12, 6, 0, tzinfo=timezone.utc) and not mid_write_recovery_reports:
                    with app.state.session_factory() as rec_db:
                        mid_write_recovery_reports.append(
                            reconcile_staging_uploads(
                                rec_db,
                                storage=real_storage,
                                min_age_seconds=300,
                                now=fake_clock_state["now"],
                            )
                        )
            assert read_count >= 5
            return real_storage.put_object(
                object_key,
                io.BytesIO(bytes(buf)),
                content_type=content_type,
                expected_sha256=expected_sha256,
            )

        def open_object(self, object_key, *, expected_sha256=None):
            return real_storage.open_object(object_key, expected_sha256=expected_sha256)

        def delete_object(self, object_key):
            return real_storage.delete_object(object_key)

        def object_exists(self, object_key):
            return real_storage.object_exists(object_key)

        def verify_object(self, object_key, expected_sha256):
            return real_storage.verify_object(object_key, expected_sha256)

        def get_object_metadata(self, object_key):
            return real_storage.get_object_metadata(object_key)

    app = create_app(runtime_config=rt, storage_backend=_SlowChunkClockStorage())
    with TestClient(app) as client:
        owner, headers = _register_and_auth_headers(client, "hb@firm.example", org_name="Heartbeat Law")
        org_id = owner["organizations"][0]["id"]
        matter = _create_matter(client, headers, org_id, "MHB-1")

    with app.state.session_factory() as db:
        user_obj = db.scalar(select(User).where(User.id == owner["user"]["id"]))
        assert user_obj is not None
        uf = UploadFile(
            io.BytesIO(pdf_bytes),
            filename="long_write.pdf",
            headers=Headers({"content-type": "application/pdf"}),
        )
        res = upload_matter_document(
            db,
            storage=app.state.storage_backend,
            runtime=rt,
            user=user_obj,
            matter_id=matter["id"],
            upload_file=uf,
            clock=_clock,
        )
        assert res.upload_status == "stored"
        assert res.sha256 == expected_sha
        assert res.byte_size == len(pdf_bytes)

        # Mid-write recovery saw staging record at +360s (>300s) and protected it cleanly
        assert len(mid_write_recovery_reports) == 1
        assert mid_write_recovery_reports[0].skipped_active_lease == 1
        assert mid_write_recovery_reports[0].marked_failed_missing == 0

        # Multiple periodic heartbeats bumped epoch cleanly (> 2)
        ver = db.scalar(select(DocumentVersion).where(DocumentVersion.id == res.version_id))
        assert ver is not None
        assert ver.metadata_json["upload_lease"]["owner_kind"] == "completed"
        assert int(ver.metadata_json["upload_lease"]["epoch"]) >= 6

    with TestClient(app) as client:
        dl = client.get(
            f"/api/v1/matters/{matter['id']}/documents/{res.document_id}/versions/{res.version_id}/download",
            headers=headers,
        )
        assert dl.status_code == 200 and dl.content == pdf_bytes


def test_heartbeat_failure_and_lost_ownership_abort_upload_without_touching_recovery_object(
    tmp_path: pathlib.Path,
    monkeypatch,
) -> None:
    """Mid-stream preemption, DB heartbeat error, and epoch fence mismatch abort safely."""
    from fastapi import HTTPException

    rt = RuntimeConfig(
        env="test",
        demo_mode=False,
        database_url=f"sqlite+pysqlite:///{(tmp_path / 'hb_fail.sqlite3').as_posix()}",
        session_secret="test-only-phase2a3-hb-fail-secret-0123456789abcd",
        session_ttl_hours=24,
        cookie_secure=False,
        cors_origins=("http://localhost:8501",),
        api_host="127.0.0.1",
        api_port=8000,
        storage_backend="local",
        storage_root=tmp_path / "hb_fail_docs",
        upload_lease_ttl_seconds=300,
        upload_lease_heartbeat_seconds=60,
    )
    real_storage = LocalFilesystemStorage(rt.storage_root)
    pdf_bytes = _build_pdf_bytes(num_pages=4, text_prefix="Lease loss safety test")
    expected_sha = hashlib.sha256(pdf_bytes).hexdigest()

    app = create_app(runtime_config=rt, storage_backend=real_storage)
    with TestClient(app) as client:
        owner, headers = _register_and_auth_headers(client, "hbfail@firm.example", org_name="Fence Firm")
        org_id = owner["organizations"][0]["id"]
        matter = _create_matter(client, headers, org_id, "MHBF-1")

    # 1. Preempt lease to recovery mid-stream -> heartbeat fails (409), heartbeat cannot revive, recovery's blob untouched
    clock_a = {"now": datetime(2026, 6, 1, 10, 0, 0, tzinfo=timezone.utc)}
    preempted_key_holder: list[str] = []

    class _PreemptDuringPutStorage(ObjectStorageBackend):
        backend_name = "local"

        def put_object(self, object_key, stream, *, content_type="application/pdf", expected_sha256=None):
            preempted_key_holder.append(object_key)
            first = stream.read(128)
            assert first
            # External recovery plants & recovers the verified object under recovery ownership while upload paused
            real_storage.put_object(object_key, io.BytesIO(pdf_bytes), expected_sha256=expected_sha)
            with app.state.session_factory() as s_rec:
                ver = s_rec.scalar(select(DocumentVersion).where(DocumentVersion.object_key == object_key))
                assert ver is not None
                doc = s_rec.scalar(select(Document).where(Document.id == ver.document_id))
                assert doc is not None
                orig_token = ver.metadata_json["upload_lease"]["owner_token"]
                ver.upload_status = "stored"
                ver.is_active = True
                doc.active_version_id = ver.id
                ver.metadata_json = {
                    **ver.metadata_json,
                    "upload_lease": {"owner_kind": "recovery", "owner_token": "rec-win", "epoch": 2},
                }
                s_rec.commit()
                # Confirm a late heartbeat CANNOT revive the recovery-owned record
                assert renew_upload_lease(s_rec, version_id=ver.id, owner_token=orig_token) is False

            # Advance past heartbeat interval so next read detects lost ownership and aborts!
            clock_a["now"] += timedelta(seconds=75)
            stream.read(128)
            raise AssertionError("Should have raised UploadLeaseLostError on next chunk read")

        def open_object(self, object_key, *, expected_sha256=None):
            return real_storage.open_object(object_key, expected_sha256=expected_sha256)

        def delete_object(self, object_key):
            return real_storage.delete_object(object_key)

        def object_exists(self, object_key):
            return real_storage.object_exists(object_key)

        def verify_object(self, object_key, expected_sha256):
            return real_storage.verify_object(object_key, expected_sha256)

        def get_object_metadata(self, object_key):
            return real_storage.get_object_metadata(object_key)

    with app.state.session_factory() as db:
        user_obj = db.scalar(select(User).where(User.id == owner["user"]["id"]))
        assert user_obj is not None
        with pytest.raises(HTTPException) as exc_preempt:
            upload_matter_document(
                db,
                storage=_PreemptDuringPutStorage(),
                runtime=rt,
                user=user_obj,
                matter_id=matter["id"],
                upload_file=UploadFile(
                    io.BytesIO(pdf_bytes),
                    filename="preempted.pdf",
                    headers=Headers({"content-type": "application/pdf"}),
                ),
                clock=lambda: clock_a["now"],
            )
        assert exc_preempt.value.status_code == 409

    # Recovery-owned 'stored' version and object MUST remain intact & untouched
    preempted_key = preempted_key_holder[0]
    assert real_storage.object_exists(preempted_key) is True
    with app.state.session_factory() as db:
        v_pre = db.scalar(select(DocumentVersion).where(DocumentVersion.object_key == preempted_key))
        assert v_pre is not None and v_pre.upload_status == "stored"

    # 2. Heartbeat DB outage mid-stream -> aborts cleanly with HTTP 500 & cleans local temp files
    import vaidh.api.document_service as doc_svc

    orig_renew = doc_svc.renew_upload_lease
    clock_b = {"now": datetime(2026, 6, 1, 11, 0, 0, tzinfo=timezone.utc)}

    def _failing_renew(*args, **kwargs):
        raise OperationalError("UPDATE", {}, Exception("simulated heartbeat DB failure"))

    class _ClockStepStorage(ObjectStorageBackend):
        backend_name = "local"

        def put_object(self, object_key, stream, *, content_type="application/pdf", expected_sha256=None):
            stream.read(128)
            clock_b["now"] += timedelta(seconds=75)
            return real_storage.put_object(object_key, stream, content_type=content_type, expected_sha256=expected_sha256)

        def open_object(self, object_key, *, expected_sha256=None):
            return real_storage.open_object(object_key, expected_sha256=expected_sha256)

        def delete_object(self, object_key):
            return real_storage.delete_object(object_key)

        def object_exists(self, object_key):
            return real_storage.object_exists(object_key)

        def verify_object(self, object_key, expected_sha256):
            return real_storage.verify_object(object_key, expected_sha256)

        def get_object_metadata(self, object_key):
            return real_storage.get_object_metadata(object_key)

    pdf_bytes_hb = _build_pdf_bytes(num_pages=2, text_prefix="Heartbeat failure distinct PDF")
    monkeypatch.setattr(doc_svc, "renew_upload_lease", _failing_renew)
    with app.state.session_factory() as db:
        user_obj = db.scalar(select(User).where(User.id == owner["user"]["id"]))
        assert user_obj is not None
        with pytest.raises(HTTPException) as exc_hb_err:
            upload_matter_document(
                db,
                storage=_ClockStepStorage(),
                runtime=rt,
                user=user_obj,
                matter_id=matter["id"],
                upload_file=UploadFile(
                    io.BytesIO(pdf_bytes_hb),
                    filename="hb_err.pdf",
                    headers=Headers({"content-type": "application/pdf"}),
                ),
                clock=lambda: clock_b["now"],
            )
        assert exc_hb_err.value.status_code == 500
    monkeypatch.setattr(doc_svc, "renew_upload_lease", orig_renew)

    # No uncommitted .tmp.* files left in storage tree
    tmp_leftovers = [p for p in rt.storage_root.rglob(".tmp.*")]
    assert tmp_leftovers == []

    # 3. Fencing epoch mismatch before Tx2 prevents stale upload finalization
    stale_epoch_holder: list[str] = []

    class _BumpEpochOnVerifyStorage(ObjectStorageBackend):
        backend_name = "local"

        def put_object(self, object_key, stream, *, content_type="application/pdf", expected_sha256=None):
            stale_epoch_holder.append(object_key)
            return real_storage.put_object(object_key, stream, content_type=content_type, expected_sha256=expected_sha256)

        def open_object(self, object_key, *, expected_sha256=None):
            return real_storage.open_object(object_key, expected_sha256=expected_sha256)

        def delete_object(self, object_key):
            return real_storage.delete_object(object_key)

        def object_exists(self, object_key):
            return real_storage.object_exists(object_key)

        def verify_object(self, object_key, expected_sha256):
            res_meta = real_storage.verify_object(object_key, expected_sha256)
            with app.state.session_factory() as s_ext:
                ver = s_ext.scalar(select(DocumentVersion).where(DocumentVersion.object_key == object_key))
                assert ver is not None
                lease = dict(ver.metadata_json["upload_lease"])
                lease["epoch"] = int(lease["epoch"]) + 10
                ver.metadata_json = {**ver.metadata_json, "upload_lease": lease}
                s_ext.commit()
            return res_meta

        def get_object_metadata(self, object_key):
            return real_storage.get_object_metadata(object_key)

    pdf_bytes_fence = _build_pdf_bytes(num_pages=2, text_prefix="Epoch fence distinct PDF")
    with app.state.session_factory() as db:
        user_obj = db.scalar(select(User).where(User.id == owner["user"]["id"]))
        assert user_obj is not None
        with pytest.raises(HTTPException) as exc_fence:
            upload_matter_document(
                db,
                storage=_BumpEpochOnVerifyStorage(),
                runtime=rt,
                user=user_obj,
                matter_id=matter["id"],
                upload_file=UploadFile(
                    io.BytesIO(pdf_bytes_fence),
                    filename="stale_fence.pdf",
                    headers=Headers({"content-type": "application/pdf"}),
                ),
            )
        assert exc_fence.value.status_code == 409
    with app.state.session_factory() as db:
        v_stale = db.scalar(select(DocumentVersion).where(DocumentVersion.object_key == stale_epoch_holder[0]))
        assert v_stale is not None and v_stale.upload_status == "staging"


def test_import_isolation_pdf_and_api_modules() -> None:
    """Importing PDF validation, upload service, or FastAPI app must not load OCR/NER/retrieval/ML stacks."""
    import json
    import subprocess

    script = """
import json, sys
sys.path.insert(0, %r)
import vaidh.ingestion.pdf_validator
import vaidh.api.document_service
import vaidh.api.app

forbidden = [
    "rank_bm25",
    "easyocr",
    "spacy",
    "torch",
    "faiss",
    "sentence_transformers",
    "PIL",
    "numpy",
    "vaidh.ingestion.pipeline",
    "vaidh.ingestion.ocr_engine",
    "vaidh.ingestion.entity_extractor",
    "vaidh.evaluation",
    "vaidh.retrieval",
]
loaded = [m for m in forbidden if any(k == m or k.startswith(m + ".") for k in sys.modules)]
print(json.dumps(loaded))
""" % (str(REPO_ROOT / "src"))

    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    loaded = json.loads(proc.stdout.strip())
    assert loaded == [], f"Unexpected transitive imports loaded: {loaded}"


def test_lazy_package_exports_and_dir_compatibility() -> None:
    """Lazy PEP 562 __init__ exports preserve __all__, dir(), AttributeError, and real package resolution."""
    import importlib
    import importlib.util

    for pkg_name in ("vaidh.api", "vaidh.ingestion", "vaidh.evaluation", "vaidh.retrieval"):
        pkg = importlib.import_module(pkg_name)
        assert hasattr(pkg, "__all__") and len(pkg.__all__) > 0
        pkg_dir = dir(pkg)
        for sym in pkg.__all__:
            assert sym in pkg_dir
        with pytest.raises(AttributeError):
            getattr(pkg, "_nonexistent_lazy_symbol_check_")

    import vaidh.api as api_pkg
    from vaidh.api import app as app_mod

    assert api_pkg.create_app is app_mod.create_app

    import vaidh.ingestion as ing_pkg
    import vaidh.evaluation as eval_pkg

    assert callable(ing_pkg.compute_sha256)
    assert callable(eval_pkg.compute_cer)

    # Full ingestion & retrieval symbols resolve identically when their optional runtime dependencies exist
    if importlib.util.find_spec("numpy") is not None and importlib.util.find_spec("PIL") is not None:
        from vaidh.ingestion import EasyOCREngine, LegalEntityExtractor, Task1Pipeline

        assert EasyOCREngine is ing_pkg.EasyOCREngine
        assert LegalEntityExtractor is ing_pkg.LegalEntityExtractor
        assert Task1Pipeline is ing_pkg.Task1Pipeline

    if importlib.util.find_spec("rank_bm25") is not None:
        import vaidh.retrieval as ret_pkg
        from vaidh.retrieval import BM25Retriever, EvidenceAnswerGenerator, HybridRetriever, SearchFilters

        assert BM25Retriever is ret_pkg.BM25Retriever
        assert HybridRetriever is ret_pkg.HybridRetriever
        assert EvidenceAnswerGenerator is ret_pkg.EvidenceAnswerGenerator
        assert SearchFilters is ret_pkg.SearchFilters



