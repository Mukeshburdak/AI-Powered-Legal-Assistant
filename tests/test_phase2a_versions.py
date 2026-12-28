"""Phase 2A.4 tests: version uploads, version listing, duplicate control, archiving, and concurrency races."""

from __future__ import annotations

import hashlib
import io
import pathlib
import sys
import threading

import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vaidh.api.app import create_app
from vaidh.config.runtime import RuntimeConfig
from vaidh.db.models import Document, DocumentVersion, OrganizationMembership, SecurityAuditEvent
from vaidh.storage.base import ObjectStorageBackend, StorageError
from vaidh.storage.local import LocalFilesystemStorage


def _build_pdf(text: str, *, num_pages: int = 1) -> bytes:
    doc = pymupdf.open()
    for idx in range(num_pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"{text} (page {idx + 1})")
    data = doc.tobytes()
    doc.close()
    return data


def _make_runtime(tmp_path: pathlib.Path) -> RuntimeConfig:
    return RuntimeConfig(
        env="test",
        demo_mode=False,
        database_url=f"sqlite+pysqlite:///{(tmp_path / 'phase2a4.sqlite3').as_posix()}",
        session_secret="test-only-phase2a4-hmac-secret-key-0123456789abcdef",
        session_ttl_hours=24,
        cookie_secure=False,
        cors_origins=("http://localhost:8501",),
        api_host="127.0.0.1",
        api_port=8000,
        storage_backend="local",
        storage_root=tmp_path / "private_docs",
    )


def _register(client: TestClient, email: str, org_name: str | None = None) -> tuple[dict, dict[str, str]]:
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


def _create_matter(client: TestClient, headers: dict[str, str], org_id: str, code: str) -> str:
    resp = client.post(
        "/api/v1/matters",
        json={"organization_id": org_id, "matter_code": code, "title": f"Matter {code}"},
        headers=headers,
    )
    assert resp.status_code == 201, resp.text
    return resp.json()["id"]


def _grant_matter_member(app, client: TestClient, owner_hdr: dict[str, str], org_id: str, matter_id: str, user_body: dict, role: str) -> None:
    with app.state.session_factory() as db:
        db.add(OrganizationMembership(organization_id=org_id, user_id=user_body["user"]["id"], role="member"))
        db.commit()
    resp = client.post(
        f"/api/v1/matters/{matter_id}/members",
        json={"email": user_body["user"]["email"], "role": role},
        headers=owner_hdr,
    )
    assert resp.status_code == 201, resp.text


def test_upload_multiple_versions_active_transition_and_listing(tmp_path: pathlib.Path) -> None:
    rt = _make_runtime(tmp_path)
    app = create_app(runtime_config=rt)
    pdf_v1 = _build_pdf("Response draft v1 dated 28 March 2026", num_pages=1)
    pdf_v2 = _build_pdf("Corrected response v2 dated 30 March 2026", num_pages=2)
    pdf_v3 = _build_pdf("Supplemental exhibit v3 non-active", num_pages=1)

    with TestClient(app) as client:
        owner, owner_hdr = _register(client, "owner@v2.example", org_name="Version Firm")
        org_id = owner["organizations"][0]["id"]
        matter_id = _create_matter(client, owner_hdr, org_id, "MAT-V1")

        viewer, viewer_hdr = _register(client, "viewer@v2.example")
        _grant_matter_member(app, client, owner_hdr, org_id, matter_id, viewer, "viewer")

        # 1. Initial upload (v1)
        r1 = client.post(
            f"/api/v1/matters/{matter_id}/documents/upload",
            data={"title": "Client Reply", "document_key": "client-reply"},
            files={"file": ("reply_v1.pdf", pdf_v1, "application/pdf")},
            headers=owner_hdr,
        )
        assert r1.status_code == 201, r1.text
        v1 = r1.json()
        doc_id = v1["document_id"]
        assert v1["version_label"] == "v1"
        assert v1["version_number"] == 1
        assert v1["is_active"] is True

        # 2. Upload v2 (default make_active=True) -> transitions active pointer cleanly
        r2 = client.post(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/upload",
            files={"file": ("reply_v2.pdf", pdf_v2, "application/pdf")},
            headers=owner_hdr,
        )
        assert r2.status_code == 201, r2.text
        v2 = r2.json()
        assert v2["document_id"] == doc_id
        assert v2["version_label"] == "v2"
        assert v2["version_number"] == 2
        assert v2["is_active"] is True
        assert v2["revision_of_version_id"] == v1["version_id"]
        assert v2["page_count"] == 2
        assert v2["byte_size"] == len(pdf_v2)
        assert v2["sha256"] == hashlib.sha256(pdf_v2).hexdigest()
        assert "object_key" not in v2 and "storage_uri" not in v2

        # 3. Upload v3 with make_active=False and explicit label -> v2 remains active
        r3 = client.post(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/upload",
            data={"version_label": "v3-annex", "make_active": "false"},
            files={"file": ("reply_v3.pdf", pdf_v3, "application/pdf")},
            headers=owner_hdr,
        )
        assert r3.status_code == 201, r3.text
        v3 = r3.json()
        assert v3["version_label"] == "v3-annex"
        assert v3["version_number"] == 3
        assert v3["is_active"] is False

        # Conflicting custom version_label rejected cleanly
        r_dup_label = client.post(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/upload",
            data={"version_label": "v3-annex"},
            files={"file": ("dup_lbl.pdf", _build_pdf("Distinct content for label check"), "application/pdf")},
            headers=owner_hdr,
        )
        assert r_dup_label.status_code == 409

        # 4. Viewer lists versions and inspects sanitized metadata
        list_resp = client.get(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions",
            headers=viewer_hdr,
        )
        assert list_resp.status_code == 200, list_resp.text
        assert str(rt.storage_root) not in list_resp.text
        assert "object_key" not in list_resp.text and "storage_uri" not in list_resp.text
        items = list_resp.json()
        assert [i["version_number"] for i in items] == [1, 2, 3]
        assert [i["version_label"] for i in items] == ["v1", "v2", "v3-annex"]
        assert [i["is_active"] for i in items] == [False, True, False]
        assert all(i["upload_status"] == "stored" for i in items)
        assert all(i["processing_status"] == "pending" for i in items)
        assert all(i["uploaded_by_user_id"] == owner["user"]["id"] for i in items)
        assert all(i["lifecycle_state"] == "active" for i in items)

        # Document listing summary shows version_count=3 and active_version_id == v2
        docs_resp = client.get(f"/api/v1/matters/{matter_id}/documents", headers=viewer_hdr)
        assert docs_resp.status_code == 200
        doc_items = docs_resp.json()
        assert len(doc_items) == 1
        assert doc_items[0]["version_count"] == 3
        assert doc_items[0]["active_version_id"] == v2["version_id"]

        # Historical & active versions both download with verified bytes
        assert client.get(f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{v1['version_id']}/download", headers=viewer_hdr).content == pdf_v1
        assert client.get(f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{v2['version_id']}/download", headers=viewer_hdr).content == pdf_v2
        assert client.get(f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{v3['version_id']}/download", headers=viewer_hdr).content == pdf_v3


def test_version_and_archive_security_csrf_rbac_and_cross_matter_idor(tmp_path: pathlib.Path) -> None:
    rt = _make_runtime(tmp_path)
    app = create_app(runtime_config=rt)
    pdf_v1 = _build_pdf("Confidential pleading A")
    pdf_v2 = _build_pdf("Confidential pleading A v2")

    with TestClient(app) as client:
        owner_a, hdr_a = _register(client, "alice@sec.example", org_name="Firm Alpha")
        org_a = owner_a["organizations"][0]["id"]
        m_a1 = _create_matter(client, hdr_a, org_a, "MA-1")
        m_a2 = _create_matter(client, hdr_a, org_a, "MA-2")

        viewer_a, viewer_hdr = _register(client, "view@sec.example")
        _grant_matter_member(app, client, hdr_a, org_a, m_a1, viewer_a, "viewer")

        _, hdr_b = _register(client, "bob@other.example", org_name="Firm Beta")

        up = client.post(
            f"/api/v1/matters/{m_a1}/documents/upload",
            files={"file": ("a1.pdf", pdf_v1, "application/pdf")},
            headers=hdr_a,
        )
        assert up.status_code == 201
        doc_id = up.json()["document_id"]
        ver_id = up.json()["version_id"]

        # Unauthenticated denied (401)
        client.cookies.clear()
        assert client.post(f"/api/v1/matters/{m_a1}/documents/{doc_id}/versions/upload", files={"file": ("x.pdf", pdf_v2, "application/pdf")}).status_code == 401
        assert client.get(f"/api/v1/matters/{m_a1}/documents/{doc_id}/versions").status_code == 401
        assert client.post(f"/api/v1/matters/{m_a1}/documents/{doc_id}/archive").status_code == 401

        # Cookie auth requires CSRF token
        login = client.post("/api/v1/auth/login", json={"email": "alice@sec.example", "password": "StrongLegalPassword!2026"})
        assert login.status_code == 200
        client.cookies.set("vaidh_session", login.json()["access_token"])
        client.cookies.set("vaidh_csrf", login.json()["csrf_token"])
        assert client.post(f"/api/v1/matters/{m_a1}/documents/{doc_id}/versions/upload", files={"file": ("nocsrf.pdf", pdf_v2, "application/pdf")}).status_code == 403
        assert client.post(f"/api/v1/matters/{m_a1}/documents/{doc_id}/archive").status_code == 403
        client.cookies.clear()

        # Viewer denied mutations (403)
        assert client.post(f"/api/v1/matters/{m_a1}/documents/{doc_id}/versions/upload", files={"file": ("v.pdf", pdf_v2, "application/pdf")}, headers=viewer_hdr).status_code == 403
        assert client.post(f"/api/v1/matters/{m_a1}/documents/{doc_id}/archive", headers=viewer_hdr).status_code == 403

        # Cross-org Bob denied everywhere (403)
        assert client.post(f"/api/v1/matters/{m_a1}/documents/{doc_id}/versions/upload", files={"file": ("b.pdf", pdf_v2, "application/pdf")}, headers=hdr_b).status_code == 403
        assert client.get(f"/api/v1/matters/{m_a1}/documents/{doc_id}/versions", headers=hdr_b).status_code == 403
        assert client.get(f"/api/v1/matters/{m_a1}/documents", headers=hdr_b).status_code == 403
        assert client.post(f"/api/v1/matters/{m_a1}/documents/{doc_id}/archive", headers=hdr_b).status_code == 403
        assert client.get(f"/api/v1/matters/{m_a1}/documents/{doc_id}/versions/{ver_id}/download", headers=hdr_b).status_code == 403

        # Cross-matter IDOR using MA-2 against MA-1's document_id returns 404 (not 200 or cross-tenant link)
        assert client.post(f"/api/v1/matters/{m_a2}/documents/{doc_id}/versions/upload", files={"file": ("idor.pdf", pdf_v2, "application/pdf")}, headers=hdr_a).status_code == 404
        assert client.get(f"/api/v1/matters/{m_a2}/documents/{doc_id}/versions", headers=hdr_a).status_code == 404
        assert client.post(f"/api/v1/matters/{m_a2}/documents/{doc_id}/archive", headers=hdr_a).status_code == 404


def test_duplicate_policy_allow_duplicate_and_matter_isolation(tmp_path: pathlib.Path) -> None:
    rt = _make_runtime(tmp_path)
    app = create_app(runtime_config=rt)
    pdf_same = _build_pdf("Identical statute contract text")

    with TestClient(app) as client:
        owner_a, hdr_a = _register(client, "alice@dup.example", org_name="Dup Firm A")
        org_a = owner_a["organizations"][0]["id"]
        m_a1 = _create_matter(client, hdr_a, org_a, "MA-DUP1")
        m_a2 = _create_matter(client, hdr_a, org_a, "MA-DUP2")

        _, hdr_b = _register(client, "bob@dup.example", org_name="Dup Firm B")
        m_b1 = _create_matter(client, hdr_b, _register_org := client.get("/api/v1/auth/me", headers=hdr_b).json()["organizations"][0]["id"], "MB-DUP1")
        assert _register_org

        # 1. Canonical upload in MA-DUP1
        up1 = client.post(
            f"/api/v1/matters/{m_a1}/documents/upload",
            files={"file": ("canonical.pdf", pdf_same, "application/pdf")},
            headers=hdr_a,
        )
        assert up1.status_code == 201
        v1 = up1.json()

        # 2. Default duplicate upload into same matter (new doc or new version) rejected (409)
        dup_new_doc = client.post(
            f"/api/v1/matters/{m_a1}/documents/upload",
            files={"file": ("dup_doc.pdf", pdf_same, "application/pdf")},
            headers=hdr_a,
        )
        assert dup_new_doc.status_code == 409

        dup_new_ver = client.post(
            f"/api/v1/matters/{m_a1}/documents/{v1['document_id']}/versions/upload",
            files={"file": ("dup_ver.pdf", pdf_same, "application/pdf")},
            headers=hdr_a,
        )
        assert dup_new_ver.status_code == 409

        # 3. Same PDF bytes uploaded to DIFFERENT matter (MA-DUP2) or DIFFERENT org (MB-DUP1) succeed independently
        other_matter_up = client.post(
            f"/api/v1/matters/{m_a2}/documents/upload",
            files={"file": ("m2_copy.pdf", pdf_same, "application/pdf")},
            headers=hdr_a,
        )
        assert other_matter_up.status_code == 201
        assert other_matter_up.json()["duplicate_of_version_id"] is None

        other_org_up = client.post(
            f"/api/v1/matters/{m_b1}/documents/upload",
            files={"file": ("b1_copy.pdf", pdf_same, "application/pdf")},
            headers=hdr_b,
        )
        assert other_org_up.status_code == 201
        assert other_org_up.json()["duplicate_of_version_id"] is None

        # 4. Explicit allow_duplicate=true in MA-DUP1 succeeds, stores verified object, and links same-matter canonical
        allowed_dup = client.post(
            f"/api/v1/matters/{m_a1}/documents/upload",
            data={"allow_duplicate": "true"},
            files={"file": ("allowed_dup.pdf", pdf_same, "application/pdf")},
            headers=hdr_a,
        )
        assert allowed_dup.status_code == 201, allowed_dup.text
        ad = allowed_dup.json()
        assert ad["duplicate_of_version_id"] == v1["version_id"]
        assert ad["matter_id"] == m_a1
        assert ad["sha256"] == v1["sha256"]

        # Verify downloaded duplicate still delivers exact bytes through checksum verification
        dl = client.get(
            f"/api/v1/matters/{m_a1}/documents/{ad['document_id']}/versions/{ad['version_id']}/download",
            headers=hdr_a,
        )
        assert dl.status_code == 200 and dl.content == pdf_same


def test_archive_freezes_mutations_preserves_files_and_allows_historical_reads(tmp_path: pathlib.Path) -> None:
    rt = _make_runtime(tmp_path)
    app = create_app(runtime_config=rt)
    pdf_v1 = _build_pdf("Archived agreement v1")
    pdf_v2 = _build_pdf("Archived agreement v2")

    with TestClient(app) as client:
        owner, hdr_owner = _register(client, "own@arch.example", org_name="Archive Firm")
        org_id = owner["organizations"][0]["id"]
        matter_id = _create_matter(client, hdr_owner, org_id, "MA-ARCH")
        viewer, hdr_viewer = _register(client, "view@arch.example")
        _grant_matter_member(app, client, hdr_owner, org_id, matter_id, viewer, "viewer")

        r1 = client.post(
            f"/api/v1/matters/{matter_id}/documents/upload",
            files={"file": ("arch1.pdf", pdf_v1, "application/pdf")},
            headers=hdr_owner,
        )
        assert r1.status_code == 201
        doc_id = r1.json()["document_id"]
        v1_id = r1.json()["version_id"]

        r2 = client.post(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/upload",
            files={"file": ("arch2.pdf", pdf_v2, "application/pdf")},
            headers=hdr_owner,
        )
        assert r2.status_code == 201
        v2_id = r2.json()["version_id"]

        # Archive document
        arch_resp = client.post(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/archive",
            headers=hdr_owner,
        )
        assert arch_resp.status_code == 200, arch_resp.text
        arch = arch_resp.json()
        assert arch["lifecycle_state"] == "archived"
        assert arch["archived_at"] is not None
        assert arch["archived_by_user_id"] == owner["user"]["id"]
        assert arch["active_version_id"] == v2_id
        assert arch["version_count"] == 2

        # Re-archiving returns 409 preserving original archived metadata
        assert client.post(f"/api/v1/matters/{matter_id}/documents/{doc_id}/archive", headers=hdr_owner).status_code == 409

        # New version upload, Phase 1 version registration, and version activation all blocked cleanly (409)
        pdf_v3 = _build_pdf("Rejected post-archive v3")
        assert client.post(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/upload",
            files={"file": ("arch3.pdf", pdf_v3, "application/pdf")},
            headers=hdr_owner,
        ).status_code == 409

        assert client.post(
            f"/api/v1/matters/{matter_id}/documents/versions",
            json={
                "document_key": arch["document_key"],
                "title": arch["title"],
                "version_label": "v3",
                "filename": "arch3.pdf",
                "storage_uri": "vault://ma-arch/arch3.pdf",
                "sha256": hashlib.sha256(pdf_v3).hexdigest(),
                "make_active": True,
            },
            headers=hdr_owner,
        ).status_code == 409

        assert client.post(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{v1_id}/activate",
            headers=hdr_owner,
        ).status_code == 409

        # Stored objects on disk remain intact; viewer can list & download historical versions cleanly
        stored_files = [p for p in rt.storage_root.rglob("*") if p.is_file()]
        assert len(stored_files) == 2

        hist_list = client.get(f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions", headers=hdr_viewer)
        assert hist_list.status_code == 200
        assert len(hist_list.json()) == 2
        assert all(item["lifecycle_state"] == "archived" for item in hist_list.json())

        assert client.get(f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{v1_id}/download", headers=hdr_viewer).content == pdf_v1
        assert client.get(f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{v2_id}/download", headers=hdr_viewer).content == pdf_v2

    with app.state.session_factory() as db:
        arch_audits = db.scalars(
            select(SecurityAuditEvent).where(SecurityAuditEvent.event_type == "document_archived")
        ).all()
        assert len(arch_audits) == 1
        assert arch_audits[0].target_resource_id == doc_id


def test_failed_version_upload_preserves_previous_active_version(tmp_path: pathlib.Path) -> None:
    rt = _make_runtime(tmp_path)
    real_storage = LocalFilesystemStorage(rt.storage_root)
    fail_on_second_put = {"fail": False}

    class _FailSecondPutStorage(ObjectStorageBackend):
        backend_name = "local"

        def put_object(self, object_key, stream, *, content_type="application/pdf", expected_sha256=None):
            if fail_on_second_put["fail"]:
                raise StorageError("Simulated storage error on v2 upload")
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

    app = create_app(runtime_config=rt, storage_backend=_FailSecondPutStorage())
    pdf_v1 = _build_pdf("Intact active v1")

    with TestClient(app) as client:
        owner, hdr = _register(client, "pres@v2.example", org_name="Preserve Firm")
        org_id = owner["organizations"][0]["id"]
        matter_id = _create_matter(client, hdr, org_id, "MA-PRES")

        r1 = client.post(
            f"/api/v1/matters/{matter_id}/documents/upload",
            files={"file": ("v1.pdf", pdf_v1, "application/pdf")},
            headers=hdr,
        )
        assert r1.status_code == 201
        doc_id = r1.json()["document_id"]
        v1_id = r1.json()["version_id"]

        # 1. Invalid PDF upload -> 422, v1 stays active
        assert client.post(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/upload",
            files={"file": ("bad.pdf", b"not-a-pdf", "application/pdf")},
            headers=hdr,
        ).status_code == 422

        # 2. Storage write error on v2 -> 500, v1 stays active
        fail_on_second_put["fail"] = True
        assert client.post(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/upload",
            files={"file": ("v2_fail.pdf", _build_pdf("Failed v2 storage"), "application/pdf")},
            headers=hdr,
        ).status_code == 500
        fail_on_second_put["fail"] = False

        # Verify v1 remains active, intact, and the ONLY stored version
        vers = client.get(f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions", headers=hdr).json()
        assert len(vers) == 1
        assert vers[0]["id"] == v1_id and vers[0]["is_active"] is True
        assert client.get(f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{v1_id}/download", headers=hdr).content == pdf_v1

        with app.state.session_factory() as db:
            doc = db.scalar(select(Document).where(Document.id == doc_id))
            assert doc is not None and doc.active_version_id == v1_id
            # Even during Tx2 failure, compensating cleanup preserves v1 active cleanly
            all_vers = db.scalars(select(DocumentVersion).where(DocumentVersion.document_id == doc_id)).all()
            assert len([v for v in all_vers if v.is_active]) == 1

    # Also test Tx2 DB failure on v2 upload leaves v1 active & zero orphan v2 blob
    orig_sf = app.state.session_factory
    from vaidh.api.deps import get_db

    class _FailV2CommitSession:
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
                raise OperationalError("UPDATE", {}, Exception("simulated Tx2 v2 commit crash"))
            self._inner.commit()

    def _override_db():
        db = orig_sf()
        try:
            yield _FailV2CommitSession(db)
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db
    with TestClient(app) as client:
        login = client.post("/api/v1/auth/login", json={"email": "pres@v2.example", "password": "StrongLegalPassword!2026"})
        hdr2 = {"Authorization": f"Bearer {login.json()['access_token']}"}
        assert client.post(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/upload",
            files={"file": ("v2_db_fail.pdf", _build_pdf("DB fail v2"), "application/pdf")},
            headers=hdr2,
        ).status_code == 500
    app.dependency_overrides.clear()

    assert len([p for p in rt.storage_root.rglob("*") if p.is_file()]) == 1
    with orig_sf() as db:
        doc = db.scalar(select(Document).where(Document.id == doc_id))
        assert doc is not None and doc.active_version_id == v1_id


def test_concurrent_version_uploads_and_archive_upload_race(tmp_path: pathlib.Path) -> None:
    rt = _make_runtime(tmp_path)
    real_storage = LocalFilesystemStorage(rt.storage_root)

    # Part A: Two concurrent version uploads (v2, v3) synchronized mid-put_object
    ver_barrier = threading.Barrier(2)
    enable_ver_barrier = {"on": False}

    # Part B: Archive completing mid-upload while v4 is paused inside put_object
    v4_in_put = threading.Event()
    v4_release = threading.Event()
    pause_next_put = {"on": False}

    # Part C: Concurrent identical duplicate uploads synchronized before Tx2
    dup_barrier = threading.Barrier(2)
    enable_dup_barrier = {"on": False}

    class _SyncStorage(ObjectStorageBackend):
        backend_name = "local"

        def put_object(self, object_key, stream, *, content_type="application/pdf", expected_sha256=None):
            if enable_ver_barrier["on"]:
                ver_barrier.wait(timeout=10)
            if enable_dup_barrier["on"]:
                dup_barrier.wait(timeout=10)
            if pause_next_put["on"]:
                pause_next_put["on"] = False
                v4_in_put.set()
                assert v4_release.wait(timeout=10)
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

    app = create_app(runtime_config=rt, storage_backend=_SyncStorage())
    pdf_v1 = _build_pdf("Concurrent race base v1")
    pdf_v2 = _build_pdf("Concurrent race v2")
    pdf_v3 = _build_pdf("Concurrent race v3")
    pdf_v4 = _build_pdf("Archive race v4")
    pdf_dup_race = _build_pdf("Concurrent duplicate race PDF")

    with TestClient(app) as client:
        owner, hdr = _register(client, "race@v2.example", org_name="Race Law")
        org_id = owner["organizations"][0]["id"]
        matter_id = _create_matter(client, hdr, org_id, "MA-RACE")
        matter_dup_id = _create_matter(client, hdr, org_id, "MA-DUP-RACE")

        r1 = client.post(
            f"/api/v1/matters/{matter_id}/documents/upload",
            files={"file": ("v1.pdf", pdf_v1, "application/pdf")},
            headers=hdr,
        )
        assert r1.status_code == 201
        doc_id = r1.json()["document_id"]

        # Part A: Concurrent v2 and v3 version uploads
        enable_ver_barrier["on"] = True
        results: list = []

        def _up_ver(name: str, data: bytes) -> None:
            results.append(
                client.post(
                    f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/upload",
                    files={"file": (name, data, "application/pdf")},
                    headers=hdr,
                )
            )

        ta = threading.Thread(target=_up_ver, args=("v2.pdf", pdf_v2))
        tb = threading.Thread(target=_up_ver, args=("v3.pdf", pdf_v3))
        ta.start()
        tb.start()
        ta.join(timeout=15)
        tb.join(timeout=15)
        enable_ver_barrier["on"] = False

        assert len(results) == 2
        assert all(r.status_code == 201 for r in results), [r.text for r in results]
        labels = {r.json()["version_label"] for r in results}
        assert labels == {"v2", "v3"}

        # Exactly 1 active version preserved across concurrent finalizations
        vers = client.get(f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions", headers=hdr).json()
        assert len(vers) == 3
        active_vers = [v for v in vers if v["is_active"]]
        assert len(active_vers) == 1
        active_id_before_archive = active_vers[0]["id"]

        # Part B: Upload v4 starts -> paused in put_object -> archive runs -> v4 aborted cleanly (409)
        pause_next_put["on"] = True
        v4_resps: list = []

        def _up_v4() -> None:
            v4_resps.append(
                client.post(
                    f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/upload",
                    files={"file": ("v4.pdf", pdf_v4, "application/pdf")},
                    headers=hdr,
                )
            )

        t_v4 = threading.Thread(target=_up_v4)
        t_v4.start()
        assert v4_in_put.wait(timeout=10)

        arch_resp = client.post(f"/api/v1/matters/{matter_id}/documents/{doc_id}/archive", headers=hdr)
        assert arch_resp.status_code == 200
        v4_release.set()
        t_v4.join(timeout=15)

        assert len(v4_resps) == 1 and v4_resps[0].status_code == 409, v4_resps[0].text
        vers_after = client.get(f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions", headers=hdr).json()
        assert len(vers_after) == 3
        assert [v["id"] for v in vers_after if v["is_active"]] == [active_id_before_archive]

        # Part C: Two concurrent identical PDF uploads into MA-DUP-RACE with allow_duplicate=False -> 1 wins, 1 gets 409
        enable_dup_barrier["on"] = True
        dup_resps: list = []

        def _up_dup(idx: int) -> None:
            dup_resps.append(
                client.post(
                    f"/api/v1/matters/{matter_dup_id}/documents/upload",
                    files={"file": (f"dup_{idx}.pdf", pdf_dup_race, "application/pdf")},
                    headers=hdr,
                )
            )

        td1 = threading.Thread(target=_up_dup, args=(1,))
        td2 = threading.Thread(target=_up_dup, args=(2,))
        td1.start()
        td2.start()
        td1.join(timeout=15)
        td2.join(timeout=15)
        enable_dup_barrier["on"] = False

        statuses = sorted(r.status_code for r in dup_resps)
        assert statuses == [201, 409], [r.text for r in dup_resps]
        dup_docs = client.get(f"/api/v1/matters/{matter_dup_id}/documents", headers=hdr).json()
        stored_dup_docs = [d for d in dup_docs if d["version_count"] > 0]
        assert len(stored_dup_docs) == 1


def test_failed_and_abandoned_staging_never_reuse_version_number_and_db_enforces_revision_scope(
    tmp_path: pathlib.Path,
) -> None:
    from sqlalchemy import text
    from sqlalchemy.exc import DBAPIError, IntegrityError
    from vaidh.db.session import create_db_engine

    rt = _make_runtime(tmp_path)
    real_storage = LocalFilesystemStorage(rt.storage_root)
    fail_next_put = {"on": False}

    class _ConditionalFailStorage(ObjectStorageBackend):
        backend_name = "local"

        def put_object(self, object_key, stream, *, content_type="application/pdf", expected_sha256=None):
            if fail_next_put["on"]:
                fail_next_put["on"] = False
                raise StorageError("Simulated transient storage outage after staging commit.")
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

    app = create_app(runtime_config=rt, storage_backend=_ConditionalFailStorage())
    pdf_v1 = _build_pdf("Staging safety v1")
    pdf_fail = _build_pdf("Staging safety failed upload")
    pdf_next = _build_pdf("Staging safety post-failure upload")
    pdf_other = _build_pdf("Other document PDF")

    with TestClient(app) as client:
        owner, hdr = _register(client, "staging.num@v2.example", org_name="Staging Num Law")
        org_id = owner["organizations"][0]["id"]
        matter_id = _create_matter(client, hdr, org_id, "MA-STG")

        r1 = client.post(
            f"/api/v1/matters/{matter_id}/documents/upload",
            files={"file": ("v1.pdf", pdf_v1, "application/pdf")},
            headers=hdr,
        )
        assert r1.status_code == 201 and r1.json()["version_number"] == 1
        doc_id = r1.json()["document_id"]
        v1_id = r1.json()["version_id"]

        # Failed upload commits failed version slot #2; next upload must receive #3 (never reuse #2)
        fail_next_put["on"] = True
        r_fail = client.post(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/upload",
            files={"file": ("v2_fail.pdf", pdf_fail, "application/pdf")},
            headers=hdr,
        )
        assert r_fail.status_code == 500

        r_ok = client.post(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/upload",
            files={"file": ("v3_ok.pdf", pdf_next, "application/pdf")},
            headers=hdr,
        )
        assert r_ok.status_code == 201
        assert r_ok.json()["version_number"] == 3
        assert r_ok.json()["version_label"] == "v3"
        assert r_ok.json()["revision_of_version_id"] == v1_id

        # Second doc for cross-doc revision constraint test
        r_other = client.post(
            f"/api/v1/matters/{matter_id}/documents/upload",
            files={"file": ("other.pdf", pdf_other, "application/pdf")},
            headers=hdr,
        )
        assert r_other.status_code == 201
        other_v1_id = r_other.json()["version_id"]

        # Legacy JSON registration endpoint also assigns sequential DB version_number
        r_json = client.post(
            f"/api/v1/matters/{matter_id}/documents/versions",
            json={
                "document_key": r_other.json()["document_key"],
                "title": "Other Doc",
                "version_label": "v2",
                "filename": "other_v2.pdf",
                "storage_uri": f"vault://{matter_id}/other_v2.pdf",
                "sha256": hashlib.sha256(b"other v2").hexdigest(),
                "make_active": True,
            },
            headers=hdr,
        )
        assert r_json.status_code == 201
        assert r_json.json()["version_number"] == 2
        assert r_json.json()["revision_of_version_id"] == other_v1_id

    # Verify DB-level persistence & constraints bypassing API/ORM
    eng = create_db_engine(rt.database_url)
    try:
        with eng.connect() as conn:
            persisted_nums = conn.execute(
                text(
                    "SELECT version_number, upload_status FROM document_versions "
                    "WHERE document_id = :doc ORDER BY version_number ASC"
                ),
                {"doc": doc_id},
            ).all()
            assert persisted_nums == [(1, "stored"), (2, "failed"), (3, "stored")]

            with pytest.raises(IntegrityError):
                conn.execute(
                    text(
                        "INSERT INTO document_versions "
                        "(id, document_id, organization_id, matter_id, version_label, version_number, filename, storage_uri, sha256, is_active, metadata_json, created_at) "
                        "VALUES ('v-dup-num', :doc, :org, :mat, 'v99', 3, 'dup.pdf', 'vault://m/dup.pdf', 'dupsha', 0, '{}', '2026-12-28T00:00:00Z')"
                    ),
                    {"doc": doc_id, "org": org_id, "mat": matter_id},
                )
            conn.rollback()

            with pytest.raises(DBAPIError, match="revision_of_version_id"):
                conn.execute(
                    text(
                        "INSERT INTO document_versions "
                        "(id, document_id, organization_id, matter_id, version_label, version_number, filename, storage_uri, sha256, is_active, revision_of_version_id, metadata_json, created_at) "
                        "VALUES ('v-xdoc', :doc, :org, :mat, 'v100', 4, 'x.pdf', 'vault://m/x.pdf', 'xdocsha', 0, :other_v, '{}', '2026-12-28T00:00:00Z')"
                    ),
                    {"doc": doc_id, "org": org_id, "mat": matter_id, "other_v": other_v1_id},
                )
            conn.rollback()
    finally:
        eng.dispose()
