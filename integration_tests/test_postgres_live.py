"""SEC-10/SEC-11 Live PostgreSQL integration & concurrency suite (VAIDH_TEST_POSTGRES_URL)."""

from __future__ import annotations

import hashlib
import os
import pathlib
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, IntegrityError

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from vaidh.api.app import create_app
from vaidh.api.document_service import reconcile_staging_uploads
from vaidh.config.runtime import RuntimeConfig
from vaidh.db.models import Document, DocumentVersion, SecurityAuditEvent
from vaidh.db.session import create_db_engine, run_migrations
from vaidh.storage.local import LocalFilesystemStorage


def _require_postgres_url() -> str:
    url = os.environ.get("VAIDH_TEST_POSTGRES_URL", "").strip()
    if not url or not url.startswith("postgresql"):
        pytest.fail(
            "VAIDH_TEST_POSTGRES_URL must point to a live PostgreSQL database "
            "(e.g. postgresql+psycopg://vaidh:vaidh@localhost:5432/vaidh_test)."
        )
    return url


def _cleanup_postgres_entities(
    engine,
    *,
    org_ids: list[str],
    user_ids: list[str] | None = None,
) -> None:
    """Safely remove only test-created entities (never touches unrelated rows or append-only audit logs)."""
    with engine.begin() as conn:
        for oid in org_ids:
            conn.execute(text("UPDATE documents SET active_version_id = NULL WHERE organization_id = :id"), {"id": oid})
            conn.execute(text("DELETE FROM organizations WHERE id = :id"), {"id": oid})
        for uid in user_ids or []:
            conn.execute(text("DELETE FROM users WHERE id = :id"), {"id": uid})


def test_sec10_live_postgres_migrations_triggers_citations_and_concurrency() -> None:
    pg_url = _require_postgres_url()
    run_id = uuid.uuid4().hex[:10]
    rt = RuntimeConfig(
        env="test",
        demo_mode=False,
        database_url=pg_url,
        session_secret=f"pg-live-integration-test-secret-{run_id}-0123456789abcdef",
        session_ttl_hours=24,
        cookie_secure=False,
        cors_origins=("http://localhost:8501",),
        api_host="127.0.0.1",
        api_port=8000,
    )

    run_migrations(pg_url, project_root=REPO_ROOT)
    app = create_app(runtime_config=rt, auto_migrate=False)
    created_org_ids: list[str] = []
    created_user_ids: list[str] = []

    try:
        with TestClient(app) as client:
            # Verify real PostgreSQL dialect (never SQLite fallback)
            with app.state.session_factory() as db:
                assert db.bind is not None and db.bind.dialect.name == "postgresql"

            reg_a = client.post(
                "/api/v1/auth/register",
                json={
                    "email": f"pg.owner.a.{run_id}@lex.example",
                    "full_name": "PG Owner A",
                    "password": "PostgresStrongPassword!1",
                    "organization_name": f"PG Law Firm A {run_id}",
                },
            )
            assert reg_a.status_code == 201, reg_a.text
            created_user_ids.append(reg_a.json()["user"]["id"])
            org_a = reg_a.json()["organizations"][0]["id"]
            created_org_ids.append(org_a)
            hdr_a = {"Authorization": f"Bearer {reg_a.json()['access_token']}"}

            reg_b = client.post(
                "/api/v1/auth/register",
                json={
                    "email": f"pg.owner.b.{run_id}@lex.example",
                    "full_name": "PG Owner B",
                    "password": "PostgresStrongPassword!2",
                    "organization_name": f"PG Law Firm B {run_id}",
                },
            )
            assert reg_b.status_code == 201, reg_b.text
            created_user_ids.append(reg_b.json()["user"]["id"])
            org_b = reg_b.json()["organizations"][0]["id"]
            created_org_ids.append(org_b)
            hdr_b = {"Authorization": f"Bearer {reg_b.json()['access_token']}"}

            matter_a = client.post(
                "/api/v1/matters",
                headers=hdr_a,
                json={"organization_id": org_a, "matter_code": f"pg-ma-{run_id}", "title": "PG Matter A"},
            )
            assert matter_a.status_code == 201
            m_a_id = matter_a.json()["id"]

            matter_b = client.post(
                "/api/v1/matters",
                headers=hdr_b,
                json={"organization_id": org_b, "matter_code": f"pg-mb-{run_id}", "title": "PG Matter B"},
            )
            assert matter_b.status_code == 201
            m_b_id = matter_b.json()["id"]

            txt_a = "Payment date 28 March 2026 under Supply Clause."
            v1 = client.post(
                f"/api/v1/matters/{m_a_id}/documents/versions",
                headers=hdr_a,
                json={
                    "document_key": f"pg-doc-{run_id}",
                    "title": "PG Doc A",
                    "version_label": "v1",
                    "filename": "pg_v1.pdf",
                    "storage_uri": f"vault://pg-ma-{run_id}/pg_v1.pdf",
                    "sha256": hashlib.sha256(txt_a.encode()).hexdigest(),
                    "extracted_text": txt_a,
                    "make_active": True,
                },
            )
            assert v1.status_code == 201
            doc_id = v1.json()["document_id"]
            v1_id = v1.json()["id"]

            v2 = client.post(
                f"/api/v1/matters/{m_a_id}/documents/versions",
                headers=hdr_a,
                json={
                    "document_key": f"pg-doc-{run_id}",
                    "title": "PG Doc A",
                    "version_label": "v2",
                    "filename": "pg_v2.pdf",
                    "storage_uri": f"vault://pg-ma-{run_id}/pg_v2.pdf",
                    "sha256": hashlib.sha256(b"v2-text-pg").hexdigest(),
                    "extracted_text": "Payment date 30 March 2026 under Supply Clause.",
                    "make_active": True,
                },
            )
            assert v2.status_code == 201
            v2_id = v2.json()["id"]

            v_b = client.post(
                f"/api/v1/matters/{m_b_id}/documents/versions",
                headers=hdr_b,
                json={
                    "document_key": f"pg-doc-b-{run_id}",
                    "title": "PG Doc B",
                    "version_label": "v1",
                    "filename": "pg_b_v1.pdf",
                    "storage_uri": f"vault://pg-mb-{run_id}/pg_b_v1.pdf",
                    "sha256": hashlib.sha256(b"b-text-pg").hexdigest(),
                    "extracted_text": "Confidential Matter B agreed milestone text.",
                    "make_active": True,
                },
            )
            assert v_b.status_code == 201

            # 1. Scoped citation uniqueness & recovery after conflict (API + direct PostgreSQL constraint)
            shared_key = f"cit-shared-{run_id}"
            cit_a = client.post(
                f"/api/v1/matters/{m_a_id}/citations",
                headers=hdr_a,
                json={
                    "citation_key": shared_key,
                    "document_id": doc_id,
                    "document_version_id": v1_id,
                    "page": 1,
                    "offset_start": 0,
                    "offset_end": 12,
                },
            )
            cit_b = client.post(
                f"/api/v1/matters/{m_b_id}/citations",
                headers=hdr_b,
                json={
                    "citation_key": shared_key,
                    "document_id": v_b.json()["document_id"],
                    "document_version_id": v_b.json()["id"],
                    "page": 1,
                    "offset_start": 0,
                    "offset_end": 12,
                },
            )
            assert cit_a.status_code == 201
            assert cit_b.status_code == 201

            dup_cit_api = client.post(
                f"/api/v1/matters/{m_a_id}/citations",
                headers=hdr_a,
                json={
                    "citation_key": shared_key,
                    "document_id": doc_id,
                    "document_version_id": v1_id,
                    "page": 1,
                    "offset_start": 0,
                    "offset_end": 12,
                },
            )
            assert dup_cit_api.status_code == 409

            # API session remains healthy after conflict
            recovery_cit = client.post(
                f"/api/v1/matters/{m_a_id}/citations",
                headers=hdr_a,
                json={
                    "citation_key": f"cit-ok-{run_id}",
                    "document_id": doc_id,
                    "document_version_id": v1_id,
                    "page": 1,
                    "offset_start": 13,
                    "offset_end": 26,
                },
            )
            assert recovery_cit.status_code == 201

            # Direct SQL verification of uq_citation_matter_key & uq_doc_version_single_active
            with app.state.session_factory() as db:
                with pytest.raises(IntegrityError):
                    db.execute(
                        text(
                            "INSERT INTO citations "
                            "(id, citation_key, organization_id, matter_id, document_id, document_version_id, page, offset_start, offset_end, quoted_text, created_at) "
                            "VALUES (:id, :ck, :org, :mat, :doc, :ver, 1, 0, 5, 'Payme', NOW())"
                        ),
                        {
                            "id": f"dup-cit-{run_id}",
                            "ck": shared_key,
                            "org": org_a,
                            "mat": m_a_id,
                            "doc": doc_id,
                            "ver": v1_id,
                        },
                    )
                    db.commit()
                db.rollback()
                assert db.execute(text("SELECT 1")).scalar_one() == 1

                # uq_doc_version_single_active rejects second is_active=TRUE row for same document
                with pytest.raises(IntegrityError):
                    db.execute(
                        text(
                            "INSERT INTO document_versions "
                            "(id, document_id, organization_id, matter_id, version_label, filename, storage_uri, sha256, is_active, metadata_json, created_at) "
                            "VALUES (:id, :doc, :org, :mat, 'v-dup-active', 'dup.pdf', :uri, :sha, TRUE, '{}'::json, NOW())"
                        ),
                        {
                            "id": f"dup-act-{run_id}",
                            "doc": doc_id,
                            "org": org_a,
                            "mat": m_a_id,
                            "uri": f"vault://pg-ma-{run_id}/dup.pdf",
                            "sha": hashlib.sha256(b"dup").hexdigest(),
                        },
                    )
                    db.commit()
                db.rollback()
                active_cnt = db.execute(
                    text("SELECT COUNT(*) FROM document_versions WHERE document_id = :doc AND is_active IS TRUE"),
                    {"doc": doc_id},
                ).scalar_one()
                assert active_cnt == 1

            # 2. Concurrent /activate race against PostgreSQL FOR UPDATE + partial unique index
            barrier = threading.Barrier(4)

            def _activate(vid: str) -> int:
                barrier.wait(timeout=10)
                return client.post(
                    f"/api/v1/matters/{m_a_id}/documents/{doc_id}/versions/{vid}/activate",
                    headers=hdr_a,
                ).status_code

            with ThreadPoolExecutor(max_workers=4) as pool:
                statuses = list(pool.map(_activate, [v1_id, v2_id, v1_id, v2_id]))
            assert all(s in (200, 409) for s in statuses)
            assert any(s == 200 for s in statuses)

            versions = client.get(f"/api/v1/matters/{m_a_id}/documents/{doc_id}/versions", headers=hdr_a).json()
            assert len([v for v in versions if v["is_active"]]) == 1

            # 3. PostgreSQL PL/pgSQL trigger blocks UPDATE & DELETE on security_audit_events
            with app.state.session_factory() as db:
                row_id = db.execute(
                    text("SELECT id FROM security_audit_events WHERE organization_id = :org LIMIT 1"),
                    {"org": org_a},
                ).scalar_one()
                with pytest.raises(DBAPIError, match="append-only"):
                    db.execute(
                        text("UPDATE security_audit_events SET reason = 'tampered' WHERE id = :id"),
                        {"id": row_id},
                    )
                db.rollback()
                with pytest.raises(DBAPIError, match="append-only"):
                    db.execute(text("DELETE FROM security_audit_events WHERE id = :id"), {"id": row_id})
                db.rollback()
    finally:
        try:
            _cleanup_postgres_entities(app.state.db_engine, org_ids=created_org_ids, user_ids=created_user_ids)
        finally:
            app.state.db_engine.dispose()


def test_sec11_postgres_active_version_ownership_integrity() -> None:
    """Verify PostgreSQL 15+ composite scoped FK enforces document/matter/org match directly in SQL."""
    pg_url = _require_postgres_url()
    run_id = uuid.uuid4().hex[:10]
    run_migrations(pg_url, project_root=REPO_ROOT)
    engine = create_db_engine(pg_url)

    org1 = f"pg-org1-{run_id}"
    org2 = f"pg-org2-{run_id}"
    mat1a = f"pg-mat1a-{run_id}"
    mat1b = f"pg-mat1b-{run_id}"
    mat2 = f"pg-mat2-{run_id}"
    doc1 = f"pg-doc1-{run_id}"
    doc2 = f"pg-doc2-{run_id}"
    doc_m1b = f"pg-docm1b-{run_id}"
    doc_org2 = f"pg-docorg2-{run_id}"
    ver_doc1 = f"pg-ver-doc1-{run_id}"
    ver_doc2 = f"pg-ver-doc2-{run_id}"
    ver_mat1b = f"pg-ver-mat1b-{run_id}"
    ver_org2 = f"pg-ver-org2-{run_id}"

    try:
        with engine.begin() as conn:
            assert conn.dialect.name == "postgresql"
            conn.execute(
                text("INSERT INTO organizations (id, slug, name, is_demo, created_at) VALUES (:id, :s, :n, FALSE, NOW())"),
                [
                    {"id": org1, "s": org1, "n": f"PG Org 1 {run_id}"},
                    {"id": org2, "s": org2, "n": f"PG Org 2 {run_id}"},
                ],
            )
            conn.execute(
                text(
                    "INSERT INTO matters (id, organization_id, matter_code, title, status, is_demo, created_at, updated_at) "
                    "VALUES (:id, :org, :code, :t, 'active', FALSE, NOW(), NOW())"
                ),
                [
                    {"id": mat1a, "org": org1, "code": f"pm1a-{run_id}", "t": "PM1A"},
                    {"id": mat1b, "org": org1, "code": f"pm1b-{run_id}", "t": "PM1B"},
                    {"id": mat2, "org": org2, "code": f"pm2-{run_id}", "t": "PM2"},
                ],
            )
            conn.execute(
                text(
                    "INSERT INTO documents (id, organization_id, matter_id, document_key, title, document_type, active_version_id, created_at, updated_at) "
                    "VALUES (:id, :org, :mat, :k, :t, 'brief', NULL, NOW(), NOW())"
                ),
                [
                    {"id": doc1, "org": org1, "mat": mat1a, "k": f"pd1-{run_id}", "t": "PD1"},
                    {"id": doc2, "org": org1, "mat": mat1a, "k": f"pd2-{run_id}", "t": "PD2"},
                    {"id": doc_m1b, "org": org1, "mat": mat1b, "k": f"pdm1b-{run_id}", "t": "PDM1B"},
                    {"id": doc_org2, "org": org2, "mat": mat2, "k": f"pdorg2-{run_id}", "t": "PDORG2"},
                ],
            )
            sha = "b" * 64
            conn.execute(
                text(
                    "INSERT INTO document_versions "
                    "(id, document_id, organization_id, matter_id, version_label, filename, storage_uri, sha256, is_active, metadata_json, created_at) "
                    "VALUES (:id, :doc, :org, :mat, 'v1', 'f.pdf', 'vault://pg/f.pdf', :sha, TRUE, '{}'::json, NOW())"
                ),
                [
                    {"id": ver_doc1, "doc": doc1, "org": org1, "mat": mat1a, "sha": sha},
                    {"id": ver_doc2, "doc": doc2, "org": org1, "mat": mat1a, "sha": sha},
                    {"id": ver_mat1b, "doc": doc_m1b, "org": org1, "mat": mat1b, "sha": sha},
                    {"id": ver_org2, "doc": doc_org2, "org": org2, "mat": mat2, "sha": sha},
                ],
            )
            conn.execute(text("UPDATE documents SET active_version_id = :v WHERE id = :d"), {"v": ver_doc1, "d": doc1})

        with engine.connect() as conn:
            # Direct SQL INSERT with active_version_id from another document/matter/org rejected by composite FK
            for idx, (bad_ver, tgt_org, tgt_mat) in enumerate(
                [
                    (ver_doc2, org1, mat1a),
                    (ver_mat1b, org1, mat1a),
                    (ver_org2, org1, mat1a),
                ]
            ):
                with pytest.raises(IntegrityError):
                    conn.execute(
                        text(
                            "INSERT INTO documents (id, organization_id, matter_id, document_key, title, document_type, active_version_id, created_at, updated_at) "
                            "VALUES (:id, :org, :mat, :k, 'Bad Insert', 'brief', :v, NOW(), NOW())"
                        ),
                        {"id": f"pg-badins-{idx}-{run_id}", "org": tgt_org, "mat": tgt_mat, "k": f"bad-{idx}-{run_id}", "v": bad_ver},
                    )
                    conn.commit()
                conn.rollback()

            # Cross-doc, cross-matter, cross-org UPDATE rejected by composite FK
            for bad_ver in (ver_doc2, ver_mat1b, ver_org2):
                with pytest.raises(IntegrityError):
                    conn.execute(
                        text("UPDATE documents SET active_version_id = :v WHERE id = :d"),
                        {"v": bad_ver, "d": doc1},
                    )
                    conn.commit()
                conn.rollback()

            # Mutating ownership of referenced version rejected
            with pytest.raises(IntegrityError):
                conn.execute(
                    text("UPDATE document_versions SET document_id = :d2 WHERE id = :v1"),
                    {"d2": doc2, "v1": ver_doc1},
                )
                conn.commit()
            conn.rollback()

            # Deleting referenced version clears active_version_id via PG 15+ ON DELETE SET NULL (active_version_id)
            conn.execute(text("DELETE FROM document_versions WHERE id = :v1"), {"v1": ver_doc1})
            conn.commit()
            after_del = conn.execute(
                text("SELECT active_version_id FROM documents WHERE id = :d"),
                {"d": doc1},
            ).scalar_one()
            assert after_del is None
    finally:
        try:
            _cleanup_postgres_entities(engine, org_ids=[org1, org2])
        finally:
            engine.dispose()


def test_sec12_postgres_phase2a_persistent_docs_and_constraints() -> None:
    """Verify PostgreSQL 16 composite ownership, status checks, duplicate FK, chunks & entities."""
    pg_url = _require_postgres_url()
    run_id = uuid.uuid4().hex[:10]
    run_migrations(pg_url, project_root=REPO_ROOT)
    engine = create_db_engine(pg_url)

    org1 = f"p2-org1-{run_id}"
    org2 = f"p2-org2-{run_id}"
    mat1a = f"p2-mat1a-{run_id}"
    mat1b = f"p2-mat1b-{run_id}"
    mat2 = f"p2-mat2-{run_id}"
    doc1 = f"p2-doc1-{run_id}"
    doc1_dup = f"p2-doc1d-{run_id}"
    doc1b = f"p2-doc1b-{run_id}"
    doc2 = f"p2-doc2-{run_id}"
    v1 = f"p2-v1-{run_id}"
    v1_dup = f"p2-v1d-{run_id}"
    v1b = f"p2-v1b-{run_id}"
    v2 = f"p2-v2-{run_id}"
    sha = hashlib.sha256(f"pg2a2-{run_id}".encode()).hexdigest()

    try:
        with engine.begin() as conn:
            assert conn.dialect.name == "postgresql"
            conn.execute(
                text("INSERT INTO organizations (id, slug, name, is_demo, created_at) VALUES (:id, :s, :n, FALSE, NOW())"),
                [{"id": org1, "s": org1, "n": "P2 Org 1"}, {"id": org2, "s": org2, "n": "P2 Org 2"}],
            )
            conn.execute(
                text(
                    "INSERT INTO matters (id, organization_id, matter_code, title, status, is_demo, created_at, updated_at) "
                    "VALUES (:id, :org, :c, 'Matter', 'active', FALSE, NOW(), NOW())"
                ),
                [
                    {"id": mat1a, "org": org1, "c": f"m1a-{run_id}"},
                    {"id": mat1b, "org": org1, "c": f"m1b-{run_id}"},
                    {"id": mat2, "org": org2, "c": f"m2-{run_id}"},
                ],
            )
            conn.execute(
                text(
                    "INSERT INTO documents (id, organization_id, matter_id, document_key, title, document_type, active_version_id, created_at, updated_at) "
                    "VALUES (:id, :org, :mat, :k, 'Doc', 'brief', NULL, NOW(), NOW())"
                ),
                [
                    {"id": doc1, "org": org1, "mat": mat1a, "k": f"d1-{run_id}"},
                    {"id": doc1_dup, "org": org1, "mat": mat1a, "k": f"d1d-{run_id}"},
                    {"id": doc1b, "org": org1, "mat": mat1b, "k": f"d1b-{run_id}"},
                    {"id": doc2, "org": org2, "mat": mat2, "k": f"d2-{run_id}"},
                ],
            )
            conn.execute(
                text(
                    "INSERT INTO document_versions "
                    "(id, document_id, organization_id, matter_id, version_label, filename, storage_uri, sha256, is_active, metadata_json, created_at) "
                    "VALUES (:id, :doc, :org, :mat, 'v1', 'f.pdf', 'vault://pg/f.pdf', :sha, TRUE, '{}'::json, NOW())"
                ),
                [
                    {"id": v1, "doc": doc1, "org": org1, "mat": mat1a, "sha": sha},
                    {"id": v1_dup, "doc": doc1_dup, "org": org1, "mat": mat1a, "sha": sha},
                    {"id": v1b, "doc": doc1b, "org": org1, "mat": mat1b, "sha": sha},
                    {"id": v2, "doc": doc2, "org": org2, "mat": mat2, "sha": sha},
                ],
            )

        with engine.connect() as conn:
            # 1. Status & value CHECK constraints enforced by PostgreSQL
            for sql, params in [
                ("UPDATE documents SET lifecycle_state = 'invalid' WHERE id = :d", {"d": doc1}),
                ("UPDATE document_versions SET upload_status = 'invalid' WHERE id = :v", {"v": v1}),
                ("UPDATE document_versions SET processing_status = 'invalid' WHERE id = :v", {"v": v1}),
                ("UPDATE document_versions SET storage_backend = 'ftp' WHERE id = :v", {"v": v1}),
                ("UPDATE document_versions SET byte_size = -1 WHERE id = :v", {"v": v1}),
                ("UPDATE document_versions SET page_count = 0 WHERE id = :v", {"v": v1}),
            ]:
                with pytest.raises(IntegrityError):
                    conn.execute(text(sql), params)
                    conn.commit()
                conn.rollback()

            # 2. Partial unique index uq_doc_versions_object_key permits NULLs & blocks duplicate non-null keys
            obj_key = f"orgs/{org1}/matters/{mat1a}/documents/{doc1}/versions/{v1}/blob.pdf"
            conn.execute(text("UPDATE document_versions SET object_key = :k WHERE id = :v"), {"k": obj_key, "v": v1})
            conn.commit()
            with pytest.raises(IntegrityError):
                conn.execute(text("UPDATE document_versions SET object_key = :k WHERE id = :v"), {"k": obj_key, "v": v2})
                conn.commit()
            conn.rollback()

            # 3. Same-matter cross-document duplicate allowed; self/cross-matter/cross-org rejected by composite FK
            conn.execute(text("UPDATE document_versions SET duplicate_of_version_id = :ref WHERE id = :v"), {"ref": v1, "v": v1_dup})
            conn.commit()
            for bad_ref in (v1_dup, v1b, v2):
                with pytest.raises(IntegrityError):
                    conn.execute(text("UPDATE document_versions SET duplicate_of_version_id = :ref WHERE id = :v"), {"ref": bad_ref, "v": v1_dup})
                    conn.commit()
                conn.rollback()

            # 4. document_chunks & document_entities composite ownership & range checks enforced by PostgreSQL
            conn.execute(
                text(
                    "INSERT INTO document_chunks "
                    "(id, organization_id, matter_id, document_id, document_version_id, chunk_index, page_start, page_end, offset_start, offset_end, text, text_sha256, extraction_method, created_at) "
                    "VALUES (:id, :org, :mat, :doc, :ver, 0, 1, 1, 0, 12, 'Valid chunk.', :sha, 'native_pdf', NOW())"
                ),
                {"id": f"pg-chk-ok-{run_id}", "org": org1, "mat": mat1a, "doc": doc1, "ver": v1, "sha": sha},
            )
            conn.commit()

            for bad_org, bad_mat, bad_doc, bad_ver in [
                (org1, mat1b, doc1, v1),
                (org2, mat1a, doc1, v1),
                (org1, mat1a, doc1_dup, v1),
            ]:
                with pytest.raises(IntegrityError):
                    conn.execute(
                        text(
                            "INSERT INTO document_chunks "
                            "(id, organization_id, matter_id, document_id, document_version_id, chunk_index, page_start, page_end, offset_start, offset_end, text, text_sha256, extraction_method, created_at) "
                            "VALUES (:id, :org, :mat, :doc, :ver, 1, 1, 1, 0, 8, 'Mismatch', :sha, 'native_pdf', NOW())"
                        ),
                        {"id": f"pg-chk-bad-{run_id}", "org": bad_org, "mat": bad_mat, "doc": bad_doc, "ver": bad_ver, "sha": sha},
                    )
                    conn.commit()
                conn.rollback()

            with pytest.raises(IntegrityError):
                conn.execute(
                    text(
                        "INSERT INTO document_entities "
                        "(id, organization_id, matter_id, document_id, document_version_id, label, text, start_char, end_char, extraction_method, confidence, language, created_at) "
                        "VALUES (:id, :org, :mat, :doc, :ver, 'AMOUNT', 'INR 100', 0, 7, 'regex', 1.5, 'en', NOW())"
                    ),
                    {"id": f"pg-ent-bad-{run_id}", "org": org1, "mat": mat1a, "doc": doc1, "ver": v1},
                )
                conn.commit()
            conn.rollback()

            # Deleting canonical v1 clears v1_dup.duplicate_of_version_id via ON DELETE SET NULL (duplicate_of_version_id)
            conn.execute(text("DELETE FROM document_versions WHERE id = :v1"), {"v1": v1})
            conn.commit()
            after_dup = conn.execute(
                text("SELECT duplicate_of_version_id FROM document_versions WHERE id = :v"),
                {"v": v1_dup},
            ).scalar_one()
            assert after_dup is None
    finally:
        try:
            _cleanup_postgres_entities(engine, org_ids=[org1, org2])
        finally:
            engine.dispose()


def test_sec13_postgres_upload_and_verified_download(tmp_path: pathlib.Path) -> None:
    """Verify end-to-end PDF upload, PostgreSQL durable staging recovery, isolation, and verified download."""
    from datetime import datetime, timedelta, timezone
    import pymupdf
    from sqlalchemy import select

    pg_url = _require_postgres_url()
    run_id = uuid.uuid4().hex[:10]
    storage_root = tmp_path / f"pg_storage_{run_id}"
    rt = RuntimeConfig(
        env="test",
        demo_mode=False,
        database_url=pg_url,
        session_secret=f"pg-upload-secret-{run_id}-0123456789abcdef",
        session_ttl_hours=24,
        cookie_secure=False,
        cors_origins=("http://localhost:8501",),
        api_host="127.0.0.1",
        api_port=8000,
        storage_backend="local",
        storage_root=storage_root,
    )

    doc_pdf = pymupdf.open()
    page = doc_pdf.new_page()
    page.insert_text((72, 72), f"PostgreSQL Phase 2A.3 PDF {run_id}")
    pdf_bytes = doc_pdf.tobytes()
    doc_pdf.close()
    expected_sha = hashlib.sha256(pdf_bytes).hexdigest()

    app = create_app(runtime_config=rt, auto_migrate=True)
    created_orgs: list[str] = []
    created_users: list[str] = []

    try:
        with TestClient(app) as client:
            reg_a = client.post(
                "/api/v1/auth/register",
                json={
                    "email": f"pg_a_{run_id}@lex.example",
                    "password": "StrongLegalPassword!2026",
                    "full_name": "PG Uploader A",
                    "organization_name": f"PG Upload Org A {run_id}",
                },
            )
            assert reg_a.status_code == 201, reg_a.text
            body_a = reg_a.json()
            org_a = body_a["organizations"][0]["id"]
            created_orgs.append(org_a)
            created_users.append(body_a["user"]["id"])
            headers_a = {"Authorization": f"Bearer {body_a['access_token']}"}

            reg_b = client.post(
                "/api/v1/auth/register",
                json={
                    "email": f"pg_b_{run_id}@lex.example",
                    "password": "StrongLegalPassword!2026",
                    "full_name": "PG Intruder B",
                    "organization_name": f"PG Upload Org B {run_id}",
                },
            )
            assert reg_b.status_code == 201, reg_b.text
            body_b = reg_b.json()
            created_orgs.append(body_b["organizations"][0]["id"])
            created_users.append(body_b["user"]["id"])
            headers_b = {"Authorization": f"Bearer {body_b['access_token']}"}

            mat_resp = client.post(
                "/api/v1/matters",
                json={"organization_id": org_a, "matter_code": f"PGU-{run_id}", "title": "PG Upload Matter"},
                headers=headers_a,
            )
            assert mat_resp.status_code == 201, mat_resp.text
            matter_id = mat_resp.json()["id"]

            up_resp = client.post(
                f"/api/v1/matters/{matter_id}/documents/upload",
                files={"file": ("pg_contract.pdf", pdf_bytes, "application/pdf")},
                headers=headers_a,
            )
            assert up_resp.status_code == 201, up_resp.text
            up = up_resp.json()
            assert up["sha256"] == expected_sha
            assert up["upload_status"] == "stored"
            assert up["page_count"] == 1

            # Cross-org download rejected cleanly
            assert (
                client.get(
                    f"/api/v1/matters/{matter_id}/documents/{up['document_id']}/versions/{up['version_id']}/download",
                    headers=headers_b,
                ).status_code
                == 403
            )

            # Authorized owner download verifies checksum & returns identical PDF bytes
            dl_resp = client.get(
                f"/api/v1/matters/{matter_id}/documents/{up['document_id']}/versions/{up['version_id']}/download",
                headers=headers_a,
            )
            assert dl_resp.status_code == 200
            assert dl_resp.content == pdf_bytes

        # Simulate stale staging upload after object publication and verify PG recovery service
        pg_storage = LocalFilesystemStorage(storage_root)
        with app.state.session_factory() as db:
            st_doc = Document(
                organization_id=org_a,
                matter_id=matter_id,
                document_key=f"pg-crash-{run_id}",
                title="PG Crash Recovery",
                document_type="client_document",
                created_by_user_id=body_a["user"]["id"],
            )
            db.add(st_doc)
            db.flush()
            st_ver_id = str(uuid.uuid4())
            st_key = f"orgs/{org_a}/matters/{matter_id}/documents/{st_doc.id}/versions/{st_ver_id}/pg_crash.pdf"
            pg_storage.put_object(st_key, __import__("io").BytesIO(pdf_bytes), expected_sha256=expected_sha)
            st_ver = DocumentVersion(
                id=st_ver_id,
                document_id=st_doc.id,
                organization_id=org_a,
                matter_id=matter_id,
                version_label="v1",
                filename="pg_crash.pdf",
                storage_uri=f"local://{st_key}",
                storage_backend="local",
                object_key=st_key,
                mime_type="application/pdf",
                byte_size=len(pdf_bytes),
                page_count=1,
                sha256=expected_sha,
                is_active=False,
                upload_status="staging",
                processing_status="pending",
                uploaded_by_user_id=body_a["user"]["id"],
                created_at=datetime.now(timezone.utc) - timedelta(seconds=600),
            )
            db.add(st_ver)
            db.commit()

            report = reconcile_staging_uploads(
                db,
                storage=pg_storage,
                min_age_seconds=300,
                now=datetime.now(timezone.utc) + timedelta(seconds=600),
                organization_id=org_a,
            )
            assert report.recovered_stored == 1
            refreshed = db.scalar(select(DocumentVersion).where(DocumentVersion.id == st_ver_id))
            assert refreshed is not None and refreshed.upload_status == "stored" and refreshed.is_active is True
    finally:
        cleanup_engine = create_db_engine(pg_url)
        try:
            _cleanup_postgres_entities(cleanup_engine, org_ids=created_orgs, user_ids=created_users)
        finally:
            cleanup_engine.dispose()


def test_sec14_postgres_concurrent_upload_and_recovery(tmp_path: pathlib.Path) -> None:
    """Verify PostgreSQL FOR UPDATE SKIP LOCKED + lease protection + concurrent recovery claim safety."""
    import io
    import threading
    from datetime import datetime, timedelta, timezone
    from sqlalchemy import select
    from vaidh.api.document_service import renew_upload_lease
    from vaidh.storage.base import ObjectStorageBackend, generate_object_key

    pg_url = _require_postgres_url()
    run_id = uuid.uuid4().hex[:10]
    storage_root = tmp_path / f"pg_conc_{run_id}"
    rt = RuntimeConfig(
        env="test",
        demo_mode=False,
        database_url=pg_url,
        session_secret=f"pg-conc-secret-{run_id}-0123456789abcdef",
        session_ttl_hours=24,
        cookie_secure=False,
        cors_origins=("http://localhost:8501",),
        api_host="127.0.0.1",
        api_port=8000,
        storage_backend="local",
        storage_root=storage_root,
    )

    app = create_app(runtime_config=rt, auto_migrate=True)
    created_orgs: list[str] = []
    created_users: list[str] = []
    pg_storage = LocalFilesystemStorage(storage_root)

    try:
        with TestClient(app) as client:
            reg = client.post(
                "/api/v1/auth/register",
                json={
                    "email": f"pg_conc_{run_id}@lex.example",
                    "password": "StrongLegalPassword!2026",
                    "full_name": "PG Conc Owner",
                    "organization_name": f"PG Conc Org {run_id}",
                },
            )
            assert reg.status_code == 201, reg.text
            body = reg.json()
            org_id = body["organizations"][0]["id"]
            user_id = body["user"]["id"]
            created_orgs.append(org_id)
            created_users.append(user_id)
            hdr = {"Authorization": f"Bearer {body['access_token']}"}
            mat = client.post(
                "/api/v1/matters",
                json={"organization_id": org_id, "matter_code": f"PGC-{run_id}", "title": "PG Conc Matter"},
                headers=hdr,
            )
            assert mat.status_code == 201
            matter_id = mat.json()["id"]

        with app.state.session_factory() as db:
            assert db.bind is not None and db.bind.dialect.name == "postgresql"
            d_live = Document(
                organization_id=org_id,
                matter_id=matter_id,
                document_key=f"pg-live-{run_id}",
                title="PG Live Leased",
                document_type="client_document",
                created_by_user_id=user_id,
            )
            d_corrupt = Document(
                organization_id=org_id,
                matter_id=matter_id,
                document_key=f"pg-corrupt-{run_id}",
                title="PG Corrupt Race",
                document_type="client_document",
                created_by_user_id=user_id,
            )
            db.add_all([d_live, d_corrupt])
            db.flush()

            v_live_id, v_corr_id = str(uuid.uuid4()), str(uuid.uuid4())
            k_live = generate_object_key(organization_id=org_id, matter_id=matter_id, document_id=d_live.id, version_id=v_live_id, extension="pdf")
            k_corr = generate_object_key(organization_id=org_id, matter_id=matter_id, document_id=d_corrupt.id, version_id=v_corr_id, extension="pdf")
            pg_storage.put_object(k_corr, io.BytesIO(b"corrupt-pg-bytes"))

            old_created = datetime.now(timezone.utc) - timedelta(seconds=600)
            future_exp = (datetime.now(timezone.utc) + timedelta(seconds=300)).isoformat()
            past_exp = (datetime.now(timezone.utc) - timedelta(seconds=120)).isoformat()
            sha_dummy = hashlib.sha256(b"expected").hexdigest()

            db.add_all(
                [
                    DocumentVersion(
                        id=v_live_id,
                        document_id=d_live.id,
                        organization_id=org_id,
                        matter_id=matter_id,
                        version_label="v1",
                        filename="live.pdf",
                        storage_uri=f"local://{k_live}",
                        storage_backend="local",
                        object_key=k_live,
                        mime_type="application/pdf",
                        byte_size=100,
                        page_count=1,
                        sha256=sha_dummy,
                        is_active=False,
                        upload_status="staging",
                        processing_status="pending",
                        uploaded_by_user_id=user_id,
                        metadata_json={
                            "upload_lease": {
                                "owner_kind": "upload",
                                "owner_token": "live-tok",
                                "epoch": 1,
                                "expires_at": future_exp,
                            }
                        },
                        created_at=old_created,
                    ),
                    DocumentVersion(
                        id=v_corr_id,
                        document_id=d_corrupt.id,
                        organization_id=org_id,
                        matter_id=matter_id,
                        version_label="v1",
                        filename="corrupt.pdf",
                        storage_uri=f"local://{k_corr}",
                        storage_backend="local",
                        object_key=k_corr,
                        mime_type="application/pdf",
                        byte_size=100,
                        page_count=1,
                        sha256=sha_dummy,
                        is_active=False,
                        upload_status="staging",
                        processing_status="pending",
                        uploaded_by_user_id=user_id,
                        metadata_json={
                            "upload_lease": {
                                "owner_kind": "upload",
                                "owner_token": "expired-pg-tok",
                                "epoch": 1,
                                "expires_at": past_exp,
                            }
                        },
                        created_at=old_created,
                    ),
                ]
            )
            db.commit()
            assert renew_upload_lease(db, version_id=v_live_id, owner_token="live-tok", lease_ttl_seconds=600) is True

        in_verify = threading.Event()
        release = threading.Event()
        del_lock = threading.Lock()
        del_calls: list[str] = []

        class _PgRaceStorage(ObjectStorageBackend):
            backend_name = "local"

            def put_object(self, object_key, stream, *, content_type="application/pdf", expected_sha256=None):
                return pg_storage.put_object(object_key, stream, content_type=content_type, expected_sha256=expected_sha256)

            def open_object(self, object_key, *, expected_sha256=None):
                return pg_storage.open_object(object_key, expected_sha256=expected_sha256)

            def delete_object(self, object_key):
                with del_lock:
                    del_calls.append(object_key)
                return pg_storage.delete_object(object_key)

            def object_exists(self, object_key):
                return pg_storage.object_exists(object_key)

            def verify_object(self, object_key, expected_sha256):
                in_verify.set()
                assert release.wait(timeout=10)
                return pg_storage.verify_object(object_key, expected_sha256)

            def get_object_metadata(self, object_key):
                return pg_storage.get_object_metadata(object_key)

        out: list = []

        def _pg_worker(tag: str) -> None:
            with app.state.session_factory() as s:
                out.append((tag, reconcile_staging_uploads(s, storage=_PgRaceStorage(), min_age_seconds=300, organization_id=org_id)))

        t1 = threading.Thread(target=_pg_worker, args=("w1",))
        t1.start()
        assert in_verify.wait(timeout=10)
        t2 = threading.Thread(target=_pg_worker, args=("w2",))
        t2.start()
        t2.join(timeout=10)
        release.set()
        t1.join(timeout=10)

        rep_pg = dict(out)
        assert rep_pg["w1"].skipped_active_lease == 1 and rep_pg["w2"].skipped_active_lease == 1
        assert rep_pg["w1"].cleaned_corrupt == 1 and rep_pg["w2"].cleaned_corrupt == 0
        assert rep_pg["w2"].skipped_claimed == 1
        assert del_calls == [k_corr]
        assert not pg_storage.object_exists(k_corr)

        with app.state.session_factory() as db:
            assert db.scalar(select(DocumentVersion.upload_status).where(DocumentVersion.id == v_live_id)) == "staging"
            assert db.scalar(select(DocumentVersion.upload_status).where(DocumentVersion.id == v_corr_id)) == "failed"
            # Attempting heartbeat revival with expired/corrupt upload token after failure returns False on PostgreSQL
            assert renew_upload_lease(db, version_id=v_corr_id, owner_token="expired-pg-tok") is False
            # Expected-epoch check on active PostgreSQL upload lease succeeds on matching epoch and rejects stale epoch
            live_ver = db.scalar(select(DocumentVersion).where(DocumentVersion.id == v_live_id))
            assert live_ver is not None
            live_epoch = int(live_ver.metadata_json["upload_lease"]["epoch"])
            assert renew_upload_lease(db, version_id=v_live_id, owner_token="live-tok", expected_epoch=live_epoch) is True
            assert renew_upload_lease(db, version_id=v_live_id, owner_token="live-tok", expected_epoch=live_epoch) is False
    finally:
        cleanup_engine = create_db_engine(pg_url)
        try:
            _cleanup_postgres_entities(cleanup_engine, org_ids=created_orgs, user_ids=created_users)
        finally:
            cleanup_engine.dispose()


def test_sec15_postgres_versioning_duplicates_and_archive(tmp_path: pathlib.Path) -> None:
    """Verify PostgreSQL Phase 2A.4 version uploads, duplicate policy, archive freeze, and concurrent version race."""
    import concurrent.futures
    import pymupdf

    pg_url = _require_postgres_url()
    run_id = uuid.uuid4().hex[:10]
    storage_root = tmp_path / f"pg_ver_{run_id}"
    rt = RuntimeConfig(
        env="test",
        demo_mode=False,
        database_url=pg_url,
        session_secret=f"pg-ver-secret-{run_id}-0123456789abcdef",
        session_ttl_hours=24,
        cookie_secure=False,
        cors_origins=("http://localhost:8501",),
        api_host="127.0.0.1",
        api_port=8000,
        storage_backend="local",
        storage_root=storage_root,
    )

    def _pdf(txt: str) -> bytes:
        d = pymupdf.open()
        p = d.new_page()
        p.insert_text((72, 72), f"{txt} {run_id}")
        b = d.tobytes()
        d.close()
        return b

    app = create_app(runtime_config=rt, auto_migrate=True)
    created_orgs: list[str] = []
    created_users: list[str] = []

    try:
        with TestClient(app) as client:
            reg = client.post(
                "/api/v1/auth/register",
                json={
                    "email": f"pg_ver_{run_id}@lex.example",
                    "password": "StrongLegalPassword!2026",
                    "full_name": "PG Version Owner",
                    "organization_name": f"PG Version Org {run_id}",
                },
            )
            assert reg.status_code == 201, reg.text
            body = reg.json()
            org_id = body["organizations"][0]["id"]
            created_orgs.append(org_id)
            created_users.append(body["user"]["id"])
            hdr = {"Authorization": f"Bearer {body['access_token']}"}
            matter_id = client.post(
                "/api/v1/matters",
                json={"organization_id": org_id, "matter_code": f"PGV-{run_id}", "title": "PG Version Matter"},
                headers=hdr,
            ).json()["id"]

            b1, b2, b3 = _pdf("PG v1"), _pdf("PG v2"), _pdf("PG v3")
            r1 = client.post(
                f"/api/v1/matters/{matter_id}/documents/upload",
                files={"file": ("pg_v1.pdf", b1, "application/pdf")},
                headers=hdr,
            )
            assert r1.status_code == 201
            doc_id = r1.json()["document_id"]
            v1_id = r1.json()["version_id"]

            # Duplicate rejected by default, permitted with allow_duplicate=true
            assert (
                client.post(
                    f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/upload",
                    files={"file": ("dup.pdf", b1, "application/pdf")},
                    headers=hdr,
                ).status_code
                == 409
            )
            dup_ok = client.post(
                f"/api/v1/matters/{matter_id}/documents/upload",
                data={"allow_duplicate": "true"},
                files={"file": ("dup_ok.pdf", b1, "application/pdf")},
                headers=hdr,
            )
            assert dup_ok.status_code == 201
            assert dup_ok.json()["duplicate_of_version_id"] == v1_id

            # Concurrent version uploads on PostgreSQL produce distinct labels & 1 active version
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                f2 = pool.submit(
                    client.post,
                    f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/upload",
                    files={"file": ("pg_v2.pdf", b2, "application/pdf")},
                    headers=hdr,
                )
                f3 = pool.submit(
                    client.post,
                    f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/upload",
                    files={"file": ("pg_v3.pdf", b3, "application/pdf")},
                    headers=hdr,
                )
                res2, res3 = f2.result(timeout=15), f3.result(timeout=15)
            assert res2.status_code == 201 and res3.status_code == 201
            assert {res2.json()["version_label"], res3.json()["version_label"]} == {"v2", "v3"}

            vers = client.get(f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions", headers=hdr).json()
            assert len(vers) == 3
            assert len([v for v in vers if v["is_active"]]) == 1

            # Archive freezes new uploads while keeping historical downloads readable
            arch = client.post(f"/api/v1/matters/{matter_id}/documents/{doc_id}/archive", headers=hdr)
            assert arch.status_code == 200 and arch.json()["lifecycle_state"] == "archived"
            assert (
                client.post(
                    f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/upload",
                    files={"file": ("pg_v4.pdf", _pdf("PG v4"), "application/pdf")},
                    headers=hdr,
                ).status_code
                == 409
            )
            assert client.get(f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{v1_id}/download", headers=hdr).content == b1

        # PostgreSQL DB constraint checks for migration 0005 (version_number & fk_doc_versions_scoped_revision)
        pg_engine = create_db_engine(pg_url)
        try:
            with pg_engine.connect() as conn:
                nums = conn.execute(
                    text("SELECT version_number FROM document_versions WHERE document_id = :doc ORDER BY version_number"),
                    {"doc": doc_id},
                ).scalars().all()
                assert nums == [1, 2, 3]

                other_doc_id = dup_ok.json()["document_id"]
                other_ver_id = dup_ok.json()["version_id"]

                # Duplicate version_number on same document rejected by uq_doc_version_doc_number
                with pytest.raises(IntegrityError):
                    conn.execute(
                        text(
                            "INSERT INTO document_versions "
                            "(id, document_id, organization_id, matter_id, version_label, version_number, filename, storage_uri, sha256, is_active, metadata_json, created_at) "
                            "VALUES (:id, :doc, :org, :mat, 'v-dupnum', 2, 'x.pdf', 'vault://m/x.pdf', :sha, FALSE, '{}'::jsonb, NOW())"
                        ),
                        {"id": f"pg-dupnum-{run_id}", "doc": doc_id, "org": org_id, "mat": matter_id, "sha": hashlib.sha256(b"d").hexdigest()},
                    )
                    conn.commit()
                conn.rollback()

                # version_number <= 0 rejected by ck_doc_versions_version_number_pos
                with pytest.raises(IntegrityError):
                    conn.execute(
                        text(
                            "INSERT INTO document_versions "
                            "(id, document_id, organization_id, matter_id, version_label, version_number, filename, storage_uri, sha256, is_active, metadata_json, created_at) "
                            "VALUES (:id, :doc, :org, :mat, 'v0', 0, 'x.pdf', 'vault://m/x.pdf', :sha, FALSE, '{}'::jsonb, NOW())"
                        ),
                        {"id": f"pg-zero-{run_id}", "doc": doc_id, "org": org_id, "mat": matter_id, "sha": hashlib.sha256(b"z").hexdigest()},
                    )
                    conn.commit()
                conn.rollback()

                # Cross-document revision_of_version_id rejected by fk_doc_versions_scoped_revision
                with pytest.raises(IntegrityError):
                    conn.execute(
                        text(
                            "INSERT INTO document_versions "
                            "(id, document_id, organization_id, matter_id, version_label, version_number, filename, storage_uri, sha256, is_active, revision_of_version_id, metadata_json, created_at) "
                            "VALUES (:id, :doc, :org, :mat, 'v9', 9, 'x.pdf', 'vault://m/x.pdf', :sha, FALSE, :other_v, '{}'::jsonb, NOW())"
                        ),
                        {"id": f"pg-xdoc-{run_id}", "doc": doc_id, "org": org_id, "mat": matter_id, "other_v": other_ver_id, "sha": hashlib.sha256(b"x").hexdigest()},
                    )
                    conn.commit()
                conn.rollback()

                # Self-referencing revision_of_version_id rejected by ck_doc_versions_no_self_revision
                self_id = f"pg-self-{run_id}"
                with pytest.raises(IntegrityError):
                    conn.execute(
                        text(
                            "INSERT INTO document_versions "
                            "(id, document_id, organization_id, matter_id, version_label, version_number, filename, storage_uri, sha256, is_active, revision_of_version_id, metadata_json, created_at) "
                            "VALUES (:id, :doc, :org, :mat, 'v10', 10, 's.pdf', 'vault://m/s.pdf', :sha, FALSE, :id, '{}'::jsonb, NOW())"
                        ),
                        {"id": self_id, "doc": doc_id, "org": org_id, "mat": matter_id, "sha": hashlib.sha256(b"s").hexdigest()},
                    )
                    conn.commit()
                conn.rollback()

                # Deleting referenced version sets only revision_of_version_id to NULL on PG
                v_ref_target = f"pg-rev-tgt-{run_id}"
                v_rev_child = f"pg-rev-chd-{run_id}"
                conn.execute(
                    text(
                        "INSERT INTO document_versions "
                        "(id, document_id, organization_id, matter_id, version_label, version_number, filename, storage_uri, sha256, is_active, metadata_json, created_at) "
                        "VALUES (:id, :doc, :org, :mat, 'v-tgt', 2, 't.pdf', 'vault://m/t.pdf', :sha, FALSE, '{}'::jsonb, NOW())"
                    ),
                    {"id": v_ref_target, "doc": other_doc_id, "org": org_id, "mat": matter_id, "sha": hashlib.sha256(b"t").hexdigest()},
                )
                conn.execute(
                    text(
                        "INSERT INTO document_versions "
                        "(id, document_id, organization_id, matter_id, version_label, version_number, filename, storage_uri, sha256, is_active, revision_of_version_id, metadata_json, created_at) "
                        "VALUES (:id, :doc, :org, :mat, 'v-chd', 3, 'c.pdf', 'vault://m/c.pdf', :sha, FALSE, :rev, '{}'::jsonb, NOW())"
                    ),
                    {"id": v_rev_child, "doc": other_doc_id, "org": org_id, "mat": matter_id, "rev": v_ref_target, "sha": hashlib.sha256(b"c").hexdigest()},
                )
                conn.commit()
                conn.execute(text("DELETE FROM document_versions WHERE id = :id"), {"id": v_ref_target})
                conn.commit()
                child_rev_after = conn.execute(
                    text("SELECT revision_of_version_id FROM document_versions WHERE id = :id"),
                    {"id": v_rev_child},
                ).scalar_one()
                assert child_rev_after is None
        finally:
            pg_engine.dispose()
    finally:
        cleanup_engine = create_db_engine(pg_url)
        try:
            _cleanup_postgres_entities(cleanup_engine, org_ids=created_orgs, user_ids=created_users)
        finally:
            cleanup_engine.dispose()


def test_sec16_postgres_processing_chunks_entities(tmp_path: pathlib.Path) -> None:
    """Verify PostgreSQL Phase 2B.4 async processing dispatch, worker execution, chunks, entities, and reuse guard."""
    import pymupdf
    from sqlalchemy import select

    from vaidh.db.models import DocumentChunk, DocumentEntity, ProcessingJob
    from vaidh.worker import run_next_processing_job

    pg_url = _require_postgres_url()
    run_id = uuid.uuid4().hex[:10]
    storage_root = tmp_path / f"pg_proc_{run_id}"
    rt = RuntimeConfig(
        env="test",
        demo_mode=False,
        database_url=pg_url,
        session_secret=f"pg-proc-secret-{run_id}-0123456789abcdef",
        session_ttl_hours=24,
        cookie_secure=False,
        cors_origins=("http://localhost:8501",),
        api_host="127.0.0.1",
        api_port=8000,
        storage_backend="local",
        storage_root=storage_root,
    )

    def _pdf(text_str: str) -> bytes:
        d = pymupdf.open()
        p = d.new_page()
        p.insert_text((72, 72), text_str)
        raw = d.tobytes()
        d.close()
        return raw

    app = create_app(runtime_config=rt, auto_migrate=True)
    created_orgs: list[str] = []
    created_users: list[str] = []
    try:
        with TestClient(app) as client:
            reg = client.post(
                "/api/v1/auth/register",
                json={
                    "email": f"pg_proc_{run_id}@lex.example",
                    "password": "StrongLegalPassword!2026",
                    "full_name": "PG Proc",
                    "organization_name": f"PG Proc Org {run_id}",
                },
            )
            assert reg.status_code == 201
            body = reg.json()
            org_id = body["organizations"][0]["id"]
            created_orgs.append(org_id)
            created_users.append(body["user"]["id"])
            hdr = {"Authorization": f"Bearer {body['access_token']}"}
            matter_id = client.post(
                "/api/v1/matters",
                json={"organization_id": org_id, "matter_code": f"PGP-{run_id}", "title": "PG Proc Matter"},
                headers=hdr,
            ).json()["id"]

            up = client.post(
                f"/api/v1/matters/{matter_id}/documents/upload",
                files={"file": ("proc.pdf", _pdf("Claim INR 250,000 dated 15 June 2026 under Section 74."), "application/pdf")},
                headers=hdr,
            )
            assert up.status_code == 201
            doc_id, ver_id = up.json()["document_id"], up.json()["version_id"]

            proc = client.post(
                f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{ver_id}/process",
                json={"language": "en", "force_ocr": False, "priority": 0},
                headers=hdr,
            )
            assert proc.status_code == 202, proc.text
            job_json = proc.json()
            job_id = job_json["job_id"]
            assert job_json["status"] == "queued"

            with app.state.session_factory() as wdb:
                wres = run_next_processing_job(
                    wdb,
                    storage=app.state.storage_backend,
                    runtime=rt,
                    worker_id=f"pg-sec16-{run_id}",
                )
                assert wres is not None and wres.job_id == job_id and wres.outcome == "completed"
                assert wres.status_response is not None
                assert wres.status_response.chunk_count >= 1
                assert wres.status_response.entity_count >= 3

            with app.state.session_factory() as chk_db:
                job_row = chk_db.get(ProcessingJob, job_id)
                assert job_row is not None and job_row.status == "completed"
                chunks = chk_db.scalars(
                    select(DocumentChunk).where(DocumentChunk.document_version_id == ver_id)
                ).all()
                entities = chk_db.scalars(
                    select(DocumentEntity).where(DocumentEntity.document_version_id == ver_id)
                ).all()
                assert len(chunks) == 1
                assert len(entities) >= 3
                assert all(
                    c.organization_id == org_id and c.matter_id == matter_id and c.document_id == doc_id
                    for c in chunks
                )
                assert all(
                    e.organization_id == org_id and e.matter_id == matter_id and e.document_id == doc_id
                    for e in entities
                )

            job_status_resp = client.get(
                f"/api/v1/matters/{matter_id}/processing-jobs/{job_id}",
                headers=hdr,
            )
            assert job_status_resp.status_code == 200
            assert job_status_resp.json()["status"] == "completed"

            ver_status_resp = client.get(
                f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{ver_id}/processing",
                headers=hdr,
            )
            assert ver_status_resp.status_code == 200
            pjson = ver_status_resp.json()
            assert pjson["processing_status"] == "completed"
            assert pjson["chunk_count"] == 1
            assert pjson["entity_count"] >= 3
            assert pjson["latest_job_id"] == job_id
            assert pjson["latest_job_status"] == "completed"

            # Re-dispatching an already-completed version rejects duplicate processing cleanly (409)
            again = client.post(
                f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{ver_id}/process",
                headers=hdr,
            )
            assert again.status_code == 409
            with app.state.session_factory() as chk_db:
                all_jobs = chk_db.scalars(
                    select(ProcessingJob).where(ProcessingJob.document_version_id == ver_id)
                ).all()
                assert len(all_jobs) == 1
    finally:
        cleanup_engine = create_db_engine(pg_url)
        try:
            _cleanup_postgres_entities(cleanup_engine, org_ids=created_orgs, user_ids=created_users)
        finally:
            cleanup_engine.dispose()


def test_sec17_postgres_processing_jobs_schema_constraints() -> None:
    """Verify PostgreSQL 16 Phase 2B.2 processing_jobs constraints, active partial index, parent FK & cascade."""
    pg_url = _require_postgres_url()
    run_migrations(pg_url, project_root=REPO_ROOT)

    run_id = uuid.uuid4().hex[:10]
    engine = create_db_engine(pg_url)
    org1, org2 = f"pg-pj-o1-{run_id}", f"pg-pj-o2-{run_id}"
    mat1, mat2 = f"pg-pj-m1-{run_id}", f"pg-pj-m2-{run_id}"
    doc1, doc2 = f"pg-pj-d1-{run_id}", f"pg-pj-d2-{run_id}"
    v1, v2, v_other = f"pg-pj-v1-{run_id}", f"pg-pj-v2-{run_id}", f"pg-pj-vo-{run_id}"
    sha = hashlib.sha256(f"pg-pj-{run_id}".encode("utf-8")).hexdigest()

    try:
        with engine.connect() as conn:
            conn.execute(
                text("INSERT INTO organizations (id, slug, name, is_demo, created_at) VALUES (:o1, :o1, :o1, FALSE, NOW()), (:o2, :o2, :o2, FALSE, NOW())"),
                {"o1": org1, "o2": org2},
            )
            conn.execute(
                text(
                    "INSERT INTO matters (id, organization_id, matter_code, title, status, is_demo, created_at, updated_at) "
                    "VALUES (:m1, :o1, :m1, 'M1', 'active', FALSE, NOW(), NOW()), (:m2, :o2, :m2, 'M2', 'active', FALSE, NOW(), NOW())"
                ),
                {"m1": mat1, "o1": org1, "m2": mat2, "o2": org2},
            )
            conn.execute(
                text(
                    "INSERT INTO documents (id, organization_id, matter_id, document_key, title, document_type, created_at, updated_at) "
                    "VALUES (:d1, :o1, :m1, :d1, 'D1', 'petition', NOW(), NOW()), (:d2, :o2, :m2, :d2, 'D2', 'note', NOW(), NOW())"
                ),
                {"d1": doc1, "o1": org1, "m1": mat1, "d2": doc2, "o2": org2, "m2": mat2},
            )
            conn.execute(
                text(
                    "INSERT INTO document_versions "
                    "(id, document_id, organization_id, matter_id, version_label, version_number, filename, storage_uri, sha256, is_active, metadata_json, created_at) "
                    "VALUES "
                    "(:v1, :d1, :o1, :m1, 'v1', 1, 'v1.pdf', 'vault://m1/v1.pdf', :sha, FALSE, '{}'::jsonb, NOW()), "
                    "(:v2, :d1, :o1, :m1, 'v2', 2, 'v2.pdf', 'vault://m1/v2.pdf', :sha, TRUE, '{}'::jsonb, NOW()), "
                    "(:vo, :d2, :o2, :m2, 'v1', 1, 'vo.pdf', 'vault://m2/vo.pdf', :sha, TRUE, '{}'::jsonb, NOW())"
                ),
                {"v1": v1, "v2": v2, "vo": v_other, "d1": doc1, "d2": doc2, "o1": org1, "o2": org2, "m1": mat1, "m2": mat2, "sha": sha},
            )
            conn.commit()

            j_dlq = f"pg-jdlq-{run_id}"
            j_comp = f"pg-jcmp-{run_id}"
            j_q1 = f"pg-jq1-{run_id}"
            j_v2 = f"pg-jv2-{run_id}"
            conn.execute(
                text(
                    "INSERT INTO processing_jobs (id, organization_id, matter_id, document_id, document_version_id, status, attempt_count, max_attempts, available_at, queued_at) "
                    "VALUES "
                    "(:dlq, :o1, :m1, :d1, :v1, 'dead_letter', 3, 3, NOW(), NOW()), "
                    "(:cmp, :o1, :m1, :d1, :v1, 'completed', 1, 3, NOW(), NOW()), "
                    "(:q1, :o1, :m1, :d1, :v1, 'queued', 0, 3, NOW(), NOW()), "
                    "(:jv2, :o1, :m1, :d1, :v2, 'running', 1, 3, NOW(), NOW())"
                ),
                {"dlq": j_dlq, "cmp": j_comp, "q1": j_q1, "jv2": j_v2, "o1": org1, "m1": mat1, "d1": doc1, "v1": v1, "v2": v2},
            )
            conn.commit()

            # Duplicate active job on same version/type rejected by uq_proc_jobs_active_version_type
            with pytest.raises(IntegrityError):
                conn.execute(
                    text(
                        "INSERT INTO processing_jobs (id, organization_id, matter_id, document_id, document_version_id, status, available_at, queued_at) "
                        "VALUES (:id, :o1, :m1, :d1, :v1, 'running', NOW(), NOW())"
                    ),
                    {"id": f"pg-jdup-{run_id}", "o1": org1, "m1": mat1, "d1": doc1, "v1": v1},
                )
                conn.commit()
            conn.rollback()

            # Cross-version parent_job_id rejected by fk_proc_jobs_scoped_parent
            with pytest.raises(IntegrityError):
                conn.execute(
                    text(
                        "INSERT INTO processing_jobs (id, organization_id, matter_id, document_id, document_version_id, parent_job_id, status, available_at, queued_at) "
                        "VALUES (:id, :o1, :m1, :d1, :v1, :bad_p, 'completed', NOW(), NOW())"
                    ),
                    {"id": f"pg-jxp-{run_id}", "o1": org1, "m1": mat1, "d1": doc1, "v1": v1, "bad_p": j_v2},
                )
                conn.commit()
            conn.rollback()

            # Deleting parent job sets only parent_job_id = NULL via ON DELETE SET NULL (parent_job_id)
            j_child = f"pg-jch-{run_id}"
            conn.execute(
                text(
                    "INSERT INTO processing_jobs (id, organization_id, matter_id, document_id, document_version_id, parent_job_id, status, available_at, queued_at) "
                    "VALUES (:id, :o1, :m1, :d1, :v1, :p, 'completed', NOW(), NOW())"
                ),
                {"id": j_child, "o1": org1, "m1": mat1, "d1": doc1, "v1": v1, "p": j_dlq},
            )
            conn.commit()
            conn.execute(text("DELETE FROM processing_jobs WHERE id = :p"), {"p": j_dlq})
            conn.commit()
            assert (
                conn.execute(text("SELECT parent_job_id FROM processing_jobs WHERE id = :id"), {"id": j_child}).scalar_one()
                is None
            )

            # Deleting document_version cascades its processing_jobs cleanly
            conn.execute(text("DELETE FROM document_versions WHERE id = :v1"), {"v1": v1})
            conn.commit()
            assert (
                conn.execute(text("SELECT COUNT(*) FROM processing_jobs WHERE document_version_id = :v1"), {"v1": v1}).scalar_one()
                == 0
            )
    finally:
        try:
            _cleanup_postgres_entities(engine, org_ids=[org1, org2])
        finally:
            engine.dispose()


def test_sec18_postgres_worker_queue_concurrency_fencing_and_recovery(
    tmp_path: pathlib.Path,
) -> None:
    """SEC-18: Verify PG16 FOR UPDATE SKIP LOCKED worker claims, org concurrency cap, heartbeat, reaper, and retry."""
    from datetime import datetime, timedelta, timezone
    import io
    import pymupdf
    from sqlalchemy import select
    from sqlalchemy.orm import sessionmaker

    from vaidh.api.processing_service import _extract_proc_lease, renew_processing_lease
    from vaidh.db.models import Document, DocumentVersion, Matter, Organization, OrganizationMembership, ProcessingJob, User
    from vaidh.storage.base import StorageIntegrityError, generate_object_key
    from vaidh.worker import (
        JobParentScopeError,
        claim_next_processing_job,
        enqueue_processing_job,
        execute_claimed_processing_job,
        reap_expired_processing_jobs,
    )

    pg_url = _require_postgres_url()
    run_migrations(pg_url, project_root=REPO_ROOT)

    runtime = RuntimeConfig(
        env="test",
        demo_mode=False,
        database_url=pg_url,
        session_secret="test-sec18-pg-secret-0123456789abcdef",
        session_ttl_hours=24,
        cookie_secure=False,
        cors_origins=("http://localhost:8501",),
        api_host="127.0.0.1",
        api_port=8000,
        worker_id="pg-worker-main",
        max_concurrent_jobs_per_org=2,
        processing_job_max_attempts=3,
        processing_retry_base_delay_seconds=0.0,
        processing_retry_max_delay_seconds=0.0,
        processing_retry_jitter_ratio=0.0,
        processing_lease_ttl_seconds=30,
        processing_lease_heartbeat_seconds=10,
        storage_backend="local",
        storage_root=tmp_path / "pg_sec18_storage",
    )
    storage = LocalFilesystemStorage(runtime.storage_root)
    engine = create_db_engine(
        pg_url,
        pool_size=runtime.db_pool_size,
        max_overflow=runtime.db_max_overflow,
        pool_timeout=runtime.db_pool_timeout_seconds,
    )
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

    run_id = uuid.uuid4().hex[:10]
    org1 = f"pg-worg1-{run_id}"
    org2 = f"pg-worg2-{run_id}"
    u1 = f"pg-wu1-{run_id}"
    u2 = f"pg-wu2-{run_id}"

    def _pdf_bytes(text_val: str) -> bytes:
        pdf_doc = pymupdf.open()
        page = pdf_doc.new_page()
        page.insert_text((72, 72), text_val)
        raw = pdf_doc.tobytes()
        pdf_doc.close()
        return raw

    def _seed_version(db, *, org_id: str, user_id: str, matter_code: str, body: str) -> tuple[str, str, str]:
        m_id = f"pg-wm-{matter_code}-{run_id}"
        d_id = f"pg-wd-{matter_code}-{run_id}"
        v_id = f"pg-wv-{matter_code}-{run_id}"
        key = generate_object_key(
            organization_id=org_id,
            matter_id=m_id,
            document_id=d_id,
            version_id=v_id,
        )
        stored = storage.put_object(key, io.BytesIO(_pdf_bytes(body)))
        db.add(Matter(id=m_id, organization_id=org_id, matter_code=matter_code, title=matter_code, created_by_user_id=user_id))
        db.flush()
        db.add(Document(id=d_id, organization_id=org_id, matter_id=m_id, document_key=f"doc-{d_id[:16]}", document_type="contract", title=matter_code, lifecycle_state="active", created_by_user_id=user_id))
        db.flush()
        db.add(
            DocumentVersion(
                id=v_id,
                document_id=d_id,
                organization_id=org_id,
                matter_id=m_id,
                version_number=1,
                version_label="v1",
                filename="doc.pdf",
                sha256=stored.sha256,
                storage_uri=f"local://{key}",
                storage_backend="local",
                object_key=key,
                mime_type="application/pdf",
                byte_size=stored.byte_size,
                upload_status="stored",
                processing_status="pending",
                uploaded_by_user_id=user_id,
                created_at=datetime.now(timezone.utc),
            )
        )
        return m_id, d_id, v_id

    try:
        with SessionLocal() as db:
            db.add_all(
                [
                    Organization(id=org1, name=f"Worker Org1 {run_id}", slug=f"worg1-{run_id}"),
                    Organization(id=org2, name=f"Worker Org2 {run_id}", slug=f"worg2-{run_id}"),
                    User(id=u1, email=f"w1-{run_id}@example.test", full_name="Worker User 1", password_hash="argon2id-hash"),
                    User(id=u2, email=f"w2-{run_id}@example.test", full_name="Worker User 2", password_hash="argon2id-hash"),
                ]
            )
            db.flush()
            db.add_all(
                [
                    OrganizationMembership(organization_id=org1, user_id=u1, role="owner"),
                    OrganizationMembership(organization_id=org2, user_id=u2, role="owner"),
                ]
            )
            db.flush()

            org1_items = [
                _seed_version(db, org_id=org1, user_id=u1, matter_code=f"O1M{idx}", body=f"PG Org1 legal clause {idx} executed 2026-04-01.")
                for idx in range(1, 5)
            ]
            org2_item = _seed_version(db, org_id=org2, user_id=u2, matter_code="O2M1", body="PG Org2 legal clause 1 executed 2026-04-01.")
            db.commit()

            for m_id, d_id, v_id in org1_items:
                enqueue_processing_job(db, organization_id=org1, matter_id=m_id, document_id=d_id, version_id=v_id, requested_by_user_id=u1, runtime=runtime)
            enqueue_processing_job(db, organization_id=org2, matter_id=org2_item[0], document_id=org2_item[1], version_id=org2_item[2], requested_by_user_id=u2, runtime=runtime)

        # 1. Race 6 parallel claimers across 2 orgs (org1 has 4 queued, cap=2; org2 has 1 queued)
        barrier = threading.Barrier(6)

        def _claim_worker(idx: int):
            barrier.wait(timeout=10.0)
            with SessionLocal() as wdb:
                return claim_next_processing_job(wdb, runtime=runtime, worker_id=f"pg-w-{idx}")

        with ThreadPoolExecutor(max_workers=6) as pool:
            claimed_all = [c for c in list(pool.map(_claim_worker, range(6))) if c is not None]

        claimed_ids = [c.job_id for c in claimed_all]
        assert len(claimed_ids) == len(set(claimed_ids)), "SKIP LOCKED must never double-claim a job"
        org1_claimed = [c for c in claimed_all if c.organization_id == org1]
        org2_claimed = [c for c in claimed_all if c.organization_id == org2]
        assert len(org1_claimed) <= 2, f"Org1 exceeded concurrency cap: {len(org1_claimed)}"
        assert len(org2_claimed) <= 1
        assert len(claimed_all) >= 2

        # 2. Verify unified lease heartbeat renewal updates BOTH job and version on PostgreSQL
        sample = claimed_all[0]
        renewed = renew_processing_lease(
            engine,
            version_id=sample.document_version_id,
            owner_token=sample.lease_token,
            expected_epoch=sample.lease_epoch,
            lease_ttl_seconds=30,
            job_id=sample.job_id,
            worker_id=sample.worker_id,
        )
        assert renewed is True
        # Late heartbeat past lease_expires_at must NOT resurrect expired PG lease
        late_renewed = renew_processing_lease(
            engine,
            version_id=sample.document_version_id,
            owner_token=sample.lease_token,
            expected_epoch=sample.lease_epoch + 1,
            lease_ttl_seconds=30,
            now=sample.lease_expires_at + timedelta(seconds=60),
            job_id=sample.job_id,
            worker_id=sample.worker_id,
        )
        assert late_renewed is False
        with SessionLocal() as chk_db:
            j_chk = chk_db.get(ProcessingJob, sample.job_id)
            v_chk = chk_db.get(DocumentVersion, sample.document_version_id)
            assert j_chk is not None and v_chk is not None
            assert int(j_chk.lease_epoch) == sample.lease_epoch + 1
            assert int(_extract_proc_lease(v_chk)["epoch"]) == sample.lease_epoch + 1

        # Complete currently claimed jobs, then claim & complete remaining queued jobs
        for c in claimed_all:
            updated_c = c
            if c.job_id == sample.job_id:
                updated_c = type(c)(**{**c.__dict__, "lease_epoch": c.lease_epoch + 1})
            with SessionLocal() as edb:
                res = execute_claimed_processing_job(edb, updated_c, storage=storage, runtime=runtime)
                assert res.outcome == "completed"
                v_done = edb.get(DocumentVersion, updated_c.document_version_id)
                j_done = edb.get(ProcessingJob, updated_c.job_id)
                assert v_done is not None and j_done is not None
                assert j_done.lease_token is None and j_done.lease_expires_at is None
                assert _extract_proc_lease(v_done)["expires_at"] is None

        while True:
            with SessionLocal() as edb:
                c = claim_next_processing_job(edb, runtime=runtime, worker_id="pg-drain")
                if c is None:
                    break
                res = execute_claimed_processing_job(edb, c, storage=storage, runtime=runtime)
                assert res.outcome == "completed"

        # 3. Concurrent reaper test + stale worker fencing + permanent dead-letter + parent_job_id retry
        with SessionLocal() as db:
            m_rec, d_rec, v_rec = _seed_version(db, org_id=org1, user_id=u1, matter_code="RECOVER", body="PG recovery text executed 2026-04-02.")
            db.commit()
            t_claim = datetime.now(timezone.utc)
            rec_job = enqueue_processing_job(db, organization_id=org1, matter_id=m_rec, document_id=d_rec, version_id=v_rec, requested_by_user_id=u1, runtime=runtime, clock=lambda: t_claim)
            stale_claim = claim_next_processing_job(db, runtime=runtime, worker_id="pg-stale", clock=lambda: t_claim)
            assert stale_claim is not None

        t_expired = t_claim + timedelta(seconds=60)
        reap_barrier = threading.Barrier(2)

        def _reap_once(_idx: int):
            reap_barrier.wait(timeout=10.0)
            with SessionLocal() as rdb:
                return reap_expired_processing_jobs(rdb, runtime=runtime, clock=lambda: t_expired)

        with ThreadPoolExecutor(max_workers=2) as pool:
            reports = list(pool.map(_reap_once, range(2)))

        assert sum(r.requeued_count for r in reports) == 1

        # Stale worker tries executing after reaper reclaimed its lease -> fenced cleanly
        with SessionLocal() as sdb:
            stale_res = execute_claimed_processing_job(sdb, stale_claim, storage=storage, runtime=runtime, clock=lambda: t_expired)
            assert stale_res.outcome == "lease_lost"

        # Next attempt fails permanently with StorageIntegrityError -> dead_letter, then parent_job_id retry succeeds
        class _PermIntegrityFail:
            def extract_pages(self, **kwargs):
                raise StorageIntegrityError("PG integrity mismatch test")

        with SessionLocal() as fdb:
            c_fail = claim_next_processing_job(fdb, runtime=runtime, worker_id="pg-fail", clock=lambda: t_expired)
            assert c_fail is not None
            dlq_res = execute_claimed_processing_job(
                fdb,
                c_fail,
                storage=storage,
                runtime=runtime,
                pdf_extractor_factory=_PermIntegrityFail,
                clock=lambda: t_expired,
            )
            assert dlq_res.outcome == "dead_letter"

            # Cross-org/version parent_job_id rejected against a fresh stored pending version in org2
            m_o2p, d_o2p, v_o2p = _seed_version(
                fdb,
                org_id=org2,
                user_id=u2,
                matter_code="O2PEND",
                body="PG Org2 pending version for cross-org parent_job_id rejection.",
            )
            fdb.commit()

            with pytest.raises(JobParentScopeError):
                enqueue_processing_job(
                    fdb,
                    organization_id=org2,
                    matter_id=m_o2p,
                    document_id=d_o2p,
                    version_id=v_o2p,
                    parent_job_id=rec_job.id,
                    runtime=runtime,
                )

            v_pend_after = fdb.get(DocumentVersion, v_o2p)
            assert v_pend_after is not None
            assert v_pend_after.processing_status == "pending"
            assert (
                fdb.scalar(select(ProcessingJob).where(ProcessingJob.document_version_id == v_o2p))
                is None
            )

            retry_job = enqueue_processing_job(
                fdb,
                organization_id=org1,
                matter_id=m_rec,
                document_id=d_rec,
                version_id=v_rec,
                parent_job_id=rec_job.id,
                runtime=runtime,
                clock=lambda: t_expired + timedelta(seconds=1),
            )
            c_ok = claim_next_processing_job(fdb, runtime=runtime, worker_id="pg-final", clock=lambda: t_expired + timedelta(seconds=2))
            assert c_ok is not None and c_ok.job_id == retry_job.id
            ok_res = execute_claimed_processing_job(fdb, c_ok, storage=storage, runtime=runtime, clock=lambda: t_expired + timedelta(seconds=2))
            assert ok_res.outcome == "completed"
    finally:
        try:
            _cleanup_postgres_entities(engine, org_ids=[org1, org2])
        finally:
            engine.dispose()


def test_sec19_postgres_async_processing_api_concurrency_and_isolation(
    tmp_path: pathlib.Path,
) -> None:
    """SEC-19: Verify live PG16 async dispatch 202, concurrent duplicate 409, isolation, manual retry, and rollback."""
    import pymupdf
    from sqlalchemy import select
    from sqlalchemy.orm import sessionmaker

    from vaidh.db.models import ProcessingJob
    from vaidh.storage.base import StorageIOError
    from vaidh.worker import run_next_processing_job

    pg_url = _require_postgres_url()
    run_migrations(pg_url, project_root=REPO_ROOT)

    rt = RuntimeConfig(
        env="test",
        demo_mode=False,
        database_url=pg_url,
        session_secret="test-sec19-async-api-pg-secret-0123456789abcdef",
        session_ttl_hours=24,
        cookie_secure=False,
        cors_origins=("http://localhost:8501",),
        api_host="127.0.0.1",
        api_port=8000,
        processing_job_max_attempts=1,
        processing_rate_limit_max_attempts=100,
        storage_backend="local",
        storage_root=tmp_path / "pg_sec19_storage",
    )
    app = create_app(runtime_config=rt, auto_migrate=False)
    run_id = uuid.uuid4().hex[:10]
    created_org_ids: list[str] = []
    created_user_ids: list[str] = []

    def _pdf(txt: str) -> bytes:
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 72), txt)
        out = doc.tobytes()
        doc.close()
        return out

    try:
        with TestClient(app) as client:
            r_a = client.post(
                "/api/v1/auth/register",
                json={
                    "email": f"sec19-a-{run_id}@lex.example",
                    "password": "StrongLegalPassword!2026",
                    "full_name": "SEC19 User A",
                    "organization_name": f"SEC19 Org A {run_id}",
                },
            )
            assert r_a.status_code == 201, r_a.text
            org_a = r_a.json()["organizations"][0]["id"]
            created_org_ids.append(org_a)
            created_user_ids.append(r_a.json()["user"]["id"])
            hdr_a = {"Authorization": f"Bearer {r_a.json()['access_token']}"}

            r_b = client.post(
                "/api/v1/auth/register",
                json={
                    "email": f"sec19-b-{run_id}@lex.example",
                    "password": "StrongLegalPassword!2026",
                    "full_name": "SEC19 User B",
                    "organization_name": f"SEC19 Org B {run_id}",
                },
            )
            assert r_b.status_code == 201, r_b.text
            org_b = r_b.json()["organizations"][0]["id"]
            created_org_ids.append(org_b)
            created_user_ids.append(r_b.json()["user"]["id"])
            hdr_b = {"Authorization": f"Bearer {r_b.json()['access_token']}"}

            m_a = client.post(
                "/api/v1/matters",
                json={"organization_id": org_a, "matter_code": f"S19A-{run_id}", "title": "SEC19 Matter A"},
                headers=hdr_a,
            ).json()["id"]
            m_b = client.post(
                "/api/v1/matters",
                json={"organization_id": org_b, "matter_code": f"S19B-{run_id}", "title": "SEC19 Matter B"},
                headers=hdr_b,
            ).json()["id"]

            up_a = client.post(
                f"/api/v1/matters/{m_a}/documents/upload",
                files={"file": ("sec19.pdf", _pdf("SEC19 PG16 Contract INR 500000 dated 01 August 2026."), "application/pdf")},
                headers=hdr_a,
            )
            assert up_a.status_code == 201
            d_a, v_a = up_a.json()["document_id"], up_a.json()["version_id"]

            # 1. Concurrent API dispatch of the same version across parallel HTTP requests
            barrier = threading.Barrier(4)

            def _concurrent_dispatch(_idx: int):
                barrier.wait(timeout=10.0)
                return client.post(
                    f"/api/v1/matters/{m_a}/documents/{d_a}/versions/{v_a}/process",
                    headers=hdr_a,
                )

            with ThreadPoolExecutor(max_workers=4) as pool:
                responses = list(pool.map(_concurrent_dispatch, range(4)))

            codes = sorted(r.status_code for r in responses)
            assert codes == [202, 409, 409, 409], f"Expected single 202 + three 409 conflicts, got {codes}"
            job_a_id = next(r.json()["job_id"] for r in responses if r.status_code == 202)

            # 2. Persistence across a separate DB session + cross-tenant job isolation
            fresh_engine = create_db_engine(pg_url)
            FreshSession = sessionmaker(bind=fresh_engine, autoflush=False, autocommit=False, expire_on_commit=False)
            try:
                with FreshSession() as fdb:
                    row = fdb.get(ProcessingJob, job_a_id)
                    assert row is not None and row.status == "queued" and row.organization_id == org_a

                assert client.get(f"/api/v1/matters/{m_a}/processing-jobs/{job_a_id}", headers=hdr_b).status_code == 403
                assert client.get(f"/api/v1/matters/{m_b}/processing-jobs/{job_a_id}", headers=hdr_b).status_code == 404

                # 3. Drive job_a_id to dead_letter via worker, then race 4 concurrent manual retries -> single 202 child
                class _FailPGIO:
                    def extract_pages(self, **kwargs):
                        raise StorageIOError("PG16 transient fault")

                with FreshSession() as wdb:
                    dlq = run_next_processing_job(
                        wdb,
                        storage=app.state.storage_backend,
                        runtime=rt,
                        worker_id="pg-sec19-w1",
                        pdf_extractor_factory=_FailPGIO,
                    )
                    assert dlq is not None and dlq.job_id == job_a_id and dlq.outcome == "dead_letter"

                retry_barrier = threading.Barrier(4)

                def _concurrent_manual_retry(_idx: int):
                    retry_barrier.wait(timeout=10.0)
                    return client.post(f"/api/v1/matters/{m_a}/processing-jobs/{job_a_id}/retry", headers=hdr_a)

                with ThreadPoolExecutor(max_workers=4) as pool:
                    retry_responses = list(pool.map(_concurrent_manual_retry, range(4)))

                retry_codes = sorted(r.status_code for r in retry_responses)
                assert retry_codes == [202, 409, 409, 409], f"Expected single 202 manual retry + three 409 conflicts, got {retry_codes}"
                retry_win = next(r.json() for r in retry_responses if r.status_code == 202)
                retry_job_id = retry_win["job_id"]
                assert retry_win["parent_job_id"] == job_a_id
                assert retry_win["attempt_count"] == 0

                with FreshSession() as wdb:
                    ok = run_next_processing_job(wdb, storage=app.state.storage_backend, runtime=rt, worker_id="pg-sec19-w2")
                    assert ok is not None and ok.job_id == retry_job_id and ok.outcome == "completed"

                # 4. Rollback safety on failed dispatch (invalid language does not insert partial ProcessingJob)
                up_bad = client.post(
                    f"/api/v1/matters/{m_a}/documents/upload",
                    files={"file": ("sec19_rb.pdf", _pdf("Rollback check PDF."), "application/pdf")},
                    headers=hdr_a,
                )
                d_rb, v_rb = up_bad.json()["document_id"], up_bad.json()["version_id"]
                bad_disp = client.post(
                    f"/api/v1/matters/{m_a}/documents/{d_rb}/versions/{v_rb}/process",
                    json={"language": "de"},
                    headers=hdr_a,
                )
                assert bad_disp.status_code == 422
                with FreshSession() as chk_db:
                    assert chk_db.scalar(select(ProcessingJob).where(ProcessingJob.document_version_id == v_rb)) is None
                    assert chk_db.get(ProcessingJob, job_a_id).status == "dead_letter"
                    assert chk_db.get(ProcessingJob, retry_job_id).status == "completed"
            finally:
                fresh_engine.dispose()
    finally:
        cleanup_engine = create_db_engine(pg_url)
        try:
            _cleanup_postgres_entities(cleanup_engine, org_ids=created_org_ids, user_ids=created_user_ids)
        finally:
            cleanup_engine.dispose()



