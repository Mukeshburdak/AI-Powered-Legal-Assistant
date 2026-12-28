"""Phase 2A.2 tests: Migration 0004 lifecycle, legacy data compatibility, & DB ownership constraints."""

from __future__ import annotations

import hashlib
import os
import pathlib
import subprocess
import sys
from datetime import datetime, timezone

import pytest
from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from sqlalchemy import inspect, select, text
from sqlalchemy.exc import DBAPIError, IntegrityError

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from vaidh.db.models import (
    Citation,
    Document,
    DocumentChunk,
    DocumentEntity,
    DocumentVersion,
)
from vaidh.db.session import create_db_engine, create_session_factory


def _alembic_cfg(db_url: str) -> AlembicConfig:
    cfg = AlembicConfig(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "alembic"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    cfg.attributes["database_url"] = db_url
    return cfg


def _seed_two_tenants_sql(conn) -> dict[str, str]:
    now = "2026-12-27T12:00:00Z"
    sha = hashlib.sha256(b"phase2a2-synthetic").hexdigest()
    conn.execute(
        text(
            "INSERT INTO users (id, email, full_name, password_hash, is_active, is_demo_user, created_at, updated_at) "
            "VALUES ('u-a', 'a@t.example', 'User A', '$argon2id$dummy', 1, 0, :ts, :ts), "
            "('u-b', 'b@t.example', 'User B', '$argon2id$dummy', 1, 0, :ts, :ts)"
        ),
        {"ts": now},
    )
    conn.execute(
        text("INSERT INTO organizations (id, slug, name, is_demo, created_at) VALUES ('org-a', 'org-a', 'Org A', 0, :ts), ('org-b', 'org-b', 'Org B', 0, :ts)"),
        {"ts": now},
    )
    conn.execute(
        text(
            "INSERT INTO matters (id, organization_id, matter_code, title, status, is_demo, created_at, updated_at) "
            "VALUES ('mat-a1', 'org-a', 'ma1', 'Matter A1', 'active', 0, :ts, :ts), "
            "('mat-a2', 'org-a', 'ma2', 'Matter A2', 'active', 0, :ts, :ts), "
            "('mat-b1', 'org-b', 'mb1', 'Matter B1', 'active', 0, :ts, :ts)"
        ),
        {"ts": now},
    )
    conn.execute(
        text(
            "INSERT INTO documents (id, organization_id, matter_id, document_key, title, document_type, active_version_id, created_at, updated_at) "
            "VALUES ('doc-a1', 'org-a', 'mat-a1', 'da1', 'Doc A1', 'petition', NULL, :ts, :ts), "
            "('doc-a1-dup', 'org-a', 'mat-a1', 'da1d', 'Doc A1 Dup', 'annex', NULL, :ts, :ts), "
            "('doc-a2', 'org-a', 'mat-a2', 'da2', 'Doc A2', 'reply', NULL, :ts, :ts), "
            "('doc-b1', 'org-b', 'mat-b1', 'db1', 'Doc B1', 'note', NULL, :ts, :ts)"
        ),
        {"ts": now},
    )
    conn.execute(
        text(
            "INSERT INTO document_versions "
            "(id, document_id, organization_id, matter_id, version_label, filename, storage_uri, sha256, is_active, extracted_text, metadata_json, created_at) "
            "VALUES "
            "('ver-a1', 'doc-a1', 'org-a', 'mat-a1', 'v1', 'a1.pdf', 'vault://mat-a1/a1.pdf', :sha, 1, 'Clause 74 amount INR 50000.', '{}', :ts), "
            "('ver-a1-dup', 'doc-a1-dup', 'org-a', 'mat-a1', 'v1', 'a1dup.pdf', 'vault://mat-a1/a1dup.pdf', :sha, 1, 'Clause 74 amount INR 50000.', '{}', :ts), "
            "('ver-a2', 'doc-a2', 'org-a', 'mat-a2', 'v1', 'a2.pdf', 'vault://mat-a2/a2.pdf', :sha, 1, 'Matter A2 response.', '{}', :ts), "
            "('ver-b1', 'doc-b1', 'org-b', 'mat-b1', 'v1', 'b1.pdf', 'vault://mat-b1/b1.pdf', :sha, 1, 'Matter B1 confidential.', '{}', :ts)"
        ),
        {"sha": sha, "ts": now},
    )
    conn.execute(text("UPDATE documents SET active_version_id = 'ver-a1' WHERE id = 'doc-a1'"))
    conn.execute(
        text(
            "INSERT INTO citations (id, citation_key, organization_id, matter_id, document_id, document_version_id, page, offset_start, offset_end, quoted_text, created_at) "
            "VALUES ('cit-1', 'legacy-cit-a1', 'org-a', 'mat-a1', 'doc-a1', 'ver-a1', 1, 0, 9, 'Clause 74', :ts)"
        ),
        {"ts": now},
    )
    return {"sha": sha}


def test_01_to_05_upgrade_downgrade_legacy_preservation_and_defaults(tmp_path: pathlib.Path) -> None:
    """Covers tests 1–5: 0003->0004 upgrade, 0004->0003->0004 cycle, legacy rows, citations & defaults."""
    db_file = tmp_path / "m0004_cycle.sqlite3"
    db_url = f"sqlite+pysqlite:///{db_file.as_posix()}"
    cfg = _alembic_cfg(db_url)

    # 1. Start at 0003 and seed pre-0004 documents, versions, and citations
    alembic_command.upgrade(cfg, "0003_active_version_ownership")
    eng = create_db_engine(db_url)
    with eng.begin() as conn:
        _seed_two_tenants_sql(conn)
    eng.dispose()

    # Upgrade 0003 -> 0004
    alembic_command.upgrade(cfg, "0004_phase2a_persistent_docs")

    eng = create_db_engine(db_url)
    insp = inspect(eng)
    assert "document_chunks" in set(insp.get_table_names())
    assert "document_entities" in set(insp.get_table_names())

    with eng.connect() as conn:
        # 3 & 5: Legacy document & version rows remain readable at 0004 with exact Phase 2A.2 defaults
        doc_row = conn.execute(
            text("SELECT lifecycle_state, archived_at, archived_by_user_id FROM documents WHERE id = 'doc-a1'")
        ).mappings().one()
        assert doc_row["lifecycle_state"] == "active"
        assert doc_row["archived_at"] is None
        assert doc_row["archived_by_user_id"] is None

        ver_rows = conn.execute(
            text(
                "SELECT storage_backend, object_key, mime_type, byte_size, page_count, "
                "upload_status, processing_status, processing_error, processed_at, "
                "uploaded_by_user_id, duplicate_of_version_id FROM document_versions ORDER BY id"
            )
        ).mappings().all()
        assert len(ver_rows) == 4
        for v in ver_rows:
            assert v["storage_backend"] == "local"
            assert v["object_key"] is None
            assert v["mime_type"] == "application/pdf"
            assert v["byte_size"] is None
            assert v["page_count"] is None
            assert v["upload_status"] == "stored"
            assert v["processing_status"] == "pending"
            assert v["processing_error"] is None
            assert v["processed_at"] is None
            assert v["uploaded_by_user_id"] is None
            assert v["duplicate_of_version_id"] is None

        # 4: Legacy citation preserved cleanly
        cit_row = conn.execute(
            text("SELECT quoted_text, document_version_id FROM citations WHERE citation_key = 'legacy-cit-a1'")
        ).mappings().one()
        assert cit_row["quoted_text"] == "Clause 74"
        assert cit_row["document_version_id"] == "ver-a1"

        # 0003 active-version integrity triggers still active after 0004 in-place upgrade
        with pytest.raises(DBAPIError, match="active_version_id"):
            conn.execute(text("UPDATE documents SET active_version_id = 'ver-b1' WHERE id = 'doc-a1'"))
        conn.rollback()
    eng.dispose()

    # 2. Downgrade 0004 -> 0003 preserves existing records & restores 0003 triggers cleanly, then re-upgrade 0004
    alembic_command.downgrade(cfg, "0003_active_version_ownership")
    eng = create_db_engine(db_url)
    tables_0003 = set(inspect(eng).get_table_names())
    assert "document_chunks" not in tables_0003
    assert "document_entities" not in tables_0003
    with eng.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM document_versions")).scalar_one() == 4
        assert conn.execute(text("SELECT quoted_text FROM citations WHERE citation_key = 'legacy-cit-a1'")).scalar_one() == "Clause 74"
        # Verify 0003 ownership trigger & single-active partial index survived downgrade rebuild!
        with pytest.raises(DBAPIError, match="active_version_id"):
            conn.execute(text("UPDATE documents SET active_version_id = 'ver-b1' WHERE id = 'doc-a1'"))
        conn.rollback()
        with pytest.raises(IntegrityError):
            conn.execute(
                text(
                    "INSERT INTO document_versions "
                    "(id, document_id, organization_id, matter_id, version_label, filename, storage_uri, sha256, is_active, metadata_json, created_at) "
                    "VALUES ('v-bad-act', 'doc-a1', 'org-a', 'mat-a1', 'v99', 'x.pdf', 'vault://m/x.pdf', 'a', 1, '{}', '2026-12-27T12:00:00Z')"
                )
            )
        conn.rollback()
    eng.dispose()

    alembic_command.upgrade(cfg, "head")
    eng = create_db_engine(db_url)
    assert {"document_chunks", "document_entities"}.issubset(set(inspect(eng).get_table_names()))
    SessionLocal = create_session_factory(eng)
    with SessionLocal() as db:
        doc = db.scalar(select(Document).where(Document.id == "doc-a1"))
        assert doc is not None and doc.lifecycle_state == "active"
        versions = db.scalars(select(DocumentVersion).order_by(DocumentVersion.id)).all()
        assert len(versions) == 4
        assert all(v.version_number == 1 for v in versions)
    eng.dispose()


def test_06_to_10_chunk_ownership_and_uniqueness(tmp_path: pathlib.Path) -> None:
    """Covers tests 6–10: valid chunk, duplicate chunk_index, cross-matter, cross-org, cross-doc mismatch."""
    db_file = tmp_path / "chunks.sqlite3"
    db_url = f"sqlite+pysqlite:///{db_file.as_posix()}"
    cfg = _alembic_cfg(db_url)
    alembic_command.upgrade(cfg, "head")

    eng = create_db_engine(db_url)
    with eng.begin() as conn:
        _seed_two_tenants_sql(conn)

    SessionLocal = create_session_factory(eng)
    with SessionLocal() as db:
        # 6: Valid chunk insert
        c0 = DocumentChunk(
            id="chk-0",
            organization_id="org-a",
            matter_id="mat-a1",
            document_id="doc-a1",
            document_version_id="ver-a1",
            chunk_index=0,
            page_start=1,
            page_end=1,
            offset_start=0,
            offset_end=26,
            text="Clause 74 amount INR 50000.",
            text_sha256=hashlib.sha256(b"Clause 74 amount INR 50000.").hexdigest(),
            extraction_method="native_pdf",
        )
        db.add(c0)
        db.commit()

        # 7: Duplicate (document_version_id, chunk_index) rejected
        db.add(
            DocumentChunk(
                id="chk-0-dup",
                organization_id="org-a",
                matter_id="mat-a1",
                document_id="doc-a1",
                document_version_id="ver-a1",
                chunk_index=0,
                page_start=1,
                page_end=1,
                offset_start=0,
                offset_end=10,
                text="Duplicate index chunk.",
                text_sha256="b" * 64,
                extraction_method="native_pdf",
            )
        )
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

        # 8: Cross-matter chunk rejected (doc-a1/ver-a1 belong to mat-a1, not mat-a2)
        db.add(
            DocumentChunk(
                id="chk-xmat",
                organization_id="org-a",
                matter_id="mat-a2",
                document_id="doc-a1",
                document_version_id="ver-a1",
                chunk_index=1,
                page_start=1,
                page_end=1,
                offset_start=0,
                offset_end=10,
                text="Cross matter chunk.",
                text_sha256="c" * 64,
                extraction_method="native_pdf",
            )
        )
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

        # 9: Cross-organization chunk rejected
        db.add(
            DocumentChunk(
                id="chk-xorg",
                organization_id="org-b",
                matter_id="mat-a1",
                document_id="doc-a1",
                document_version_id="ver-a1",
                chunk_index=1,
                page_start=1,
                page_end=1,
                offset_start=0,
                offset_end=10,
                text="Cross org chunk.",
                text_sha256="d" * 64,
                extraction_method="native_pdf",
            )
        )
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

        # 10: Cross-document / version mismatch rejected (doc-a1-dup paired with ver-a1)
        db.add(
            DocumentChunk(
                id="chk-xdoc",
                organization_id="org-a",
                matter_id="mat-a1",
                document_id="doc-a1-dup",
                document_version_id="ver-a1",
                chunk_index=0,
                page_start=1,
                page_end=1,
                offset_start=0,
                offset_end=10,
                text="Cross doc/version mismatch.",
                text_sha256="e" * 64,
                extraction_method="native_pdf",
            )
        )
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()
    eng.dispose()


def test_11_to_13_entity_ownership_and_chunk_entity_validation(tmp_path: pathlib.Path) -> None:
    """Covers tests 11–13: entity ownership constraints + invalid chunk/entity ranges & empty values."""
    db_file = tmp_path / "validation.sqlite3"
    db_url = f"sqlite+pysqlite:///{db_file.as_posix()}"
    alembic_command.upgrade(_alembic_cfg(db_url), "head")

    eng = create_db_engine(db_url)
    with eng.begin() as conn:
        _seed_two_tenants_sql(conn)

    SessionLocal = create_session_factory(eng)
    with SessionLocal() as db:
        # 11: Valid entity + cross-matter/org/doc entity rejections
        db.add(
            DocumentEntity(
                id="ent-ok",
                organization_id="org-a",
                matter_id="mat-a1",
                document_id="doc-a1",
                document_version_id="ver-a1",
                label="AMOUNT",
                text="INR 50000",
                normalized_value="INR 50000",
                start_char=17,
                end_char=26,
                page_number=1,
                extraction_method="regex",
                confidence=0.98,
                language="en",
            )
        )
        db.commit()

        for bad_scope in [
            {"organization_id": "org-a", "matter_id": "mat-a2", "document_id": "doc-a1", "document_version_id": "ver-a1"},
            {"organization_id": "org-b", "matter_id": "mat-a1", "document_id": "doc-a1", "document_version_id": "ver-a1"},
            {"organization_id": "org-a", "matter_id": "mat-a1", "document_id": "doc-a1-dup", "document_version_id": "ver-a1"},
        ]:
            db.add(
                DocumentEntity(
                    label="PERSON",
                    text="Alice",
                    start_char=0,
                    end_char=5,
                    extraction_method="spacy",
                    **bad_scope,
                )
            )
            with pytest.raises(IntegrityError):
                db.commit()
            db.rollback()

        # 12: Invalid chunk_index, page ranges, offsets, and empty/whitespace text rejected
        invalid_chunks = [
            {"chunk_index": -1, "page_start": 1, "page_end": 1, "offset_start": 0, "offset_end": 5, "text": "ok"},
            {"chunk_index": 0, "page_start": 0, "page_end": 1, "offset_start": 0, "offset_end": 5, "text": "ok"},
            {"chunk_index": 0, "page_start": 3, "page_end": 2, "offset_start": 0, "offset_end": 5, "text": "ok"},
            {"chunk_index": 0, "page_start": 1, "page_end": 1, "offset_start": -1, "offset_end": 5, "text": "ok"},
            {"chunk_index": 0, "page_start": 1, "page_end": 1, "offset_start": 5, "offset_end": 5, "text": "ok"},
            {"chunk_index": 0, "page_start": 1, "page_end": 1, "offset_start": 0, "offset_end": 5, "text": "   "},
        ]
        for kw in invalid_chunks:
            db.add(
                DocumentChunk(
                    organization_id="org-a",
                    matter_id="mat-a1",
                    document_id="doc-a1",
                    document_version_id="ver-a1",
                    text_sha256="a" * 64,
                    extraction_method="native_pdf",
                    **kw,
                )
            )
            with pytest.raises(IntegrityError):
                db.commit()
            db.rollback()

        # 13: Invalid entity offsets, page_number, confidence, empty label, and empty text rejected
        invalid_entities = [
            {"label": "", "text": "ok", "start_char": 0, "end_char": 2, "page_number": 1, "confidence": 0.5},
            {"label": "DATE", "text": "   ", "start_char": 0, "end_char": 2, "page_number": 1, "confidence": 0.5},
            {"label": "DATE", "text": "ok", "start_char": -1, "end_char": 2, "page_number": 1, "confidence": 0.5},
            {"label": "DATE", "text": "ok", "start_char": 5, "end_char": 5, "page_number": 1, "confidence": 0.5},
            {"label": "DATE", "text": "ok", "start_char": 0, "end_char": 2, "page_number": 0, "confidence": 0.5},
            {"label": "DATE", "text": "ok", "start_char": 0, "end_char": 2, "page_number": 1, "confidence": -0.01},
            {"label": "DATE", "text": "ok", "start_char": 0, "end_char": 2, "page_number": 1, "confidence": 1.01},
        ]
        for kw in invalid_entities:
            db.add(
                DocumentEntity(
                    organization_id="org-a",
                    matter_id="mat-a1",
                    document_id="doc-a1",
                    document_version_id="ver-a1",
                    extraction_method="regex",
                    **kw,
                )
            )
            with pytest.raises(IntegrityError):
                db.commit()
            db.rollback()
    eng.dispose()


def test_14_and_15_archive_metadata_and_duplicate_tenant_isolation(tmp_path: pathlib.Path) -> None:
    """Covers tests 14–15: archive persistence, object_key partial uniqueness, & duplicate isolation."""
    db_file = tmp_path / "archive_dup.sqlite3"
    db_url = f"sqlite+pysqlite:///{db_file.as_posix()}"
    alembic_command.upgrade(_alembic_cfg(db_url), "head")

    eng = create_db_engine(db_url)
    with eng.begin() as conn:
        _seed_two_tenants_sql(conn)

    SessionLocal = create_session_factory(eng)
    with SessionLocal() as db:
        # 14: Archive metadata persistence & lifecycle check
        doc = db.get(Document, "doc-a1")
        assert doc is not None
        ts = datetime(2026, 12, 27, 10, 30, tzinfo=timezone.utc)
        doc.lifecycle_state = "archived"
        doc.archived_at = ts
        doc.archived_by_user_id = "u-a"
        db.commit()

        refreshed = db.get(Document, "doc-a1")
        assert refreshed is not None
        assert refreshed.lifecycle_state == "archived"
        assert refreshed.archived_by_user_id == "u-a"
        assert refreshed.archived_at is not None

        with pytest.raises(IntegrityError):
            db.execute(text("UPDATE documents SET lifecycle_state = 'purged' WHERE id = 'doc-a1'"))
            db.commit()
        db.rollback()

        # Partial unique index on object_key: duplicate non-null object_key rejected, multiple NULLs allowed
        v1 = db.get(DocumentVersion, "ver-a1")
        v2 = db.get(DocumentVersion, "ver-a2")
        assert v1 is not None and v2 is not None
        v1.object_key = "orgs/org-a/matters/mat-a1/documents/doc-a1/versions/ver-a1/blob.pdf"
        db.commit()
        v2.object_key = v1.object_key
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

        # 15: Documented same-matter duplicate allowed; self, cross-matter, & cross-org rejected
        v_dup = db.get(DocumentVersion, "ver-a1-dup")
        assert v_dup is not None
        v_dup.duplicate_of_version_id = "ver-a1"
        db.commit()

        # Self-duplicate rejected
        with pytest.raises(DBAPIError):
            db.execute(text("UPDATE document_versions SET duplicate_of_version_id = 'ver-a1' WHERE id = 'ver-a1'"))
            db.commit()
        db.rollback()

        # Cross-matter duplicate rejected
        with pytest.raises(DBAPIError, match="duplicate_of_version_id"):
            db.execute(text("UPDATE document_versions SET duplicate_of_version_id = 'ver-a2' WHERE id = 'ver-a1-dup'"))
            db.commit()
        db.rollback()

        # Cross-organization duplicate rejected
        with pytest.raises(DBAPIError, match="duplicate_of_version_id"):
            db.execute(text("UPDATE document_versions SET duplicate_of_version_id = 'ver-b1' WHERE id = 'ver-a1-dup'"))
            db.commit()
        db.rollback()

        # Deleting canonical source version sets duplicate_of_version_id = NULL via ON DELETE SET NULL
        db.execute(text("DELETE FROM document_versions WHERE id = 'ver-a1'"))
        db.commit()
        db.expire_all()
        assert db.get(DocumentVersion, "ver-a1-dup").duplicate_of_version_id is None  # type: ignore[union-attr]
    eng.dispose()


def test_16_postgres_ddl_compilation_for_migration_0004() -> None:
    """Covers test 16: Verify offline PostgreSQL DDL compilation includes all 0004 constraints."""
    env = os.environ.copy()
    env["VAIDH_DATABASE_URL"] = "postgresql+psycopg://vaidh:secret@localhost:5432/vaidh"
    env["VAIDH_SESSION_SECRET"] = "ephemeral-ci-ddl-check-secret-0123456789abcdef"

    up_proc = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head", "--sql"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    ddl = up_proc.stdout
    for expected_snippet in (
        "uq_matters_org_id",
        "uq_documents_scope_id",
        "uq_doc_versions_matter_org_id",
        "ck_documents_lifecycle_state",
        "fk_doc_versions_scoped_duplicate",
        "ON DELETE SET NULL (duplicate_of_version_id)",
        "uq_doc_versions_object_key",
        "CREATE TABLE document_chunks",
        "fk_doc_chunks_version_scope",
        "CREATE TABLE document_entities",
        "fk_doc_entities_version_scope",
    ):
        assert expected_snippet in ddl, f"Missing expected PostgreSQL DDL snippet: {expected_snippet}"

    down_proc = subprocess.run(
        [sys.executable, "-m", "alembic", "downgrade", "0004_phase2a_persistent_docs:0003_active_version_ownership", "--sql"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    down_ddl = down_proc.stdout
    assert "DROP TABLE document_entities" in down_ddl
    assert "DROP TABLE document_chunks" in down_ddl
    assert "fk_doc_versions_scoped_duplicate" in down_ddl


def test_17_to_21_migration_0005_version_integrity_and_pg_ddl(tmp_path: pathlib.Path) -> None:
    """Covers migration 0005: version_number backfill/uniqueness, downgrade reversibility, revision scope & PG DDL."""
    db_file = tmp_path / "m0005.sqlite3"
    db_url = f"sqlite+pysqlite:///{db_file.as_posix()}"
    cfg = _alembic_cfg(db_url)

    # Seed multi-version legacy rows at 0004 before upgrading to 0005
    alembic_command.upgrade(cfg, "0004_phase2a_persistent_docs")
    eng = create_db_engine(db_url)
    with eng.begin() as conn:
        _seed_two_tenants_sql(conn)
        conn.execute(
            text(
                "INSERT INTO document_versions "
                "(id, document_id, organization_id, matter_id, version_label, filename, storage_uri, sha256, is_active, metadata_json, created_at) "
                "VALUES "
                "('ver-a1-v2', 'doc-a1', 'org-a', 'mat-a1', 'v2', 'a1_v2.pdf', 'vault://mat-a1/a1_v2.pdf', 'a1v2sha', 0, '{}', '2099-01-01 00:00:01'), "
                "('ver-a1-v3', 'doc-a1', 'org-a', 'mat-a1', 'v3', 'a1_v3.pdf', 'vault://mat-a1/a1_v3.pdf', 'a1v3sha', 0, '{}', '2099-01-01 00:00:02')"
            )
        )
    eng.dispose()

    # 17: Upgrade 0004 -> 0005 deterministically backfills version_number per document & adds constraints
    alembic_command.upgrade(cfg, "head")
    eng = create_db_engine(db_url)
    cols = {c["name"]: c for c in inspect(eng).get_columns("document_versions")}
    assert "version_number" in cols
    assert cols["version_number"]["nullable"] is False

    SessionLocal = create_session_factory(eng)
    with SessionLocal() as db:
        doc_a1_vers = db.scalars(
            select(DocumentVersion)
            .where(DocumentVersion.document_id == "doc-a1")
            .order_by(DocumentVersion.version_number.asc())
        ).all()
        assert [(v.id, v.version_number) for v in doc_a1_vers] == [
            ("ver-a1", 1),
            ("ver-a1-v2", 2),
            ("ver-a1-v3", 3),
        ]
        # Independent document retains version_number=1 without cross-document collision
        ver_a2 = db.scalar(select(DocumentVersion).where(DocumentVersion.id == "ver-a2"))
        assert ver_a2 is not None and ver_a2.version_number == 1

        # Same-document duplicate version_number rejected; version_number < 1 rejected
        with pytest.raises(IntegrityError):
            db.execute(
                text(
                    "INSERT INTO document_versions "
                    "(id, document_id, organization_id, matter_id, version_label, version_number, filename, storage_uri, sha256, is_active, metadata_json, created_at) "
                    "VALUES ('ver-a1-dupnum', 'doc-a1', 'org-a', 'mat-a1', 'v4', 2, 'x.pdf', 'vault://m/x.pdf', 'xsha', 0, '{}', '2026-12-27T13:00:00Z')"
                )
            )
            db.commit()
        db.rollback()

        with pytest.raises(IntegrityError):
            db.execute(
                text(
                    "INSERT INTO document_versions "
                    "(id, document_id, organization_id, matter_id, version_label, version_number, filename, storage_uri, sha256, is_active, metadata_json, created_at) "
                    "VALUES ('ver-a1-zero', 'doc-a1', 'org-a', 'mat-a1', 'v0', 0, 'x.pdf', 'vault://m/x.pdf', 'zsha', 0, '{}', '2026-12-27T13:00:00Z')"
                )
            )
            db.commit()
        db.rollback()

        # 19: revision_of_version_id allows same-(doc, matter, org), rejects self/cross-doc/cross-matter/cross-org & scope mutation
        db.execute(
            text(
                "INSERT INTO document_versions "
                "(id, document_id, organization_id, matter_id, version_label, version_number, filename, storage_uri, sha256, is_active, revision_of_version_id, metadata_json, created_at) "
                "VALUES ('ver-a1-v4', 'doc-a1', 'org-a', 'mat-a1', 'v4', 4, 'v4.pdf', 'vault://m/v4.pdf', 'v4sha', 0, 'ver-a1', '{}', '2026-12-27T14:00:00Z')"
            )
        )
        db.commit()

        for bad_id, bad_rev in [
            ("ver-self-rev", "ver-self-rev"),      # self-revision
            ("ver-xdoc-rev", "ver-a1-dup"),        # same matter & org, different document
            ("ver-xmat-rev", "ver-a2"),            # same org, different matter
            ("ver-xorg-rev", "ver-b1"),            # different organization
        ]:
            with pytest.raises(DBAPIError, match="revision_of_version_id|CHECK constraint"):
                db.execute(
                    text(
                        "INSERT INTO document_versions "
                        "(id, document_id, organization_id, matter_id, version_label, version_number, filename, storage_uri, sha256, is_active, revision_of_version_id, metadata_json, created_at) "
                        "VALUES (:id, 'doc-a1', 'org-a', 'mat-a1', :lbl, 5, 'bad.pdf', 'vault://m/b.pdf', :sha, 0, :rev, '{}', '2026-12-27T15:00:00Z')"
                    ),
                    {"id": bad_id, "lbl": bad_id, "sha": bad_id, "rev": bad_rev},
                )
                db.commit()
            db.rollback()

        with pytest.raises(DBAPIError, match="revision_of_version_id"):
            db.execute(text("UPDATE document_versions SET revision_of_version_id = 'ver-a1-v2' WHERE id = 'ver-a1-v2'"))
            db.commit()
        db.rollback()

        # Updating ownership scope of a version referenced as revision_of_version_id is rejected
        db.execute(
            text("UPDATE document_versions SET revision_of_version_id = 'ver-a1-v2' WHERE id = 'ver-a1-v4'")
        )
        db.commit()
        with pytest.raises(DBAPIError, match="revision_of_version_id"):
            db.execute(text("UPDATE document_versions SET document_id = 'doc-a1-dup' WHERE id = 'ver-a1-v2'"))
            db.commit()
        db.rollback()

        # Deleting a referenced revision target sets revision_of_version_id to NULL cleanly
        db.execute(text("DELETE FROM document_versions WHERE id = 'ver-a1-v2'"))
        db.commit()
        ref_after_del = db.execute(
            text("SELECT revision_of_version_id FROM document_versions WHERE id = 'ver-a1-v4'")
        ).scalar_one()
        assert ref_after_del is None
    eng.dispose()

    # 18: Downgrade 0005 -> 0004 removes version_number cleanly while keeping rows & 0003/0004 triggers intact
    alembic_command.downgrade(cfg, "0004_phase2a_persistent_docs")
    eng = create_db_engine(db_url)
    cols_0004 = {c["name"] for c in inspect(eng).get_columns("document_versions")}
    assert "version_number" not in cols_0004
    with eng.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM document_versions")).scalar_one() == 6
        with pytest.raises(DBAPIError, match="active_version_id"):
            conn.execute(text("UPDATE documents SET active_version_id = 'ver-b1' WHERE id = 'doc-a1'"))
        conn.rollback()
    eng.dispose()

    alembic_command.upgrade(cfg, "head")
    eng = create_db_engine(db_url)
    assert "version_number" in {c["name"] for c in inspect(eng).get_columns("document_versions")}
    eng.dispose()

    # 20: PostgreSQL offline DDL verification for 0005 upgrade & downgrade
    env = os.environ.copy()
    env["VAIDH_DATABASE_URL"] = "postgresql+psycopg://vaidh:secret@localhost:5432/vaidh"
    env["VAIDH_SESSION_SECRET"] = "ephemeral-ci-ddl-check-secret-0123456789abcdef"

    up_proc = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "0004_phase2a_persistent_docs:0005_phase2a_version_integrity", "--sql"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    up_ddl = up_proc.stdout
    for snippet in (
        "ADD COLUMN version_number",
        "uq_doc_version_doc_number",
        "ck_doc_versions_version_number_pos",
        "ck_doc_versions_no_self_revision",
        "fk_doc_versions_scoped_revision",
        "ON DELETE SET NULL (revision_of_version_id)",
    ):
        assert snippet in up_ddl, f"Missing PG 0005 upgrade DDL snippet: {snippet}"

    down_proc = subprocess.run(
        [sys.executable, "-m", "alembic", "downgrade", "0005_phase2a_version_integrity:0004_phase2a_persistent_docs", "--sql"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    down_ddl = down_proc.stdout
    assert "DROP CONSTRAINT IF EXISTS fk_doc_versions_scoped_revision" in down_ddl
    assert "DROP COLUMN version_number" in down_ddl
