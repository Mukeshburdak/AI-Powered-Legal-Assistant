"""Phase 2B.2 tests: Migration 0006 lifecycle, ProcessingJob ORM constraints, and PostgreSQL 16 DDL."""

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

from vaidh.db import Document, DocumentVersion, ProcessingJob, create_db_engine, create_session_factory


def _alembic_cfg(db_url: str) -> AlembicConfig:
    cfg = AlembicConfig(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "alembic"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    cfg.attributes["database_url"] = db_url
    return cfg


def _seed_two_tenants_sql(conn) -> None:
    now = "2026-12-28T12:00:00Z"
    sha = hashlib.sha256(b"phase2b2-synthetic").hexdigest()
    conn.execute(
        text(
            "INSERT INTO users (id, email, full_name, password_hash, is_active, is_demo_user, created_at, updated_at) "
            "VALUES ('u-a', 'a@t.example', 'User A', '$argon2id$dummy', 1, 0, :ts, :ts), "
            "('u-b', 'b@t.example', 'User B', '$argon2id$dummy', 1, 0, :ts, :ts)"
        ),
        {"ts": now},
    )
    conn.execute(
        text(
            "INSERT INTO organizations (id, slug, name, is_demo, created_at) "
            "VALUES ('org-a', 'org-a', 'Org A', 0, :ts), ('org-b', 'org-b', 'Org B', 0, :ts)"
        ),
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
            "('doc-a2', 'org-a', 'mat-a2', 'da2', 'Doc A2', 'reply', NULL, :ts, :ts), "
            "('doc-b1', 'org-b', 'mat-b1', 'db1', 'Doc B1', 'note', NULL, :ts, :ts)"
        ),
        {"ts": now},
    )
    conn.execute(
        text(
            "INSERT INTO document_versions "
            "(id, document_id, organization_id, matter_id, version_label, version_number, filename, storage_uri, sha256, is_active, extracted_text, metadata_json, created_at) "
            "VALUES "
            "('ver-a1-v1', 'doc-a1', 'org-a', 'mat-a1', 'v1', 1, 'a1_v1.pdf', 'vault://mat-a1/a1_v1.pdf', :sha, 0, 'Ver 1 text.', '{}', '2026-12-28T12:00:00Z'), "
            "('ver-a1-v2', 'doc-a1', 'org-a', 'mat-a1', 'v2', 2, 'a1_v2.pdf', 'vault://mat-a1/a1_v2.pdf', :sha, 1, 'Ver 2 text.', '{}', '2026-12-28T12:01:00Z'), "
            "('ver-a2-v1', 'doc-a2', 'org-a', 'mat-a2', 'v1', 1, 'a2_v1.pdf', 'vault://mat-a2/a2_v1.pdf', :sha, 1, 'Matter A2 response.', '{}', '2026-12-28T12:02:00Z'), "
            "('ver-b1-v1', 'doc-b1', 'org-b', 'mat-b1', 'v1', 1, 'b1_v1.pdf', 'vault://mat-b1/b1_v1.pdf', :sha, 1, 'Matter B1 confidential.', '{}', '2026-12-28T12:03:00Z')"
        ),
        {"sha": sha},
    )
    conn.execute(text("UPDATE documents SET active_version_id = 'ver-a1-v2' WHERE id = 'doc-a1'"))


def test_01_to_04_upgrade_downgrade_reupgrade_preservation_and_defaults(tmp_path: pathlib.Path) -> None:
    """Covers tests 1–4: fresh upgrade through 0006, downgrade/re-upgrade, Phase 1/2A preservation & defaults."""
    db_file = tmp_path / "phase2b_life.sqlite3"
    db_url = f"sqlite+pysqlite:///{db_file.as_posix()}"
    cfg = _alembic_cfg(db_url)

    # Seed pre-0006 Phase 1 + Phase 2A records at 0005
    alembic_command.upgrade(cfg, "0005_phase2a_version_integrity")
    eng = create_db_engine(db_url)
    with eng.begin() as conn:
        _seed_two_tenants_sql(conn)
    eng.dispose()

    # 1. Upgrade 0005 -> 0006
    alembic_command.upgrade(cfg, "head")
    eng = create_db_engine(db_url)
    insp = inspect(eng)
    assert "processing_jobs" in set(insp.get_table_names())

    expected_cols = {
        "id",
        "organization_id",
        "matter_id",
        "document_id",
        "document_version_id",
        "requested_by_user_id",
        "parent_job_id",
        "job_type",
        "language",
        "force_ocr",
        "status",
        "priority",
        "attempt_count",
        "max_attempts",
        "available_at",
        "queued_at",
        "started_at",
        "completed_at",
        "dead_lettered_at",
        "worker_id",
        "lease_token",
        "lease_epoch",
        "lease_expires_at",
        "last_error",
        "last_error_code",
    }
    actual_cols = {c["name"] for c in insp.get_columns("processing_jobs")}
    assert expected_cols.issubset(actual_cols)

    # 4. Defaults and Phase 1/2A preservation via ORM
    SessionLocal = create_session_factory(eng)
    with SessionLocal() as db:
        doc = db.scalar(select(Document).where(Document.id == "doc-a1"))
        ver = db.scalar(select(DocumentVersion).where(DocumentVersion.id == "ver-a1-v2"))
        assert doc is not None and ver is not None
        assert ver.extracted_text == "Ver 2 text."

        job = ProcessingJob(
            id="job-default-1",
            organization_id="org-a",
            matter_id="mat-a1",
            document_id="doc-a1",
            document_version_id="ver-a1-v2",
            requested_by_user_id="u-a",
        )
        db.add(job)
        db.commit()
        db.refresh(job)

        assert job.job_type == "extract_ocr_ner_chunk"
        assert job.language == "en"
        assert job.force_ocr is False
        assert job.status == "queued"
        assert job.priority == 100
        assert job.attempt_count == 0
        assert job.max_attempts == 3
        assert job.lease_epoch == 0
        assert job.parent_job_id is None
        assert job.available_at is not None and job.queued_at is not None
        assert job.started_at is None and job.completed_at is None and job.dead_lettered_at is None
    eng.dispose()

    # 2 & 3. Downgrade 0006 -> 0005 removes only Phase 2B.2 table while keeping Phase 1/2A records intact
    alembic_command.downgrade(cfg, "0005_phase2a_version_integrity")
    eng = create_db_engine(db_url)
    assert "processing_jobs" not in set(inspect(eng).get_table_names())
    with eng.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM document_versions")).scalar_one() == 4
        assert conn.execute(text("SELECT extracted_text FROM document_versions WHERE id = 'ver-a1-v2'")).scalar_one() == "Ver 2 text."
        # Verify 0005 revision constraint survived cleanly
        with pytest.raises(DBAPIError):
            conn.execute(
                text(
                    "INSERT INTO document_versions "
                    "(id, document_id, organization_id, matter_id, version_label, version_number, filename, storage_uri, sha256, is_active, revision_of_version_id, metadata_json, created_at) "
                    "VALUES ('v-bad-0005', 'doc-a1', 'org-a', 'mat-a1', 'v9', 9, 'x.pdf', 'vault://m/x.pdf', 's', 0, 'ver-b1-v1', '{}', '2026-12-28T13:00:00Z')"
                )
            )
        conn.rollback()
    eng.dispose()

    # Re-upgrade 0005 -> 0006
    alembic_command.upgrade(cfg, "head")
    eng = create_db_engine(db_url)
    assert "processing_jobs" in set(inspect(eng).get_table_names())
    eng.dispose()


def test_05_to_13_check_constraints_active_uniqueness_tenant_fks_parent_scope_and_cascade(tmp_path: pathlib.Path) -> None:
    """Covers tests 5–13 on fresh head database with SQLite PRAGMA foreign_keys=ON."""
    db_file = tmp_path / "phase2b_constraints.sqlite3"
    db_url = f"sqlite+pysqlite:///{db_file.as_posix()}"
    cfg = _alembic_cfg(db_url)
    alembic_command.upgrade(cfg, "head")

    eng = create_db_engine(db_url)
    with eng.begin() as conn:
        _seed_two_tenants_sql(conn)

    SessionLocal = create_session_factory(eng)
    now_dt = datetime(2026, 12, 29, 10, 0, 0, tzinfo=timezone.utc)

    with SessionLocal() as db:
        # 5. Invalid status & language rejected
        for bad_kwargs in (
            {"id": "j-bad-status", "status": "bogus"},
            {"id": "j-bad-lang", "language": "fr"},
            {"id": "j-empty-type", "job_type": "   "},
        ):
            db.add(
                ProcessingJob(
                    organization_id="org-a",
                    matter_id="mat-a1",
                    document_id="doc-a1",
                    document_version_id="ver-a1-v1",
                    available_at=now_dt,
                    queued_at=now_dt,
                    **bad_kwargs,
                )
            )
            with pytest.raises(IntegrityError):
                db.commit()
            db.rollback()

        # 6. Invalid attempt_count, max_attempts, priority, lease_epoch rejected
        for bad_kwargs in (
            {"id": "j-neg-att", "attempt_count": -1},
            {"id": "j-zero-max", "max_attempts": 0},
            {"id": "j-over-att", "attempt_count": 4, "max_attempts": 3},
            {"id": "j-neg-prio", "priority": -1},
            {"id": "j-neg-epoch", "lease_epoch": -1},
        ):
            db.add(
                ProcessingJob(
                    organization_id="org-a",
                    matter_id="mat-a1",
                    document_id="doc-a1",
                    document_version_id="ver-a1-v1",
                    available_at=now_dt,
                    queued_at=now_dt,
                    **bad_kwargs,
                )
            )
            with pytest.raises(IntegrityError):
                db.commit()
            db.rollback()

        # 8. Multiple historical completed / dead_letter / canceled jobs allowed on same version/type
        db.add_all(
            [
                ProcessingJob(
                    id="j-hist-comp",
                    organization_id="org-a",
                    matter_id="mat-a1",
                    document_id="doc-a1",
                    document_version_id="ver-a1-v1",
                    status="completed",
                    attempt_count=1,
                    available_at=now_dt,
                    queued_at=now_dt,
                ),
                ProcessingJob(
                    id="j-hist-dlq1",
                    organization_id="org-a",
                    matter_id="mat-a1",
                    document_id="doc-a1",
                    document_version_id="ver-a1-v1",
                    status="dead_letter",
                    attempt_count=3,
                    available_at=now_dt,
                    queued_at=now_dt,
                ),
                ProcessingJob(
                    id="j-hist-dlq2",
                    organization_id="org-a",
                    matter_id="mat-a1",
                    document_id="doc-a1",
                    document_version_id="ver-a1-v1",
                    status="canceled",
                    attempt_count=0,
                    available_at=now_dt,
                    queued_at=now_dt,
                ),
            ]
        )
        db.commit()

        # 7 & 9. Duplicate queued or running active job on same (document_version_id, job_type) rejected
        db.add(
            ProcessingJob(
                id="j-active-q1",
                organization_id="org-a",
                matter_id="mat-a1",
                document_id="doc-a1",
                document_version_id="ver-a1-v1",
                status="queued",
                available_at=now_dt,
                queued_at=now_dt,
            )
        )
        db.commit()

        for dup_status in ("queued", "running"):
            db.add(
                ProcessingJob(
                    id=f"j-dup-{dup_status}",
                    organization_id="org-a",
                    matter_id="mat-a1",
                    document_id="doc-a1",
                    document_version_id="ver-a1-v1",
                    status=dup_status,
                    available_at=now_dt,
                    queued_at=now_dt,
                )
            )
            with pytest.raises(IntegrityError):
                db.commit()
            db.rollback()

        # Transition q1 -> running, still cannot add another running or queued job on ver-a1-v1
        q1 = db.scalar(select(ProcessingJob).where(ProcessingJob.id == "j-active-q1"))
        assert q1 is not None
        q1.status = "running"
        db.commit()

        db.add(
            ProcessingJob(
                id="j-dup-while-run",
                organization_id="org-a",
                matter_id="mat-a1",
                document_id="doc-a1",
                document_version_id="ver-a1-v1",
                status="running",
                available_at=now_dt,
                queued_at=now_dt,
            )
        )
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

        # 10. Different document versions (same doc or different matters) can hold independent active jobs
        db.add_all(
            [
                ProcessingJob(
                    id="j-v2-run",
                    organization_id="org-a",
                    matter_id="mat-a1",
                    document_id="doc-a1",
                    document_version_id="ver-a1-v2",
                    status="running",
                    available_at=now_dt,
                    queued_at=now_dt,
                ),
                ProcessingJob(
                    id="j-a2-q",
                    organization_id="org-a",
                    matter_id="mat-a2",
                    document_id="doc-a2",
                    document_version_id="ver-a2-v1",
                    status="queued",
                    available_at=now_dt,
                    queued_at=now_dt,
                ),
            ]
        )
        db.commit()

        # 11. Cross-tenant / cross-matter / cross-document foreign-key violations rejected
        for bad_org, bad_mat, bad_doc, bad_ver in (
            ("org-b", "mat-a1", "doc-a1", "ver-a1-v1"),  # wrong org
            ("org-a", "mat-a2", "doc-a1", "ver-a1-v1"),  # wrong matter
            ("org-a", "mat-a1", "doc-a2", "ver-a1-v1"),  # wrong doc
            ("org-a", "mat-a1", "doc-a1", "ver-a2-v1"),  # wrong version for doc-a1
        ):
            db.add(
                ProcessingJob(
                    id="j-bad-fk",
                    organization_id=bad_org,
                    matter_id=bad_mat,
                    document_id=bad_doc,
                    document_version_id=bad_ver,
                    status="completed",
                    available_at=now_dt,
                    queued_at=now_dt,
                )
            )
            with pytest.raises(IntegrityError):
                db.commit()
            db.rollback()

        # 12. Parent-job version scope enforcement (same version accepted; self / sibling version / other org rejected)
        db.add(
            ProcessingJob(
                id="j-parent-ok",
                organization_id="org-a",
                matter_id="mat-a1",
                document_id="doc-a1",
                document_version_id="ver-a1-v1",
                parent_job_id="j-hist-dlq1",
                status="completed",
                available_at=now_dt,
                queued_at=now_dt,
            )
        )
        db.commit()

        for bad_parent in ("j-parent-self", "j-v2-run", "j-a2-q"):
            jid = "j-parent-self" if bad_parent == "j-parent-self" else "j-parent-bad"
            db.add(
                ProcessingJob(
                    id=jid,
                    organization_id="org-a",
                    matter_id="mat-a1",
                    document_id="doc-a1",
                    document_version_id="ver-a1-v1",
                    parent_job_id=bad_parent,
                    status="completed",
                    available_at=now_dt,
                    queued_at=now_dt,
                )
            )
            with pytest.raises(DBAPIError):
                db.commit()
            db.rollback()

        # Mutating ownership of parent referenced job is blocked by SQLite trigger
        with pytest.raises(DBAPIError, match="parent_job_id"):
            db.execute(text("UPDATE processing_jobs SET document_version_id = 'ver-a1-v2' WHERE id = 'j-hist-dlq1'"))
            db.commit()
        db.rollback()

        # Deleting parent job sets only child.parent_job_id = NULL cleanly
        db.execute(text("DELETE FROM processing_jobs WHERE id = 'j-hist-dlq1'"))
        db.commit()
        child_parent = db.execute(text("SELECT parent_job_id FROM processing_jobs WHERE id = 'j-parent-ok'")).scalar_one()
        assert child_parent is None

        # 13. Cascade delete: deleting document_version cascades its jobs without touching sibling version jobs
        db.execute(text("DELETE FROM document_versions WHERE id = 'ver-a1-v1'"))
        db.commit()
        assert db.execute(text("SELECT COUNT(*) FROM processing_jobs WHERE document_version_id = 'ver-a1-v1'")).scalar_one() == 0
        assert db.execute(text("SELECT COUNT(*) FROM processing_jobs WHERE document_version_id = 'ver-a1-v2'")).scalar_one() == 1
    eng.dispose()


def test_14_postgres_ddl_compilation_for_migration_0006() -> None:
    """Test 14: Offline PostgreSQL 16 SQL compilation generates valid 0006 upgrade and downgrade DDL."""
    env = os.environ.copy()
    env["VAIDH_DATABASE_URL"] = "postgresql+psycopg://vaidh:secret@localhost:5432/vaidh"
    env["VAIDH_SESSION_SECRET"] = "ephemeral-ci-ddl-check-secret-0123456789abcdef"

    up_proc = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "0005_phase2a_version_integrity:0006_phase2b_processing_jobs", "--sql"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    up_ddl = up_proc.stdout
    for snippet in (
        "CREATE TABLE processing_jobs",
        "uq_proc_jobs_scope_id",
        "fk_proc_jobs_matter_org",
        "fk_proc_jobs_doc_scope",
        "fk_proc_jobs_version_scope",
        "ck_proc_jobs_status",
        "ck_proc_jobs_language",
        "ck_proc_jobs_attempts",
        "ck_proc_jobs_epoch",
        "uq_proc_jobs_active_version_type",
        "ix_proc_jobs_claim_ready",
        "ix_proc_jobs_running_lease",
        "fk_proc_jobs_scoped_parent",
        "ON DELETE SET NULL (parent_job_id)",
    ):
        assert snippet in up_ddl, f"Missing PG 0006 upgrade DDL snippet: {snippet}"

    down_proc = subprocess.run(
        [sys.executable, "-m", "alembic", "downgrade", "0006_phase2b_processing_jobs:0005_phase2a_version_integrity", "--sql"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    down_ddl = down_proc.stdout
    assert "DROP CONSTRAINT IF EXISTS fk_proc_jobs_scoped_parent" in down_ddl
    assert "DROP TABLE processing_jobs" in down_ddl


def test_15_postgres_live_module_has_no_undefined_globals() -> None:
    """Verify integration_tests/test_postgres_live.py compiles cleanly and references no undefined globals."""
    import ast
    import builtins
    import importlib.util

    pg_test_path = REPO_ROOT / "integration_tests" / "test_postgres_live.py"
    source = pg_test_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(pg_test_path))

    spec = importlib.util.spec_from_file_location("_vaidh_pg_live_check", pg_test_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    known_globals = set(vars(mod).keys()) | set(dir(builtins))

    def _bound_in_node(fn_node: ast.AST) -> set[str]:
        bound: set[str] = set()
        if isinstance(fn_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for arg in (
                list(fn_node.args.posonlyargs)
                + list(fn_node.args.args)
                + list(fn_node.args.kwonlyargs)
            ):
                bound.add(arg.arg)
            if fn_node.args.vararg:
                bound.add(fn_node.args.vararg.arg)
            if fn_node.args.kwarg:
                bound.add(fn_node.args.kwarg.arg)
        for sub in ast.walk(fn_node):
            if sub is not fn_node and isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bound.add(sub.name)
            elif isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
                bound.add(sub.id)
            elif isinstance(sub, ast.ExceptHandler) and sub.name:
                bound.add(sub.name)
            elif isinstance(sub, (ast.Import, ast.ImportFrom)):
                for alias in sub.names:
                    bound.add((alias.asname or alias.name.split(".")[0]))
            elif isinstance(sub, ast.comprehension):
                for tgt in ast.walk(sub.target):
                    if isinstance(tgt, ast.Name):
                        bound.add(tgt.id)
        return bound

    def _check_scope(node: ast.FunctionDef | ast.AsyncFunctionDef, outer_bound: set[str]) -> list[str]:
        local_bound = outer_bound | _bound_in_node(node)
        missing: list[str] = []
        # Walk direct body without recursing into nested defs (which get their own outer_bound)
        stack: list[ast.AST] = list(node.body)
        while stack:
            cur = stack.pop()
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                missing.extend(_check_scope(cur, local_bound))
                continue
            if isinstance(cur, ast.Lambda):
                lam_bound = local_bound | {a.arg for a in cur.args.args + cur.args.posonlyargs + cur.args.kwonlyargs}
                for sub in ast.walk(cur.body):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id not in lam_bound and sub.id not in known_globals:
                        missing.append(f"{node.name}:{sub.lineno}:{sub.id}")
                continue
            if isinstance(cur, ast.Name) and isinstance(cur.ctx, ast.Load):
                if cur.id not in local_bound and cur.id not in known_globals:
                    missing.append(f"{node.name}:{cur.lineno}:{cur.id}")
            stack.extend(ast.iter_child_nodes(cur))
        return missing

    undefined: list[str] = []
    for top in tree.body:
        if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)):
            undefined.extend(_check_scope(top, set()))
    assert undefined == [], f"Undefined globals in test_postgres_live.py: {undefined}"
