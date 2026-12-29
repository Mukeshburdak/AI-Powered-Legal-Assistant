"""Phase 2B.3 tests: durable processing queue, fairness, leases, retries, reaper, and worker CLI."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import io
import os
import pathlib
import subprocess
import sys
import threading
import time
import uuid

from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
import pymupdf
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vaidh.api.processing_service import (
    ProcessingLeaseLostError,
    _extract_proc_lease,
    process_document_version,
)
from vaidh.config.runtime import RuntimeConfig
from vaidh.db.models import (
    Document,
    DocumentChunk,
    DocumentEntity,
    DocumentVersion,
    Matter,
    MatterMembership,
    Organization,
    OrganizationMembership,
    ProcessingJob,
    SecurityAuditEvent,
    User,
)
from vaidh.db.session import create_db_engine
from vaidh.storage.base import StorageIOError, StorageIntegrityError, generate_object_key
from vaidh.storage.local import LocalFilesystemStorage
from vaidh.worker import (
    JobAlreadyCompletedError,
    JobConflictError,
    JobParentScopeError,
    JobValidationError,
    ProcessingWorker,
    claim_next_processing_job,
    compute_retry_delay_seconds,
    enqueue_processing_job,
    execute_claimed_processing_job,
    reap_expired_processing_jobs,
    run_next_processing_job,
)


def _make_runtime(
    tmp_path: pathlib.Path,
    *,
    worker_id: str = "worker-test-1",
    max_concurrent_jobs_per_org: int = 2,
    processing_job_max_attempts: int = 3,
    processing_retry_base_delay_seconds: float = 10.0,
    processing_retry_max_delay_seconds: float = 120.0,
    processing_retry_jitter_ratio: float = 0.0,
    processing_lease_ttl_seconds: int = 60,
    processing_lease_heartbeat_seconds: int = 10,
    processing_heartbeat_shutdown_timeout_seconds: float = 1.0,
) -> RuntimeConfig:
    db_path = tmp_path / "phase2b3_worker.sqlite"
    return RuntimeConfig(
        env="test",
        demo_mode=False,
        database_url=f"sqlite:///{db_path.as_posix()}",
        session_secret="test-phase2b3-worker-secret-0123456789abcdef",
        session_ttl_hours=24,
        cookie_secure=False,
        cors_origins=("http://localhost:8501",),
        api_host="127.0.0.1",
        api_port=8000,
        worker_id=worker_id,
        worker_poll_interval_seconds=0.05,
        worker_reaper_interval_seconds=1.0,
        max_concurrent_jobs_per_org=max_concurrent_jobs_per_org,
        processing_job_max_attempts=processing_job_max_attempts,
        processing_retry_base_delay_seconds=processing_retry_base_delay_seconds,
        processing_retry_max_delay_seconds=processing_retry_max_delay_seconds,
        processing_retry_jitter_ratio=processing_retry_jitter_ratio,
        processing_lease_ttl_seconds=processing_lease_ttl_seconds,
        processing_lease_heartbeat_seconds=processing_lease_heartbeat_seconds,
        processing_heartbeat_shutdown_timeout_seconds=processing_heartbeat_shutdown_timeout_seconds,
        storage_backend="local",
        storage_root=tmp_path / "private_documents",
    )


def _setup_migrated_db(runtime: RuntimeConfig):
    cfg = AlembicConfig(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "alembic"))
    cfg.set_main_option("sqlalchemy.url", runtime.database_url)
    alembic_command.upgrade(cfg, "head")
    engine = create_db_engine(runtime.database_url)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    return engine, SessionLocal


def _build_pdf(pages_text: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    raw = doc.tobytes()
    doc.close()
    return raw


def _seed_tenant_document_version(
    db: Session,
    storage: LocalFilesystemStorage,
    *,
    org_name: str = "Apex Legal LLP",
    matter_code: str = "M-100",
    pdf_bytes: bytes | None = None,
    processing_status: str = "pending",
) -> dict[str, str]:
    org_id = str(uuid.uuid4())
    user_id = str(uuid.uuid4())
    matter_id = str(uuid.uuid4())
    doc_id = str(uuid.uuid4())
    ver_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc)

    raw = pdf_bytes if pdf_bytes is not None else _build_pdf(
        [
            "Vaidh Legal Services Agreement executed on 2026-04-01 between Acme Corp and Apex Legal LLP for Rs. 50000.",
            "Section 12 Arbitration Clause: Disputes in Kanpur jurisdiction shall be resolved under Arbitration Act 1996.",
        ]
    )
    object_key = generate_object_key(
        organization_id=org_id,
        matter_id=matter_id,
        document_id=doc_id,
        version_id=ver_id,
    )
    stored = storage.put_object(object_key, io.BytesIO(raw))

    org = Organization(id=org_id, name=org_name, slug=f"org-{org_id[:8]}")
    user = User(
        id=user_id,
        email=f"counsel-{user_id[:8]}@example.test",
        full_name="Test Counsel",
        password_hash="argon2id-placeholder",
    )
    db.add_all([org, user])
    db.flush()

    db.add(OrganizationMembership(organization_id=org_id, user_id=user_id, role="owner"))
    matter = Matter(
        id=matter_id,
        organization_id=org_id,
        matter_code=matter_code,
        title=f"Matter {matter_code}",
        created_by_user_id=user_id,
    )
    db.add(matter)
    db.flush()
    db.add(MatterMembership(matter_id=matter_id, organization_id=org_id, user_id=user_id, role="owner"))
    db.flush()

    doc = Document(
        id=doc_id,
        organization_id=org_id,
        matter_id=matter_id,
        document_key=f"doc-{doc_id[:12]}",
        document_type="contract",
        title=f"Doc {matter_code}",
        lifecycle_state="active",
        created_by_user_id=user_id,
    )
    db.add(doc)
    db.flush()

    ver = DocumentVersion(
        id=ver_id,
        document_id=doc_id,
        organization_id=org_id,
        matter_id=matter_id,
        version_number=1,
        version_label="v1",
        filename="agreement.pdf",
        sha256=stored.sha256,
        storage_uri=f"local://{object_key}",
        storage_backend="local",
        object_key=object_key,
        mime_type="application/pdf",
        byte_size=stored.byte_size,
        upload_status="stored",
        processing_status=processing_status,
        uploaded_by_user_id=user_id,
        created_at=now,
    )
    db.add(ver)
    db.commit()
    return {
        "organization_id": org_id,
        "user_id": user_id,
        "matter_id": matter_id,
        "document_id": doc_id,
        "version_id": ver_id,
        "object_key": object_key,
    }


def test_enqueue_claim_and_execute_real_pdf_end_to_end(tmp_path: pathlib.Path) -> None:
    runtime = _make_runtime(tmp_path)
    storage = LocalFilesystemStorage(runtime.storage_root)
    engine, SessionLocal = _setup_migrated_db(runtime)
    try:
        with SessionLocal() as db:
            ids = _seed_tenant_document_version(db, storage)
            job = enqueue_processing_job(
                db,
                organization_id=ids["organization_id"],
                matter_id=ids["matter_id"],
                document_id=ids["document_id"],
                version_id=ids["version_id"],
                requested_by_user_id=ids["user_id"],
                language="en",
                runtime=runtime,
            )
            assert job.status == "queued"
            assert job.attempt_count == 0
            assert job.lease_epoch == 1
            ver_queued = db.get(DocumentVersion, ids["version_id"])
            assert ver_queued is not None and ver_queued.processing_status == "pending"
            assert _extract_proc_lease(ver_queued)["owner_kind"] == "queued"
            assert _extract_proc_lease(ver_queued)["expires_at"] is None

            res = run_next_processing_job(db, storage=storage, runtime=runtime, worker_id="w-e2e")
            assert res is not None
            assert res.outcome == "completed"
            assert res.attempt_count == 1
            assert res.status_response is not None
            assert res.status_response.processing_status == "completed"
            assert res.status_response.page_count == 2
            assert res.status_response.chunk_count >= 1
            assert "Arbitration Act" in (db.get(DocumentVersion, ids["version_id"]).extracted_text or "")

            refreshed_job = db.get(ProcessingJob, job.id)
            assert refreshed_job is not None
            assert refreshed_job.status == "completed"
            assert refreshed_job.attempt_count == 1
            assert refreshed_job.worker_id == "w-e2e"
            assert refreshed_job.completed_at is not None
            assert refreshed_job.lease_token is None
            assert refreshed_job.lease_expires_at is None
            assert refreshed_job.lease_epoch >= 2

            refreshed_ver = db.get(DocumentVersion, ids["version_id"])
            assert refreshed_ver is not None
            lease = _extract_proc_lease(refreshed_ver)
            assert lease["owner_kind"] == "completed"
            assert lease["owner_token"] is None
            assert lease["expires_at"] is None
            assert int(lease["epoch"]) == int(refreshed_job.lease_epoch)

            with pytest.raises(JobAlreadyCompletedError):
                enqueue_processing_job(
                    db,
                    organization_id=ids["organization_id"],
                    matter_id=ids["matter_id"],
                    document_id=ids["document_id"],
                    version_id=ids["version_id"],
                    runtime=runtime,
                )
    finally:
        engine.dispose()


def test_enqueue_rejects_duplicates_and_invalid_states(tmp_path: pathlib.Path) -> None:
    runtime = _make_runtime(tmp_path)
    storage = LocalFilesystemStorage(runtime.storage_root)
    engine, SessionLocal = _setup_migrated_db(runtime)
    try:
        with SessionLocal() as db:
            ids = _seed_tenant_document_version(db, storage)
            with pytest.raises(JobValidationError):
                enqueue_processing_job(
                    db,
                    organization_id=ids["organization_id"],
                    matter_id=ids["matter_id"],
                    document_id=ids["document_id"],
                    version_id=ids["version_id"],
                    language="fr",
                    runtime=runtime,
                )

            enqueue_processing_job(
                db,
                organization_id=ids["organization_id"],
                matter_id=ids["matter_id"],
                document_id=ids["document_id"],
                version_id=ids["version_id"],
                runtime=runtime,
            )
            with pytest.raises(JobConflictError):
                enqueue_processing_job(
                    db,
                    organization_id=ids["organization_id"],
                    matter_id=ids["matter_id"],
                    document_id=ids["document_id"],
                    version_id=ids["version_id"],
                    runtime=runtime,
                )

            ids2 = _seed_tenant_document_version(db, storage, org_name="Second Org", matter_code="M-200")
            doc2 = db.get(Document, ids2["document_id"])
            assert doc2 is not None
            doc2.lifecycle_state = "archived"
            db.commit()
            with pytest.raises(JobConflictError):
                enqueue_processing_job(
                    db,
                    organization_id=ids2["organization_id"],
                    matter_id=ids2["matter_id"],
                    document_id=ids2["document_id"],
                    version_id=ids2["version_id"],
                    runtime=runtime,
                )
    finally:
        engine.dispose()


def test_fair_scheduling_and_org_concurrency_cap(tmp_path: pathlib.Path) -> None:
    runtime = _make_runtime(tmp_path, max_concurrent_jobs_per_org=2)
    storage = LocalFilesystemStorage(runtime.storage_root)
    engine, SessionLocal = _setup_migrated_db(runtime)
    t0 = datetime(2026, 4, 1, 10, 0, 0, tzinfo=timezone.utc)
    try:
        with SessionLocal() as db:
            # Org A: 3 ready jobs; Org B: 1 ready job queued slightly later
            org_a1 = _seed_tenant_document_version(db, storage, org_name="Org A", matter_code="A-1")
            org_id_a = org_a1["organization_id"]
            user_a = org_a1["user_id"]

            def _add_doc_in_org(org_id: str, user_id: str, matter_code: str) -> dict[str, str]:
                matter_id = str(uuid.uuid4())
                doc_id = str(uuid.uuid4())
                ver_id = str(uuid.uuid4())
                raw = _build_pdf([f"Matter {matter_code} document text."])
                key = generate_object_key(
                    organization_id=org_id,
                    matter_id=matter_id,
                    document_id=doc_id,
                    version_id=ver_id,
                )
                stored = storage.put_object(key, io.BytesIO(raw))
                db.add(Matter(id=matter_id, organization_id=org_id, matter_code=matter_code, title=matter_code, created_by_user_id=user_id))
                db.flush()
                db.add(Document(id=doc_id, organization_id=org_id, matter_id=matter_id, document_key=f"doc-{doc_id[:12]}", document_type="contract", title=matter_code, lifecycle_state="active", created_by_user_id=user_id))
                db.flush()
                db.add(DocumentVersion(id=ver_id, document_id=doc_id, organization_id=org_id, matter_id=matter_id, version_number=1, version_label="v1", filename="a.pdf", sha256=stored.sha256, storage_uri=f"local://{key}", storage_backend="local", object_key=key, mime_type="application/pdf", byte_size=stored.byte_size, upload_status="stored", processing_status="pending", uploaded_by_user_id=user_id, created_at=t0))
                db.commit()
                return {"organization_id": org_id, "matter_id": matter_id, "document_id": doc_id, "version_id": ver_id}

            org_a2 = _add_doc_in_org(org_id_a, user_a, "A-2")
            org_a3 = _add_doc_in_org(org_id_a, user_a, "A-3")
            org_b1 = _seed_tenant_document_version(db, storage, org_name="Org B", matter_code="B-1")

            enqueue_processing_job(db, organization_id=org_a1["organization_id"], matter_id=org_a1["matter_id"], document_id=org_a1["document_id"], version_id=org_a1["version_id"], runtime=runtime, clock=lambda: t0)
            enqueue_processing_job(db, organization_id=org_a2["organization_id"], matter_id=org_a2["matter_id"], document_id=org_a2["document_id"], version_id=org_a2["version_id"], runtime=runtime, clock=lambda: t0 + timedelta(seconds=1))
            enqueue_processing_job(db, organization_id=org_a3["organization_id"], matter_id=org_a3["matter_id"], document_id=org_a3["document_id"], version_id=org_a3["version_id"], runtime=runtime, clock=lambda: t0 + timedelta(seconds=2))
            enqueue_processing_job(db, organization_id=org_b1["organization_id"], matter_id=org_b1["matter_id"], document_id=org_b1["document_id"], version_id=org_b1["version_id"], runtime=runtime, clock=lambda: t0 + timedelta(seconds=3))

            c1 = claim_next_processing_job(db, runtime=runtime, worker_id="w1", clock=lambda: t0 + timedelta(seconds=5))
            c2 = claim_next_processing_job(db, runtime=runtime, worker_id="w2", clock=lambda: t0 + timedelta(seconds=5))
            c3 = claim_next_processing_job(db, runtime=runtime, worker_id="w3", clock=lambda: t0 + timedelta(seconds=5))
            # Now Org A has 2 running (cap) and Org B has 1 running -> Org A's 3rd job must NOT claim!
            c4 = claim_next_processing_job(db, runtime=runtime, worker_id="w4", clock=lambda: t0 + timedelta(seconds=5))

            assert c1 is not None and c2 is not None and c3 is not None
            assert {c1.organization_id, c2.organization_id} == {org_id_a, org_b1["organization_id"]}
            assert c3.organization_id == org_id_a
            assert c4 is None
    finally:
        engine.dispose()


def test_unified_lease_heartbeat_renews_both_job_and_version_atomically(tmp_path: pathlib.Path) -> None:
    runtime = _make_runtime(
        tmp_path,
        processing_lease_ttl_seconds=4,
        processing_lease_heartbeat_seconds=1,
    )
    storage = LocalFilesystemStorage(runtime.storage_root)
    engine, SessionLocal = _setup_migrated_db(runtime)

    class _SlowPDFExtractor:
        def extract_pages(
            self,
            *,
            pdf_path,
            page_numbers,
            language="en",
            document_id="",
            force_ocr=False,
            allow_ocr_fallback=True,
        ):
            from dataclasses import dataclass

            @dataclass
            class _Page:
                page_number: int
                text: str
                char_count: int
                extraction_method: str
                ocr_time_sec: float | None = None

            @dataclass
            class _Doc:
                pages: list[_Page]

            pages = []
            for idx in page_numbers:
                time.sleep(0.7)
                p = _Page(
                    page_number=int(idx),
                    text=f"Clause {idx} executed in Kanpur court on 2026-04-02.",
                    char_count=49,
                    extraction_method="native_pdf",
                )
                pages.append(p)
            return _Doc(pages=pages)

    try:
        with SessionLocal() as db:
            ids = _seed_tenant_document_version(db, storage)
            job = enqueue_processing_job(
                db,
                organization_id=ids["organization_id"],
                matter_id=ids["matter_id"],
                document_id=ids["document_id"],
                version_id=ids["version_id"],
                runtime=runtime,
            )
            res = run_next_processing_job(
                db,
                storage=storage,
                runtime=runtime,
                worker_id="w-hb",
                pdf_extractor_factory=_SlowPDFExtractor,
            )
            assert res is not None
            assert res.outcome == "completed"

            job_after = db.get(ProcessingJob, job.id)
            ver_after = db.get(DocumentVersion, ids["version_id"])
            assert job_after is not None and ver_after is not None
            lease = _extract_proc_lease(ver_after)
            # Initial claim epoch=1, >=1 heartbeat renewal (+1), Tx2 completion (+1) => >= 3
            assert int(job_after.lease_epoch) >= 3
            assert int(lease["epoch"]) == int(job_after.lease_epoch)
    finally:
        engine.dispose()


def test_stale_worker_fenced_after_reaper_reclaim(tmp_path: pathlib.Path) -> None:
    runtime = _make_runtime(
        tmp_path,
        processing_lease_ttl_seconds=5,
        processing_lease_heartbeat_seconds=60,
        processing_retry_base_delay_seconds=0.0,
        processing_retry_jitter_ratio=0.0,
    )
    storage = LocalFilesystemStorage(runtime.storage_root)
    engine, SessionLocal = _setup_migrated_db(runtime)
    now_box = [datetime(2026, 4, 1, 12, 0, 0, tzinfo=timezone.utc)]
    try:
        with SessionLocal() as db1:
            ids = _seed_tenant_document_version(db1, storage)
            job = enqueue_processing_job(
                db1,
                organization_id=ids["organization_id"],
                matter_id=ids["matter_id"],
                document_id=ids["document_id"],
                version_id=ids["version_id"],
                runtime=runtime,
                clock=lambda: now_box[0],
            )
            claimed1 = claim_next_processing_job(db1, runtime=runtime, worker_id="stale-w1", clock=lambda: now_box[0])
            assert claimed1 is not None
            assert claimed1.attempt_count == 1

            # Advance clock past lease_expires_at and run reaper from session 2
            now_box[0] = now_box[0] + timedelta(seconds=10)
            with SessionLocal() as db2:
                reap = reap_expired_processing_jobs(db2, runtime=runtime, clock=lambda: now_box[0])
                assert reap.requeued_count == 1
                assert reap.requeued_job_ids == (job.id,)

                # Live Worker 2 claims attempt 2 and executes cleanly
                res2 = run_next_processing_job(db2, storage=storage, runtime=runtime, worker_id="fresh-w2", clock=lambda: now_box[0])
                assert res2 is not None
                assert res2.outcome == "completed"
                assert res2.attempt_count == 2

            # Stale Worker 1 attempts to finish; it must fence cleanly without corrupting Worker 2's completed state
            res1 = execute_claimed_processing_job(db1, claimed1, storage=storage, runtime=runtime, clock=lambda: now_box[0])
            assert res1.outcome == "lease_lost"

            with SessionLocal() as verify_db:
                final_job = verify_db.get(ProcessingJob, job.id)
                final_ver = verify_db.get(DocumentVersion, ids["version_id"])
                assert final_job is not None and final_job.status == "completed"
                assert final_job.worker_id == "fresh-w2"
                assert final_ver is not None and final_ver.processing_status == "completed"
    finally:
        engine.dispose()


def test_heartbeat_shutdown_timeout_blocks_tx2_and_skips_failure_write(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _make_runtime(
        tmp_path,
        processing_lease_ttl_seconds=30,
        processing_lease_heartbeat_seconds=1,
        processing_heartbeat_shutdown_timeout_seconds=0.1,
    )
    storage = LocalFilesystemStorage(runtime.storage_root)
    engine, SessionLocal = _setup_migrated_db(runtime)

    hb_started = threading.Event()
    release_hb = threading.Event()

    def _hanging_renew(*args, **kwargs):
        hb_started.set()
        release_hb.wait(timeout=3.0)
        return True

    monkeypatch.setattr("vaidh.api.processing_service.renew_processing_lease", _hanging_renew)

    class _WaitingPDFExtractor:
        def extract_pages(
            self,
            *,
            pdf_path,
            page_numbers,
            language="en",
            document_id="",
            force_ocr=False,
            allow_ocr_fallback=True,
        ):
            assert hb_started.wait(timeout=2.0)
            page = type("_Page", (), {"page_number": int(page_numbers[0]), "text": "Wait page.", "extraction_method": "native_pdf", "ocr_time_sec": None})()
            return type("_Doc", (), {"pages": [page]})()

    try:
        with SessionLocal() as db:
            ids = _seed_tenant_document_version(db, storage)
            job = enqueue_processing_job(
                db,
                organization_id=ids["organization_id"],
                matter_id=ids["matter_id"],
                document_id=ids["document_id"],
                version_id=ids["version_id"],
                runtime=runtime,
            )
            claimed = claim_next_processing_job(db, runtime=runtime, worker_id="w-stuck-hb")
            assert claimed is not None

            res = execute_claimed_processing_job(
                db,
                claimed,
                storage=storage,
                runtime=runtime,
                pdf_extractor_factory=_WaitingPDFExtractor,
            )
            assert res.outcome == "heartbeat_shutdown_aborted"

            job_after = db.get(ProcessingJob, job.id)
            ver_after = db.get(DocumentVersion, ids["version_id"])
            assert job_after is not None and job_after.status == "running"
            assert ver_after is not None and ver_after.processing_status == "processing"
            chunks = db.scalars(select(DocumentChunk).where(DocumentChunk.document_version_id == ids["version_id"])).all()
            assert len(chunks) == 0
    finally:
        release_hb.set()
        engine.dispose()


def test_retry_backoff_jitter_and_max_attempts_dead_letter(tmp_path: pathlib.Path) -> None:
    # Deterministic backoff math check
    d1 = compute_retry_delay_seconds(attempt_count=1, base_delay_seconds=10.0, max_delay_seconds=60.0, jitter_ratio=0.2, rng_fn=lambda: 0.5)
    d2 = compute_retry_delay_seconds(attempt_count=2, base_delay_seconds=10.0, max_delay_seconds=60.0, jitter_ratio=0.2, rng_fn=lambda: 0.5)
    d4_cap = compute_retry_delay_seconds(attempt_count=4, base_delay_seconds=10.0, max_delay_seconds=60.0, jitter_ratio=0.2, rng_fn=lambda: 1.0)
    d1_low = compute_retry_delay_seconds(attempt_count=1, base_delay_seconds=10.0, max_delay_seconds=60.0, jitter_ratio=0.2, rng_fn=lambda: 0.0)
    assert d1 == 10.0
    assert d2 == 20.0
    assert d4_cap == 60.0
    assert d1_low == 8.0

    runtime = _make_runtime(
        tmp_path,
        processing_job_max_attempts=2,
        processing_retry_base_delay_seconds=10.0,
        processing_retry_max_delay_seconds=60.0,
        processing_retry_jitter_ratio=0.0,
    )
    storage = LocalFilesystemStorage(runtime.storage_root)
    engine, SessionLocal = _setup_migrated_db(runtime)
    now_box = [datetime(2026, 4, 1, 14, 0, 0, tzinfo=timezone.utc)]

    class _TransientFailingExtractor:
        def extract_pages(self, **kwargs):
            raise StorageIOError("Transient disk timeout")

    try:
        with SessionLocal() as db:
            ids = _seed_tenant_document_version(db, storage)
            job = enqueue_processing_job(
                db,
                organization_id=ids["organization_id"],
                matter_id=ids["matter_id"],
                document_id=ids["document_id"],
                version_id=ids["version_id"],
                runtime=runtime,
                clock=lambda: now_box[0],
            )
            res1 = run_next_processing_job(
                db,
                storage=storage,
                runtime=runtime,
                worker_id="w-retry",
                pdf_extractor_factory=_TransientFailingExtractor,
                clock=lambda: now_box[0],
                rng_fn=lambda: 0.5,
            )
            assert res1 is not None
            assert res1.outcome == "requeued"
            assert res1.attempt_count == 1
            assert res1.error_code == "storage_io_error"
            assert res1.next_available_at == now_box[0] + timedelta(seconds=10)
            ver_requeued = db.get(DocumentVersion, ids["version_id"])
            assert ver_requeued is not None
            assert ver_requeued.processing_status == "pending"
            assert ver_requeued.processing_error is None
            requeue_lease = _extract_proc_lease(ver_requeued)
            assert requeue_lease["owner_kind"] == "queued"
            assert requeue_lease["owner_token"] is None
            assert requeue_lease["expires_at"] is None

            # Before backoff expires -> not claimable
            assert claim_next_processing_job(db, runtime=runtime, worker_id="w-retry", clock=lambda: now_box[0] + timedelta(seconds=5)) is None

            # After backoff expires -> attempt 2 exhausts max_attempts -> dead_letter
            now_box[0] = now_box[0] + timedelta(seconds=11)
            res2 = run_next_processing_job(
                db,
                storage=storage,
                runtime=runtime,
                worker_id="w-retry",
                pdf_extractor_factory=_TransientFailingExtractor,
                clock=lambda: now_box[0],
                rng_fn=lambda: 0.5,
            )
            assert res2 is not None
            assert res2.outcome == "dead_letter"
            assert res2.attempt_count == 2

            job_after = db.get(ProcessingJob, job.id)
            ver_dlq = db.get(DocumentVersion, ids["version_id"])
            assert job_after is not None and ver_dlq is not None
            assert job_after.status == "dead_letter"
            assert job_after.dead_lettered_at is not None
            assert ver_dlq.processing_status == "failed"
            dlq_lease = _extract_proc_lease(ver_dlq)
            assert dlq_lease["owner_kind"] == "dead_letter"
            assert dlq_lease["owner_token"] is None
            assert dlq_lease["expires_at"] is None
            assert storage.object_exists(ids["object_key"])
    finally:
        engine.dispose()


def test_permanent_error_dead_letters_immediately(tmp_path: pathlib.Path) -> None:
    runtime = _make_runtime(tmp_path, processing_job_max_attempts=5)
    storage = LocalFilesystemStorage(runtime.storage_root)
    engine, SessionLocal = _setup_migrated_db(runtime)

    class _IntegrityFailingExtractor:
        def extract_pages(self, **kwargs):
            raise StorageIntegrityError("SHA-256 verification failed.")

    try:
        with SessionLocal() as db:
            ids = _seed_tenant_document_version(db, storage)
            job = enqueue_processing_job(
                db,
                organization_id=ids["organization_id"],
                matter_id=ids["matter_id"],
                document_id=ids["document_id"],
                version_id=ids["version_id"],
                runtime=runtime,
            )
            res = run_next_processing_job(
                db,
                storage=storage,
                runtime=runtime,
                worker_id="w-perm",
                pdf_extractor_factory=_IntegrityFailingExtractor,
            )
            assert res is not None
            assert res.outcome == "dead_letter"
            assert res.attempt_count == 1
            assert res.error_code == "storage_integrity_error"
            assert db.get(ProcessingJob, job.id).status == "dead_letter"
            assert storage.object_exists(ids["object_key"])
    finally:
        engine.dispose()


def test_reaper_dead_letters_exhausted_expired_job_and_is_idempotent(tmp_path: pathlib.Path) -> None:
    runtime = _make_runtime(tmp_path, processing_job_max_attempts=1, processing_lease_ttl_seconds=5)
    storage = LocalFilesystemStorage(runtime.storage_root)
    engine, SessionLocal = _setup_migrated_db(runtime)
    t0 = datetime(2026, 4, 1, 15, 0, 0, tzinfo=timezone.utc)
    try:
        with SessionLocal() as db:
            ids1 = _seed_tenant_document_version(db, storage, matter_code="REAP-1")
            ids2 = _seed_tenant_document_version(db, storage, org_name="Org Live", matter_code="REAP-2")
            j_expired = enqueue_processing_job(db, organization_id=ids1["organization_id"], matter_id=ids1["matter_id"], document_id=ids1["document_id"], version_id=ids1["version_id"], runtime=runtime, clock=lambda: t0)
            j_live = enqueue_processing_job(db, organization_id=ids2["organization_id"], matter_id=ids2["matter_id"], document_id=ids2["document_id"], version_id=ids2["version_id"], runtime=runtime, clock=lambda: t0 + timedelta(seconds=10))

            c1 = claim_next_processing_job(db, runtime=runtime, worker_id="w-exp", clock=lambda: t0)
            c2 = claim_next_processing_job(db, runtime=runtime, worker_id="w-live", clock=lambda: t0 + timedelta(seconds=10))
            assert c1 is not None and c2 is not None

            # At t0 + 12s, c1 (expires t0+5s) is expired, while c2 (expires t0+15s) is still live!
            reap1 = reap_expired_processing_jobs(db, runtime=runtime, clock=lambda: t0 + timedelta(seconds=12))
            assert reap1.scanned_count == 1
            assert reap1.dead_lettered_count == 1
            assert reap1.dead_lettered_job_ids == (j_expired.id,)
            assert storage.object_exists(ids1["object_key"])

            assert db.get(ProcessingJob, j_expired.id).status == "dead_letter"
            assert db.get(ProcessingJob, j_live.id).status == "running"

            # Re-running reaper immediately is idempotent
            reap2 = reap_expired_processing_jobs(db, runtime=runtime, clock=lambda: t0 + timedelta(seconds=12))
            assert reap2.scanned_count == 0
            assert reap2.requeued_count == 0
            assert reap2.dead_lettered_count == 0
    finally:
        engine.dispose()


def test_manual_retry_parent_job_scope_and_history_preservation(tmp_path: pathlib.Path) -> None:
    runtime = _make_runtime(tmp_path, processing_job_max_attempts=1)
    storage = LocalFilesystemStorage(runtime.storage_root)
    engine, SessionLocal = _setup_migrated_db(runtime)

    class _FailOnce:
        def extract_pages(self, **kwargs):
            raise StorageIOError("Transient fault")

    try:
        with SessionLocal() as db:
            ids_a = _seed_tenant_document_version(db, storage, org_name="Org Alpha", matter_code="ALPHA-1")
            ids_b = _seed_tenant_document_version(db, storage, org_name="Org Beta", matter_code="BETA-1")
            dead_job = enqueue_processing_job(
                db,
                organization_id=ids_a["organization_id"],
                matter_id=ids_a["matter_id"],
                document_id=ids_a["document_id"],
                version_id=ids_a["version_id"],
                runtime=runtime,
            )
            res = run_next_processing_job(db, storage=storage, runtime=runtime, worker_id="w1", pdf_extractor_factory=_FailOnce)
            assert res is not None and res.outcome == "dead_letter"

            # Cross-org / cross-version parent_job_id must be rejected
            with pytest.raises(JobParentScopeError):
                enqueue_processing_job(
                    db,
                    organization_id=ids_b["organization_id"],
                    matter_id=ids_b["matter_id"],
                    document_id=ids_b["document_id"],
                    version_id=ids_b["version_id"],
                    parent_job_id=dead_job.id,
                    runtime=runtime,
                )

            # Same-version manual retry succeeds while preserving dead_letter history
            retry_job = enqueue_processing_job(
                db,
                organization_id=ids_a["organization_id"],
                matter_id=ids_a["matter_id"],
                document_id=ids_a["document_id"],
                version_id=ids_a["version_id"],
                parent_job_id=dead_job.id,
                runtime=runtime,
            )
            assert retry_job.id != dead_job.id
            assert retry_job.parent_job_id == dead_job.id
            assert retry_job.attempt_count == 0
            ver_manual = db.get(DocumentVersion, ids_a["version_id"])
            assert ver_manual is not None and ver_manual.processing_status == "pending"
            assert ver_manual.processing_error is None
            assert _extract_proc_lease(ver_manual)["owner_kind"] == "queued"

            # Retrying a non-dead_letter parent fails
            with pytest.raises(JobConflictError):
                enqueue_processing_job(
                    db,
                    organization_id=ids_a["organization_id"],
                    matter_id=ids_a["matter_id"],
                    document_id=ids_a["document_id"],
                    version_id=ids_a["version_id"],
                    parent_job_id=retry_job.id,
                    runtime=runtime,
                )

            res_retry = run_next_processing_job(db, storage=storage, runtime=runtime, worker_id="w2")
            assert res_retry is not None and res_retry.outcome == "completed"
            assert db.get(ProcessingJob, dead_job.id).status == "dead_letter"
            assert db.get(ProcessingJob, retry_job.id).status == "completed"
    finally:
        engine.dispose()


def test_worker_runner_once_and_graceful_shutdown(tmp_path: pathlib.Path) -> None:
    runtime = _make_runtime(tmp_path, worker_id="w-runner")
    storage = LocalFilesystemStorage(runtime.storage_root)
    engine, SessionLocal = _setup_migrated_db(runtime)

    started = threading.Event()
    allow_finish = threading.Event()

    class _BlockingExtractor:
        def extract_pages(self, *, pdf_path, page_numbers, language="en", document_id="", force_ocr=False, allow_ocr_fallback=True):
            started.set()
            assert allow_finish.wait(timeout=3.0)
            from vaidh.ingestion.pdf_extractor import PDFExtractor

            return PDFExtractor().extract_pages(
                pdf_path=pdf_path,
                page_numbers=page_numbers,
                language=language,
                document_id=document_id,
                force_ocr=force_ocr,
                allow_ocr_fallback=allow_ocr_fallback,
            )

    try:
        with SessionLocal() as db:
            ids1 = _seed_tenant_document_version(db, storage, org_name="Org R1", matter_code="R-1")
            ids2 = _seed_tenant_document_version(db, storage, org_name="Org R2", matter_code="R-2")
            j1 = enqueue_processing_job(db, organization_id=ids1["organization_id"], matter_id=ids1["matter_id"], document_id=ids1["document_id"], version_id=ids1["version_id"], runtime=runtime)
            j2 = enqueue_processing_job(db, organization_id=ids2["organization_id"], matter_id=ids2["matter_id"], document_id=ids2["document_id"], version_id=ids2["version_id"], runtime=runtime)

        worker = ProcessingWorker(
            session_factory=SessionLocal,
            storage=storage,
            runtime=runtime,
            pdf_extractor_factory=_BlockingExtractor,
        )
        t = threading.Thread(target=worker.run_forever, kwargs={"handle_signals": False}, daemon=True)
        t.start()
        assert started.wait(timeout=3.0)
        worker.request_shutdown()
        allow_finish.set()
        t.join(timeout=5.0)
        assert not t.is_alive()

        with SessionLocal() as check_db:
            assert check_db.get(ProcessingJob, j1.id).status == "completed"
            assert check_db.get(ProcessingJob, j2.id).status == "queued"

        # CLI --once mode finishes remaining job j2
        cli_worker = ProcessingWorker(session_factory=SessionLocal, storage=storage, runtime=runtime)
        res = cli_worker.run_once()
        assert res is not None and res.outcome == "completed"
        with SessionLocal() as check_db:
            assert check_db.get(ProcessingJob, j2.id).status == "completed"
    finally:
        engine.dispose()


def test_sync_process_document_version_preserved(tmp_path: pathlib.Path) -> None:
    runtime = _make_runtime(tmp_path)
    storage = LocalFilesystemStorage(runtime.storage_root)
    engine, SessionLocal = _setup_migrated_db(runtime)
    try:
        with SessionLocal() as db:
            ids = _seed_tenant_document_version(db, storage)
            user = db.get(User, ids["user_id"])
            assert user is not None
            resp = process_document_version(
                db,
                storage=storage,
                runtime=runtime,
                user=user,
                matter_id=ids["matter_id"],
                document_id=ids["document_id"],
                version_id=ids["version_id"],
                language="en",
            )
            assert resp.processing_status == "completed"
            assert resp.page_count == 2
            assert resp.chunk_count >= 1
    finally:
        engine.dispose()


def test_worker_module_does_not_eagerly_import_heavy_ai_packages() -> None:
    code = (
        "import sys; "
        "import vaidh.worker; "
        "import vaidh.worker.queue_service; "
        "import vaidh.worker.runner; "
        "heavy = ['easyocr', 'spacy', 'torch', 'PIL', 'numpy', 'rank_bm25', 'sentence_transformers', 'faiss']; "
        "loaded = [m for m in heavy if m in sys.modules]; "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_expired_lease_cannot_be_resurrected_by_late_heartbeat_and_reaper_checks_token_epoch(
    tmp_path: pathlib.Path,
) -> None:
    from vaidh.api.processing_service import renew_processing_lease

    runtime = _make_runtime(tmp_path, processing_lease_ttl_seconds=5)
    storage = LocalFilesystemStorage(runtime.storage_root)
    engine, SessionLocal = _setup_migrated_db(runtime)
    t0 = datetime(2026, 4, 2, 9, 0, 0, tzinfo=timezone.utc)
    try:
        with SessionLocal() as db:
            ids = _seed_tenant_document_version(db, storage)
            job = enqueue_processing_job(
                db,
                organization_id=ids["organization_id"],
                matter_id=ids["matter_id"],
                document_id=ids["document_id"],
                version_id=ids["version_id"],
                runtime=runtime,
                clock=lambda: t0,
            )
            claimed = claim_next_processing_job(db, runtime=runtime, worker_id="w-exp-hb", clock=lambda: t0)
            assert claimed is not None

            # Late heartbeat at t0 + 10s (> ttl=5s) must FAIL rather than resurrecting the expired lease
            resurrected = renew_processing_lease(
                engine,
                version_id=ids["version_id"],
                owner_token=claimed.lease_token,
                expected_epoch=claimed.lease_epoch,
                lease_ttl_seconds=5,
                now=t0 + timedelta(seconds=10),
                job_id=job.id,
                worker_id="w-exp-hb",
            )
            assert resurrected is False

            # Simulate DocumentVersion already holding a newer lease token while old job expired:
            # reaper must NOT clear DocumentVersion's newer active lease!
            ver_row = db.get(DocumentVersion, ids["version_id"])
            assert ver_row is not None
            from vaidh.api.processing_service import _build_proc_lease, _set_proc_lease

            _set_proc_lease(
                ver_row,
                _build_proc_lease(
                    owner_kind="processing",
                    owner_token="different-newer-token",
                    epoch=99,
                    now=t0 + timedelta(seconds=8),
                    ttl_seconds=300,
                    worker_id="w-new",
                    job_id="other-job-id",
                ),
            )
            db.commit()

            reap = reap_expired_processing_jobs(db, runtime=runtime, clock=lambda: t0 + timedelta(seconds=10))
            assert reap.requeued_count == 1
            ver_after = db.get(DocumentVersion, ids["version_id"])
            assert ver_after is not None and ver_after.processing_status == "processing"
            assert _extract_proc_lease(ver_after)["owner_token"] == "different-newer-token"
            assert int(_extract_proc_lease(ver_after)["epoch"]) == 99
    finally:
        engine.dispose()


def test_terminal_cleanup_rechecks_org_concurrency_cap_and_worker_identity_unique(
    tmp_path: pathlib.Path,
) -> None:
    runtime = _make_runtime(tmp_path, worker_id="", max_concurrent_jobs_per_org=1)
    storage = LocalFilesystemStorage(runtime.storage_root)
    engine, SessionLocal = _setup_migrated_db(runtime)
    try:
        # Unset VAIDH_WORKER_ID produces distinct unique worker IDs per instance and exits cleanly when queue is empty
        w1 = ProcessingWorker(session_factory=SessionLocal, storage=storage, runtime=runtime)
        w2 = ProcessingWorker(session_factory=SessionLocal, storage=storage, runtime=runtime)
        assert w1.worker_id != w2.worker_id
        assert w1.run_once() is None

        with SessionLocal() as db:
            ids1 = _seed_tenant_document_version(db, storage, org_name="Org Cleanup", matter_code="C-1")
            org_id = ids1["organization_id"]
            uid = ids1["user_id"]

            def _extra_doc(code: str) -> dict[str, str]:
                mid, did, vid = str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())
                raw = _build_pdf([f"Clause {code}"])
                key = generate_object_key(organization_id=org_id, matter_id=mid, document_id=did, version_id=vid)
                stored = storage.put_object(key, io.BytesIO(raw))
                db.add(Matter(id=mid, organization_id=org_id, matter_code=code, title=code, created_by_user_id=uid))
                db.flush()
                db.add(Document(id=did, organization_id=org_id, matter_id=mid, document_key=f"doc-{did[:12]}", document_type="contract", title=code, lifecycle_state="active", created_by_user_id=uid))
                db.flush()
                db.add(DocumentVersion(id=vid, document_id=did, organization_id=org_id, matter_id=mid, version_number=1, version_label="v1", filename="c.pdf", sha256=stored.sha256, storage_uri=f"local://{key}", storage_backend="local", object_key=key, mime_type="application/pdf", byte_size=stored.byte_size, upload_status="stored", processing_status="pending", uploaded_by_user_id=uid, created_at=datetime.now(timezone.utc)))
                db.commit()
                return {"matter_id": mid, "document_id": did, "version_id": vid}

            ids2 = _extra_doc("C-2")
            ids3 = _extra_doc("C-3")
            j1 = enqueue_processing_job(db, organization_id=org_id, matter_id=ids1["matter_id"], document_id=ids1["document_id"], version_id=ids1["version_id"], priority=1, runtime=runtime)
            enqueue_processing_job(db, organization_id=org_id, matter_id=ids2["matter_id"], document_id=ids2["document_id"], version_id=ids2["version_id"], priority=2, runtime=runtime)
            enqueue_processing_job(db, organization_id=org_id, matter_id=ids3["matter_id"], document_id=ids3["document_id"], version_id=ids3["version_id"], priority=3, runtime=runtime)

            # Archive doc1 so j1 undergoes terminal cleanup inside claim_next_processing_job
            doc1 = db.get(Document, ids1["document_id"])
            assert doc1 is not None
            doc1.lifecycle_state = "archived"
            db.commit()

            claimed = claim_next_processing_job(db, runtime=runtime)
            assert claimed is not None and claimed.document_id == ids2["document_id"]
            assert db.get(ProcessingJob, j1.id).status == "canceled"
            # Org cap=1 must hold -> third job stays queued
            assert claim_next_processing_job(db, runtime=runtime) is None
    finally:
        engine.dispose()


def test_worker_logs_and_errors_do_not_expose_secrets_paths_or_tokens(
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    runtime = _make_runtime(tmp_path, worker_id="w-sanitize", processing_job_max_attempts=1)
    storage = LocalFilesystemStorage(runtime.storage_root)
    engine, SessionLocal = _setup_migrated_db(runtime)

    secret_token = "postgresql://user:SuperSecretPass99@db.internal/prod C:\\private\\secret\\doc.pdf"

    class _SecretLeakingExtractor:
        def extract_pages(self, **kwargs):
            raise RuntimeError(f"Crash reading {secret_token} private legal text XYZ")

    try:
        caplog.set_level("INFO", logger="vaidh.worker")
        with SessionLocal() as db:
            ids = _seed_tenant_document_version(db, storage)
            job = enqueue_processing_job(
                db,
                organization_id=ids["organization_id"],
                matter_id=ids["matter_id"],
                document_id=ids["document_id"],
                version_id=ids["version_id"],
                runtime=runtime,
            )
            claimed = claim_next_processing_job(db, runtime=runtime, worker_id="w-sanitize")
            assert claimed is not None
            res = execute_claimed_processing_job(
                db,
                claimed,
                storage=storage,
                runtime=runtime,
                pdf_extractor_factory=_SecretLeakingExtractor,
            )
            assert res.outcome == "dead_letter"
            assert "SuperSecretPass99" not in (res.error_message or "")
            assert "private legal text" not in (res.error_message or "")
            assert claimed.lease_token not in caplog.text
            assert "SuperSecretPass99" not in caplog.text
            assert str(tmp_path) not in (res.error_message or "")
            assert str(tmp_path) not in caplog.text
            assert db.get(ProcessingJob, job.id).last_error == res.error_message
    finally:
        engine.dispose()


def test_worker_cli_once_entrypoint(tmp_path: pathlib.Path) -> None:
    runtime = _make_runtime(tmp_path, worker_id="cli-test")
    engine, _ = _setup_migrated_db(runtime)
    engine.dispose()

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["VAIDH_DATABASE_URL"] = runtime.database_url
    env["VAIDH_SESSION_SECRET"] = runtime.session_secret
    env["VAIDH_STORAGE_ROOT"] = str(runtime.storage_root)
    proc = subprocess.run(
        [sys.executable, "-m", "vaidh.worker", "--once", "--worker-id", "cli-test"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_expired_lease_cannot_be_resurrected_by_late_heartbeat_and_reaper_checks_token_epoch(
    tmp_path: pathlib.Path,
) -> None:
    from vaidh.api.processing_service import renew_processing_lease

    runtime = _make_runtime(tmp_path, processing_lease_ttl_seconds=5)
    storage = LocalFilesystemStorage(runtime.storage_root)
    engine, SessionLocal = _setup_migrated_db(runtime)
    t0 = datetime(2026, 4, 2, 9, 0, 0, tzinfo=timezone.utc)
    try:
        with SessionLocal() as db:
            ids = _seed_tenant_document_version(db, storage)
            job = enqueue_processing_job(
                db,
                organization_id=ids["organization_id"],
                matter_id=ids["matter_id"],
                document_id=ids["document_id"],
                version_id=ids["version_id"],
                runtime=runtime,
                clock=lambda: t0,
            )
            claimed = claim_next_processing_job(db, runtime=runtime, worker_id="w-exp-hb", clock=lambda: t0)
            assert claimed is not None

            # Late heartbeat at t0 + 10s (> ttl=5s) must FAIL rather than resurrecting the expired lease
            resurrected = renew_processing_lease(
                engine,
                version_id=ids["version_id"],
                owner_token=claimed.lease_token,
                expected_epoch=claimed.lease_epoch,
                lease_ttl_seconds=5,
                now=t0 + timedelta(seconds=10),
                job_id=job.id,
                worker_id="w-exp-hb",
            )
            assert resurrected is False

            # Simulate DocumentVersion already holding a newer lease token while old job expired:
            # reaper must NOT clear DocumentVersion's newer active lease!
            ver_row = db.get(DocumentVersion, ids["version_id"])
            assert ver_row is not None
            from vaidh.api.processing_service import _build_proc_lease, _set_proc_lease

            _set_proc_lease(
                ver_row,
                _build_proc_lease(
                    owner_kind="processing",
                    owner_token="different-newer-token",
                    epoch=99,
                    now=t0 + timedelta(seconds=8),
                    ttl_seconds=300,
                    worker_id="w-new",
                    job_id="other-job-id",
                ),
            )
            db.commit()

            reap = reap_expired_processing_jobs(db, runtime=runtime, clock=lambda: t0 + timedelta(seconds=10))
            assert reap.requeued_count == 1
            ver_after = db.get(DocumentVersion, ids["version_id"])
            assert ver_after is not None and ver_after.processing_status == "processing"
            assert _extract_proc_lease(ver_after)["owner_token"] == "different-newer-token"
            assert int(_extract_proc_lease(ver_after)["epoch"]) == 99
    finally:
        engine.dispose()


def test_terminal_cleanup_rechecks_org_concurrency_cap_and_worker_identity_unique(
    tmp_path: pathlib.Path,
) -> None:
    runtime = _make_runtime(tmp_path, worker_id="", max_concurrent_jobs_per_org=1)
    storage = LocalFilesystemStorage(runtime.storage_root)
    engine, SessionLocal = _setup_migrated_db(runtime)
    try:
        # Unset VAIDH_WORKER_ID produces distinct unique worker IDs per instance and exits cleanly when queue is empty
        w1 = ProcessingWorker(session_factory=SessionLocal, storage=storage, runtime=runtime)
        w2 = ProcessingWorker(session_factory=SessionLocal, storage=storage, runtime=runtime)
        assert w1.worker_id != w2.worker_id
        assert w1.run_once() is None

        with SessionLocal() as db:
            ids1 = _seed_tenant_document_version(db, storage, org_name="Org Cleanup", matter_code="C-1")
            org_id = ids1["organization_id"]
            uid = ids1["user_id"]

            def _extra_doc(code: str) -> dict[str, str]:
                mid, did, vid = str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())
                raw = _build_pdf([f"Clause {code}"])
                key = generate_object_key(organization_id=org_id, matter_id=mid, document_id=did, version_id=vid)
                stored = storage.put_object(key, io.BytesIO(raw))
                db.add(Matter(id=mid, organization_id=org_id, matter_code=code, title=code, created_by_user_id=uid))
                db.flush()
                db.add(Document(id=did, organization_id=org_id, matter_id=mid, document_key=f"doc-{did[:12]}", document_type="contract", title=code, lifecycle_state="active", created_by_user_id=uid))
                db.flush()
                db.add(DocumentVersion(id=vid, document_id=did, organization_id=org_id, matter_id=mid, version_number=1, version_label="v1", filename="c.pdf", sha256=stored.sha256, storage_uri=f"local://{key}", storage_backend="local", object_key=key, mime_type="application/pdf", byte_size=stored.byte_size, upload_status="stored", processing_status="pending", uploaded_by_user_id=uid, created_at=datetime.now(timezone.utc)))
                db.commit()
                return {"matter_id": mid, "document_id": did, "version_id": vid}

            ids2 = _extra_doc("C-2")
            ids3 = _extra_doc("C-3")
            j1 = enqueue_processing_job(db, organization_id=org_id, matter_id=ids1["matter_id"], document_id=ids1["document_id"], version_id=ids1["version_id"], priority=1, runtime=runtime)
            enqueue_processing_job(db, organization_id=org_id, matter_id=ids2["matter_id"], document_id=ids2["document_id"], version_id=ids2["version_id"], priority=2, runtime=runtime)
            enqueue_processing_job(db, organization_id=org_id, matter_id=ids3["matter_id"], document_id=ids3["document_id"], version_id=ids3["version_id"], priority=3, runtime=runtime)

            # Archive doc1 so j1 undergoes terminal cleanup inside claim_next_processing_job
            doc1 = db.get(Document, ids1["document_id"])
            assert doc1 is not None
            doc1.lifecycle_state = "archived"
            db.commit()

            claimed = claim_next_processing_job(db, runtime=runtime)
            assert claimed is not None and claimed.document_id == ids2["document_id"]
            assert db.get(ProcessingJob, j1.id).status == "canceled"
            # Org cap=1 must hold -> third job stays queued
            assert claim_next_processing_job(db, runtime=runtime) is None
    finally:
        engine.dispose()


def test_worker_logs_and_errors_do_not_expose_secrets_paths_or_tokens(
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    runtime = _make_runtime(tmp_path, worker_id="w-sanitize", processing_job_max_attempts=1)
    storage = LocalFilesystemStorage(runtime.storage_root)
    engine, SessionLocal = _setup_migrated_db(runtime)

    secret_token = "postgresql://user:SuperSecretPass99@db.internal/prod C:\\private\\secret\\doc.pdf"

    class _SecretLeakingExtractor:
        def extract_pages(self, **kwargs):
            raise RuntimeError(f"Crash reading {secret_token} private legal text XYZ")

    try:
        caplog.set_level("INFO", logger="vaidh.worker")
        with SessionLocal() as db:
            ids = _seed_tenant_document_version(db, storage)
            job = enqueue_processing_job(
                db,
                organization_id=ids["organization_id"],
                matter_id=ids["matter_id"],
                document_id=ids["document_id"],
                version_id=ids["version_id"],
                runtime=runtime,
            )
            claimed = claim_next_processing_job(db, runtime=runtime, worker_id="w-sanitize")
            assert claimed is not None
            res = execute_claimed_processing_job(
                db,
                claimed,
                storage=storage,
                runtime=runtime,
                pdf_extractor_factory=_SecretLeakingExtractor,
            )
            assert res.outcome == "dead_letter"
            assert "SuperSecretPass99" not in (res.error_message or "")
            assert "private legal text" not in (res.error_message or "")
            assert claimed.lease_token not in caplog.text
            assert "SuperSecretPass99" not in caplog.text
            assert str(tmp_path) not in (res.error_message or "")
            assert str(tmp_path) not in caplog.text
            assert db.get(ProcessingJob, job.id).last_error == res.error_message
    finally:
        engine.dispose()
