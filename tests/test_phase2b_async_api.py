"""Phase 2B.4 tests: asynchronous processing dispatch, job status/listing, manual retry, and isolation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import os
import pathlib
import subprocess
import sys
import threading

from fastapi.testclient import TestClient
import pymupdf
import pytest
from sqlalchemy import select

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vaidh.api.app import create_app
from vaidh.config.runtime import RuntimeConfig
from vaidh.db.models import (
    Document,
    DocumentChunk,
    DocumentEntity,
    DocumentVersion,
    OrganizationMembership,
    ProcessingJob,
    SecurityAuditEvent,
)
from vaidh.storage.base import StorageIOError
from vaidh.worker import run_next_processing_job


def _make_runtime(
    tmp_path: pathlib.Path,
    *,
    processing_job_max_attempts: int = 2,
    processing_rate_limit_max_attempts: int = 50,
) -> RuntimeConfig:
    db_path = tmp_path / "phase2b4_async_api.sqlite"
    return RuntimeConfig(
        env="test",
        demo_mode=False,
        database_url=f"sqlite:///{db_path.as_posix()}",
        session_secret="test-phase2b4-async-api-secret-0123456789abcdef",
        session_ttl_hours=24,
        cookie_secure=False,
        cors_origins=("http://localhost:8501",),
        api_host="127.0.0.1",
        api_port=8000,
        processing_job_max_attempts=processing_job_max_attempts,
        processing_rate_limit_max_attempts=processing_rate_limit_max_attempts,
        storage_backend="local",
        storage_root=tmp_path / "private_documents",
    )


def _register(
    client: TestClient,
    email: str,
    *,
    org_name: str,
    full_name: str = "Lex Counsel",
) -> tuple[dict, dict[str, str]]:
    res = client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": "StrongLegalPassword!2026",
            "full_name": full_name,
            "organization_name": org_name,
        },
    )
    assert res.status_code == 201, res.text
    body = res.json()
    return body, {"Authorization": f"Bearer {body['access_token']}"}


def _create_matter(client: TestClient, hdr: dict[str, str], org_id: str, code: str) -> str:
    res = client.post(
        "/api/v1/matters",
        json={"organization_id": org_id, "matter_code": code, "title": f"Matter {code}"},
        headers=hdr,
    )
    assert res.status_code == 201, res.text
    return res.json()["id"]


def _build_pdf(pages_text: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    raw = doc.tobytes()
    doc.close()
    return raw


def test_async_dispatch_returns_202_without_sync_processing_and_persists_job(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt = _make_runtime(tmp_path)
    app = create_app(runtime_config=rt, auto_migrate=True)

    # Ensure synchronous processing pipeline is NEVER called during HTTP dispatch
    def _forbid_sync(*args, **kwargs):
        raise AssertionError("Synchronous process_document_version must not run in async API endpoints.")

    monkeypatch.setattr("vaidh.api.processing_service.process_document_version", _forbid_sync)

    pdf_bytes = _build_pdf(["Settlement Deed dated 01 June 2026 for INR 150,000 under Section 74."])
    with TestClient(app) as client:
        owner, hdr = _register(client, "async.dispatch@v2.example", org_name="Dispatch Org")
        org_id = owner["organizations"][0]["id"]
        matter_id = _create_matter(client, hdr, org_id, "DISP-1")
        up = client.post(
            f"/api/v1/matters/{matter_id}/documents/upload",
            files={"file": ("deed.pdf", pdf_bytes, "application/pdf")},
            headers=hdr,
        )
        assert up.status_code == 201
        doc_id, ver_id = up.json()["document_id"], up.json()["version_id"]

        res = client.post(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{ver_id}/process",
            json={"language": "en", "force_ocr": False, "priority": 25},
            headers=hdr,
        )
        assert res.status_code == 202, res.text
        body = res.json()
        assert body["status"] == "queued"
        assert body["document_id"] == doc_id
        assert body["version_id"] == ver_id
        assert body["matter_id"] == matter_id
        assert body["organization_id"] == org_id
        assert body["language"] == "en"
        assert body["force_ocr"] is False
        assert body["priority"] == 25
        assert body["attempt_count"] == 0
        assert body["next_eligible_retry_at"] is not None
        for sensitive_key in ("lease_token", "lease_epoch", "lease_expires_at", "worker_id", "object_key", "extracted_text"):
            assert sensitive_key not in body

        # Duplicate dispatch returns deterministic 409 Conflict without creating a second job
        dup = client.post(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{ver_id}/process",
            headers=hdr,
        )
        assert dup.status_code == 409

        # Separate document upload happens AFTER worker executes ver_id so priority=10 hi force_ocr stays queued

    # Job persists across sessions with zero chunks extracted during API request
    with app.state.session_factory() as db:
        jobs = db.scalars(select(ProcessingJob).where(ProcessingJob.document_version_id == ver_id)).all()
        assert len(jobs) == 1 and jobs[0].id == body["job_id"]
        assert db.scalars(select(DocumentChunk).where(DocumentChunk.document_version_id == ver_id)).all() == []
        ev = db.scalar(
            select(SecurityAuditEvent).where(
                SecurityAuditEvent.target_resource_id == body["job_id"],
                SecurityAuditEvent.event_type == "processing_job_queued",
            )
        )
        assert ev is not None and ev.outcome == "allowed"
        assert "lease_token" not in (ev.metadata_json or {})

    # Standalone worker executes the native PDF job and persists chunks & entities cleanly
    with app.state.session_factory() as wdb:
        wres = run_next_processing_job(wdb, storage=app.state.storage_backend, runtime=rt, worker_id="w-disp")
        assert wres is not None and wres.outcome == "completed"
        chunks = wdb.scalars(select(DocumentChunk).where(DocumentChunk.document_version_id == ver_id)).all()
        entities = wdb.scalars(select(DocumentEntity).where(DocumentEntity.document_version_id == ver_id)).all()
        assert len(chunks) >= 1 and len(entities) >= 3

    with TestClient(app) as client:
        lg = client.post(
            "/api/v1/auth/login",
            json={"email": "async.dispatch@v2.example", "password": "StrongLegalPassword!2026"},
        )
        hdr2 = {"Authorization": f"Bearer {lg.json()['access_token']}"}
        st = client.get(f"/api/v1/matters/{matter_id}/processing-jobs/{body['job_id']}", headers=hdr2)
        assert st.status_code == 200
        assert st.json()["status"] == "completed"
        assert st.json()["next_eligible_retry_at"] is None
        assert st.json()["completed_at"] is not None

        ver_st = client.get(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{ver_id}/processing",
            headers=hdr2,
        )
        assert ver_st.status_code == 200
        assert ver_st.json()["processing_status"] == "completed"
        assert ver_st.json()["chunk_count"] >= 1
        assert ver_st.json()["entity_count"] >= 3
        assert ver_st.json()["latest_job_id"] == body["job_id"]
        assert ver_st.json()["latest_job_status"] == "completed"

        # Verify force_ocr=True, language="hi", priority=10 persistence on queued dispatch
        up_ocr = client.post(
            f"/api/v1/matters/{matter_id}/documents/upload",
            files={"file": ("ocr_flag.pdf", _build_pdf(["Separate contract document with INR 50,000 dated 02 June 2026."]), "application/pdf")},
            headers=hdr2,
        )
        assert up_ocr.status_code == 201
        res_ocr = client.post(
            f"/api/v1/matters/{matter_id}/documents/{up_ocr.json()['document_id']}/versions/{up_ocr.json()['version_id']}/process",
            json={"language": "hi", "force_ocr": True, "priority": 10},
            headers=hdr2,
        )
        assert res_ocr.status_code == 202
        assert res_ocr.json()["language"] == "hi" and res_ocr.json()["force_ocr"] is True and res_ocr.json()["priority"] == 10

        # Already-completed version returns 409 on ordinary /process dispatch
        assert (
            client.post(
                f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{ver_id}/process",
                headers=hdr2,
            ).status_code
            == 409
        )


def test_concurrent_duplicate_dispatch_archived_invalid_states(tmp_path: pathlib.Path) -> None:
    rt = _make_runtime(tmp_path)
    app = create_app(runtime_config=rt, auto_migrate=True)
    with TestClient(app) as client:
        owner, hdr = _register(client, "conc.disp@v2.example", org_name="Conc Dispatch Org")
        org_id = owner["organizations"][0]["id"]
        matter_id = _create_matter(client, hdr, org_id, "CONC-D")
        up1 = client.post(
            f"/api/v1/matters/{matter_id}/documents/upload",
            files={"file": ("c1.pdf", _build_pdf(["Concurrent dispatch legal agreement clause for INR 10,000 dated 01 June 2026."]), "application/pdf")},
            headers=hdr,
        )
        up2 = client.post(
            f"/api/v1/matters/{matter_id}/documents/upload",
            files={"file": ("c2.pdf", _build_pdf(["Archived legal agreement clause for INR 20,000 dated 02 June 2026."]), "application/pdf")},
            headers=hdr,
        )
        d1, v1 = up1.json()["document_id"], up1.json()["version_id"]
        d2, v2 = up2.json()["document_id"], up2.json()["version_id"]

        # Archived document rejected with 409
        assert client.post(f"/api/v1/matters/{matter_id}/documents/{d2}/archive", headers=hdr).status_code == 200
        assert (
            client.post(
                f"/api/v1/matters/{matter_id}/documents/{d2}/versions/{v2}/process",
                headers=hdr,
            ).status_code
            == 409
        )

        # Invalid language rejected with 422
        assert (
            client.post(
                f"/api/v1/matters/{matter_id}/documents/{d1}/versions/{v1}/process",
                json={"language": "fr"},
                headers=hdr,
            ).status_code
            == 422
        )

        # Concurrent racing dispatches on same version create exactly ONE job
        barrier = threading.Barrier(4)

        def _post_dispatch(_idx: int) -> int:
            barrier.wait(timeout=5.0)
            return client.post(
                f"/api/v1/matters/{matter_id}/documents/{d1}/versions/{v1}/process",
                headers=hdr,
            ).status_code

        with ThreadPoolExecutor(max_workers=4) as pool:
            statuses = list(pool.map(_post_dispatch, range(4)))

        assert sorted(statuses) == [202, 409, 409, 409]
        with app.state.session_factory() as db:
            assert len(db.scalars(select(ProcessingJob).where(ProcessingJob.document_version_id == v1)).all()) == 1


def test_job_status_listing_filters_pagination_and_tenant_isolation(tmp_path: pathlib.Path) -> None:
    rt = _make_runtime(tmp_path)
    app = create_app(runtime_config=rt, auto_migrate=True)
    with TestClient(app) as client:
        owner_a, hdr_a = _register(client, "list.a@v2.example", org_name="Org List A")
        org_a = owner_a["organizations"][0]["id"]
        m_a = _create_matter(client, hdr_a, org_a, "LIST-A")

        viewer_a, hdr_v = _register(client, "view.list@v2.example", org_name="Org Viewer Temp")
        with app.state.session_factory() as db:
            db.add(OrganizationMembership(organization_id=org_a, user_id=viewer_a["user"]["id"], role="viewer"))
            db.commit()
        assert (
            client.post(
                f"/api/v1/matters/{m_a}/members",
                json={"email": "view.list@v2.example", "role": "viewer"},
                headers=hdr_a,
            ).status_code
            == 201
        )

        owner_b, hdr_b = _register(client, "list.b@v2.example", org_name="Org List B")
        org_b = owner_b["organizations"][0]["id"]
        m_b = _create_matter(client, hdr_b, org_b, "LIST-B")

        up_a1 = client.post(
            f"/api/v1/matters/{m_a}/documents/upload",
            files={"file": ("a1.pdf", _build_pdf(["Matter A document 1 settlement contract for INR 50,000 dated 01 June 2026."]), "application/pdf")},
            headers=hdr_a,
        )
        up_a2 = client.post(
            f"/api/v1/matters/{m_a}/documents/upload",
            files={"file": ("a2.pdf", _build_pdf(["Matter A document 2 supplemental addendum dated 02 June 2026."]), "application/pdf")},
            headers=hdr_a,
        )
        up_b1 = client.post(
            f"/api/v1/matters/{m_b}/documents/upload",
            files={"file": ("b1.pdf", _build_pdf(["Matter B document 1 confidential notice dated 03 June 2026."]), "application/pdf")},
            headers=hdr_b,
        )
        da1, va1 = up_a1.json()["document_id"], up_a1.json()["version_id"]
        da2, va2 = up_a2.json()["document_id"], up_a2.json()["version_id"]
        db1, vb1 = up_b1.json()["document_id"], up_b1.json()["version_id"]

        ja1 = client.post(
            f"/api/v1/matters/{m_a}/documents/{da1}/versions/{va1}/process",
            json={"priority": 10},
            headers=hdr_a,
        ).json()["job_id"]
        ja2 = client.post(
            f"/api/v1/matters/{m_a}/documents/{da2}/versions/{va2}/process",
            json={"priority": 50},
            headers=hdr_a,
        ).json()["job_id"]
        jb1 = client.post(
            f"/api/v1/matters/{m_b}/documents/{db1}/versions/{vb1}/process",
            json={"priority": 50},
            headers=hdr_b,
        ).json()["job_id"]

        # Complete highest-priority job ja1 in Matter A so Matter A has both completed and queued jobs
        with app.state.session_factory() as wdb:
            wres_list = run_next_processing_job(wdb, storage=app.state.storage_backend, runtime=rt, worker_id="w-list")
            assert wres_list is not None and wres_list.outcome == "completed"
            assert wres_list.job_id == ja1

        # Viewer in Matter A can list and inspect jobs, cannot trigger /retry
        assert client.get(f"/api/v1/matters/{m_a}/processing-jobs/{ja1}", headers=hdr_v).status_code == 200
        assert client.get(f"/api/v1/matters/{m_a}/processing-jobs", headers=hdr_v).status_code == 200
        assert client.post(f"/api/v1/matters/{m_a}/processing-jobs/{ja1}/retry", headers=hdr_v).status_code == 403

        # Pagination + filters
        p1 = client.get(f"/api/v1/matters/{m_a}/processing-jobs?limit=1&offset=0", headers=hdr_a)
        p2 = client.get(f"/api/v1/matters/{m_a}/processing-jobs?limit=1&offset=1", headers=hdr_a)
        assert p1.status_code == 200 and p2.status_code == 200
        assert p1.json()["total"] == 2 and len(p1.json()["items"]) == 1
        assert len(p2.json()["items"]) == 1
        assert p1.json()["items"][0]["job_id"] != p2.json()["items"][0]["job_id"]

        by_doc = client.get(f"/api/v1/matters/{m_a}/processing-jobs?document_id={da2}", headers=hdr_a).json()
        assert by_doc["total"] == 1 and by_doc["items"][0]["job_id"] == ja2

        by_status = client.get(f"/api/v1/matters/{m_a}/processing-jobs?status=completed", headers=hdr_a).json()
        assert by_status["total"] == 1 and by_status["items"][0]["job_id"] == ja1

        # Cross-org & guessed-ID access MUST be denied and audited
        assert client.get(f"/api/v1/matters/{m_a}/processing-jobs/{ja1}", headers=hdr_b).status_code == 403
        assert client.get(f"/api/v1/matters/{m_a}/processing-jobs", headers=hdr_b).status_code == 403
        guessed = client.get(f"/api/v1/matters/{m_b}/processing-jobs/{ja1}", headers=hdr_b)
        assert guessed.status_code == 404
        assert jb1 not in guessed.text

        assert client.get(f"/api/v1/matters/{m_a}/processing-jobs?status=bogus", headers=hdr_a).status_code == 422

    with app.state.session_factory() as db:
        denied_ev = db.scalar(
            select(SecurityAuditEvent).where(
                SecurityAuditEvent.event_type == "processing_job_status_denied",
                SecurityAuditEvent.target_resource_id == ja1,
            )
        )
        assert denied_ev is not None and denied_ev.outcome == "blocked"


def test_manual_retry_dead_letter_job_csrf_rbac_and_history_preservation(tmp_path: pathlib.Path) -> None:
    rt = _make_runtime(tmp_path, processing_job_max_attempts=1)
    app = create_app(runtime_config=rt, auto_migrate=True)

    class _FailIOExtractor:
        def extract_pages(self, **kwargs):
            raise StorageIOError("Temporary storage read outage")

    with TestClient(app) as client:
        owner_a, hdr_a = _register(client, "dlq.a@v2.example", org_name="DLQ Firm A")
        org_a = owner_a["organizations"][0]["id"]
        m_a = _create_matter(client, hdr_a, org_a, "DLQ-A")

        owner_b, hdr_b = _register(client, "dlq.b@v2.example", org_name="DLQ Firm B")
        org_b = owner_b["organizations"][0]["id"]
        m_b = _create_matter(client, hdr_b, org_b, "DLQ-B")

        up_a = client.post(
            f"/api/v1/matters/{m_a}/documents/upload",
            files={"file": ("dlq.pdf", _build_pdf(["Manual retry contract INR 220,000 dated 03 July 2026."]), "application/pdf")},
            headers=hdr_a,
        )
        da, va = up_a.json()["document_id"], up_a.json()["version_id"]

        # Dispatch & drive first job to dead_letter
        j1_resp = client.post(f"/api/v1/matters/{m_a}/documents/{da}/versions/{va}/process", headers=hdr_a)
        assert j1_resp.status_code == 202
        j1_id = j1_resp.json()["job_id"]

        with app.state.session_factory() as wdb:
            wres = run_next_processing_job(
                wdb,
                storage=app.state.storage_backend,
                runtime=rt,
                worker_id="w-dlq",
                pdf_extractor_factory=_FailIOExtractor,
            )
            assert wres is not None and wres.outcome == "dead_letter"

        # Cross-org/cross-matter retry denied (403 on foreign matter, 404 on own matter with guessed job_id)
        assert client.post(f"/api/v1/matters/{m_a}/processing-jobs/{j1_id}/retry", headers=hdr_b).status_code == 403
        assert client.post(f"/api/v1/matters/{m_b}/processing-jobs/{j1_id}/retry", headers=hdr_b).status_code == 404

        # Cookie auth requires CSRF for manual retry
        with TestClient(app) as cookie_client:
            lg = cookie_client.post(
                "/api/v1/auth/login",
                json={"email": "dlq.a@v2.example", "password": "StrongLegalPassword!2026"},
            )
            assert lg.status_code == 200
            assert cookie_client.post(f"/api/v1/matters/{m_a}/processing-jobs/{j1_id}/retry").status_code == 403
            csrf = cookie_client.cookies.get("vaidh_csrf")
            retry_res = cookie_client.post(
                f"/api/v1/matters/{m_a}/processing-jobs/{j1_id}/retry",
                headers={"X-CSRF-Token": csrf},
            )
            assert retry_res.status_code == 202, retry_res.text
            j2_id = retry_res.json()["job_id"]
            assert j2_id != j1_id
            assert retry_res.json()["parent_job_id"] == j1_id
            assert retry_res.json()["attempt_count"] == 0
            assert retry_res.json()["status"] == "queued"

        # Retrying non-dead_letter j2 (queued) or completed job must fail with 409
        assert client.post(f"/api/v1/matters/{m_a}/processing-jobs/{j2_id}/retry", headers=hdr_a).status_code == 409

        # Execute j2 to completion; verify historical dead_letter j1 row stays completely intact
        with app.state.session_factory() as wdb:
            wres2 = run_next_processing_job(wdb, storage=app.state.storage_backend, runtime=rt, worker_id="w-dlq-ok")
            assert wres2 is not None and wres2.outcome == "completed"

        assert client.post(f"/api/v1/matters/{m_a}/processing-jobs/{j1_id}/retry", headers=hdr_a).status_code == 409

        # Archived document dead_letter job cannot be retried
        up_arch = client.post(
            f"/api/v1/matters/{m_a}/documents/upload",
            files={"file": ("arch_dlq.pdf", _build_pdf(["Archived dead-letter settlement agreement dated 04 July 2026 for INR 95,000."]), "application/pdf")},
            headers=hdr_a,
        )
        d_arch, v_arch = up_arch.json()["document_id"], up_arch.json()["version_id"]
        j_arch = client.post(f"/api/v1/matters/{m_a}/documents/{d_arch}/versions/{v_arch}/process", headers=hdr_a).json()["job_id"]
        with app.state.session_factory() as wdb:
            assert run_next_processing_job(wdb, storage=app.state.storage_backend, runtime=rt, worker_id="w-arch-fail", pdf_extractor_factory=_FailIOExtractor).outcome == "dead_letter"
        assert client.post(f"/api/v1/matters/{m_a}/documents/{d_arch}/archive", headers=hdr_a).status_code == 200
        assert client.post(f"/api/v1/matters/{m_a}/processing-jobs/{j_arch}/retry", headers=hdr_a).status_code == 409

    with app.state.session_factory() as db:
        orig_j1 = db.get(ProcessingJob, j1_id)
        new_j2 = db.get(ProcessingJob, j2_id)
        assert orig_j1 is not None and new_j2 is not None
        assert orig_j1.status == "dead_letter"
        assert orig_j1.dead_lettered_at is not None
        assert orig_j1.attempt_count == 1
        assert new_j2.status == "completed"
        assert new_j2.parent_job_id == orig_j1.id
        ev_manual = db.scalar(
            select(SecurityAuditEvent).where(
                SecurityAuditEvent.target_resource_id == j2_id,
                SecurityAuditEvent.event_type == "processing_job_manual_retry_queued",
            )
        )
        assert ev_manual is not None and ev_manual.outcome == "allowed"


def test_streamlit_async_poll_helpers_bounded_and_api_import_isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    import vaidh.api.async_client as async_client

    calls: list[str] = []

    def _fake_fetch(api_base_url, bearer_token, *, matter_id, job_id):
        calls.append(job_id)
        if len(calls) < 3:
            return 200, {"job_id": job_id, "status": "running"}
        return 200, {"job_id": job_id, "status": "completed"}

    monkeypatch.setattr(async_client, "fetch_async_processing_job", _fake_fetch)
    monkeypatch.setattr(async_client.time, "sleep", lambda _s: None)
    code, body, polls_done = async_client.poll_job_status_bounded(
        "http://127.0.0.1:8000",
        "tok",
        matter_id="m1",
        job_id="j1",
        max_polls=5,
        interval_seconds=0.2,
    )
    assert code == 200 and body["status"] == "completed" and polls_done == 3

    # Verify vaidh.api.app and vaidh.api.async_client stay isolated from Streamlit and heavy ML packages
    code_check = (
        "import sys; "
        "import vaidh.api.app; "
        "import vaidh.api.async_client; "
        "heavy = ['streamlit', 'easyocr', 'spacy', 'torch', 'PIL', 'numpy', 'rank_bm25', 'sentence_transformers', 'faiss']; "
        "loaded = [m for m in heavy if m in sys.modules]; "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-c", code_check],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_concurrent_manual_retry_single_child_guarantee_and_already_retried_parent_rejected(
    tmp_path: pathlib.Path,
) -> None:
    rt = _make_runtime(tmp_path, processing_job_max_attempts=1)
    app = create_app(runtime_config=rt, auto_migrate=True)

    class _FailIOExtractor:
        def extract_pages(self, **kwargs):
            raise StorageIOError("Transient fault")

    with TestClient(app) as client:
        owner, hdr = _register(client, "retry.race@v2.example", org_name="Retry Race Org")
        org_id = owner["organizations"][0]["id"]
        m_id = _create_matter(client, hdr, org_id, "RACE-R")
        up = client.post(
            f"/api/v1/matters/{m_id}/documents/upload",
            files={"file": ("race.pdf", _build_pdf(["Concurrent manual retry legal addendum dated 05 July 2026 for INR 115,000."]), "application/pdf")},
            headers=hdr,
        )
        d_id, v_id = up.json()["document_id"], up.json()["version_id"]

        j1_id = client.post(f"/api/v1/matters/{m_id}/documents/{d_id}/versions/{v_id}/process", headers=hdr).json()["job_id"]
        with app.state.session_factory() as wdb:
            r1 = run_next_processing_job(wdb, storage=app.state.storage_backend, runtime=rt, worker_id="w-r1", pdf_extractor_factory=_FailIOExtractor)
            assert r1 is not None and r1.outcome == "dead_letter"

        # 4 concurrent retry calls on dead-lettered parent j1 -> exactly 1 child created (202) and 3 conflicts (409)
        barrier = threading.Barrier(4)

        def _retry_once(_idx: int):
            barrier.wait(timeout=5.0)
            return client.post(f"/api/v1/matters/{m_id}/processing-jobs/{j1_id}/retry", headers=hdr)

        with ThreadPoolExecutor(max_workers=4) as pool:
            resps = list(pool.map(_retry_once, range(4)))

        assert sorted(r.status_code for r in resps) == [202, 409, 409, 409]
        j2_id = next(r.json()["job_id"] for r in resps if r.status_code == 202)

        # Even if j2 also transitions to dead_letter, re-retrying older parent j1 is blocked (linear chain only)
        with app.state.session_factory() as wdb:
            r2 = run_next_processing_job(wdb, storage=app.state.storage_backend, runtime=rt, worker_id="w-r2", pdf_extractor_factory=_FailIOExtractor)
            assert r2 is not None and r2.job_id == j2_id and r2.outcome == "dead_letter"

        old_parent_retry = client.post(f"/api/v1/matters/{m_id}/processing-jobs/{j1_id}/retry", headers=hdr)
        assert old_parent_retry.status_code == 409

        # Retrying latest dead-lettered job j2 succeeds and forms linear j1 -> j2 -> j3 chain
        latest_retry = client.post(f"/api/v1/matters/{m_id}/processing-jobs/{j2_id}/retry", headers=hdr)
        assert latest_retry.status_code == 202
        assert latest_retry.json()["parent_job_id"] == j2_id


def test_utc_timestamp_normalization_date_filters_and_ui_url_scheme_validation(tmp_path: pathlib.Path) -> None:
    import vaidh.api.async_client as async_client

    # Non-http(s) backend URL and missing token are rejected cleanly without streamlit
    bad_code, bad_body = async_client.call_backend_json("GET", "file:///etc/passwd", bearer_token="tok")
    assert bad_code == 400 and "http or https" in bad_body["detail"]
    tok_code, tok_body = async_client.call_backend_json("GET", "http://127.0.0.1:8000/test", bearer_token="  ")
    assert tok_code == 401 and "Bearer token" in tok_body["detail"]

    rt = _make_runtime(tmp_path)
    app = create_app(runtime_config=rt, auto_migrate=True)
    with TestClient(app) as client:
        owner, hdr = _register(client, "tz.filter@v2.example", org_name="TZ Filter Org")
        org_id = owner["organizations"][0]["id"]
        m_id = _create_matter(client, hdr, org_id, "TZ-1")
        up = client.post(
            f"/api/v1/matters/{m_id}/documents/upload",
            files={"file": ("tz.pdf", _build_pdf(["UTC timestamp verification legal contract dated 06 July 2026 for INR 80,000."]), "application/pdf")},
            headers=hdr,
        )
        d_id, v_id = up.json()["document_id"], up.json()["version_id"]

        disp = client.post(f"/api/v1/matters/{m_id}/documents/{d_id}/versions/{v_id}/process", headers=hdr)
        assert disp.status_code == 202
        body = disp.json()
        q_dt = datetime.fromisoformat(body["queued_at"])
        avail_dt = datetime.fromisoformat(body["next_eligible_retry_at"])
        assert q_dt.tzinfo is not None and avail_dt.tzinfo is not None

        # Valid date window finds the job; reversed window returns 422
        q_from = (q_dt - timedelta(minutes=1)).isoformat()
        q_to = (q_dt + timedelta(minutes=1)).isoformat()
        listed = client.get(
            f"/api/v1/matters/{m_id}/processing-jobs",
            params={"queued_from": q_from, "queued_to": q_to},
            headers=hdr,
        )
        assert listed.status_code == 200 and listed.json()["total"] == 1

        rev = client.get(
            f"/api/v1/matters/{m_id}/processing-jobs",
            params={"queued_from": q_to, "queued_to": q_from},
            headers=hdr,
        )
        assert rev.status_code == 422
