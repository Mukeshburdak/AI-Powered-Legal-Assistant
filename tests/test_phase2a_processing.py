"""Phase 2A.5 tests: persistent PDF extraction, OCR, NER, chunking, concurrency, retry, and isolation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import pathlib
import sys
import threading
import time

from fastapi.testclient import TestClient
import pymupdf
import pytest
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vaidh.api.app import create_app
from vaidh.api.deps import get_db
from vaidh.api.processing_service import process_document_version
from vaidh.config.runtime import RuntimeConfig
from vaidh.db.models import Document, DocumentChunk, DocumentEntity, DocumentVersion, OrganizationMembership, SecurityAuditEvent, User
from vaidh.db.session import create_db_engine
from vaidh.ingestion.ocr_engine import OCRBox, OCRPageResult
from vaidh.storage.local import LocalFilesystemStorage
from vaidh.worker import run_next_processing_job


def _make_runtime(
    tmp_path: pathlib.Path,
    *,
    max_ocr_pages_per_document: int = 25,
    processing_lease_ttl_seconds: int = 300,
    processing_lease_heartbeat_seconds: int = 60,
    processing_rate_limit_max_attempts: int = 30,
) -> RuntimeConfig:
    db_path = tmp_path / "phase2a5.sqlite"
    return RuntimeConfig(
        env="test",
        demo_mode=False,
        database_url=f"sqlite:///{db_path.as_posix()}",
        session_secret="test-phase2a5-processing-secret-0123456789abcdef",
        session_ttl_hours=24,
        cookie_secure=False,
        cors_origins=("http://localhost:8501",),
        api_host="127.0.0.1",
        api_port=8000,
        processing_lease_ttl_seconds=processing_lease_ttl_seconds,
        processing_lease_heartbeat_seconds=processing_lease_heartbeat_seconds,
        processing_rate_limit_max_attempts=processing_rate_limit_max_attempts,
        max_ocr_pages_per_document=max_ocr_pages_per_document,
        storage_backend="local",
        storage_root=tmp_path / "private_documents",
    )


def _register(
    client: TestClient,
    email: str,
    *,
    org_name: str,
    full_name: str = "Lex User",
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
    for page_text in pages_text:
        page = doc.new_page()
        if page_text:
            y = 72
            for line in page_text.splitlines():
                page.insert_text((72, y), line)
                y += 14
                if y > 760:
                    y = 72
    data = doc.tobytes()
    doc.close()
    return data


def _build_blank_image_pdf(num_pages: int = 1) -> bytes:
    """Create a valid PDF whose pages contain zero native selectable text (triggers OCR)."""
    doc = pymupdf.open()
    for _ in range(num_pages):
        page = doc.new_page()
        page.draw_rect(pymupdf.Rect(50, 50, 200, 120), color=(0, 0, 0), width=1.0)
    data = doc.tobytes()
    doc.close()
    return data


def test_native_pdf_processing_persists_text_chunks_entities_and_status(tmp_path: pathlib.Path) -> None:
    rt = _make_runtime(tmp_path)
    app = create_app(runtime_config=rt, auto_migrate=True)

    # Multi-page legal PDF long enough (>1600 chars) to yield >= 2 overlapping chunks + entities
    filler = "\n".join(
        [f"Paragraph {idx}: This settlement memorandum records verified contractual obligations in detail." for idx in range(1, 25)]
    )
    p1 = (
        "Agreement dated 28 March 2026 under Section 74 of the Indian Contract Act, 1872.\n"
        "Claimant Ramesh Verma demands INR 480,000 from Apex Infrastructure Ltd.\n"
        + filler
    )
    p2 = (
        "Supplemental Notice dated 30 March 2026 referencing Clause 12.\n"
        "Verified balance payable is Rs. 25,000/-.\n"
        "Confidential-Private-Marker-Must-Not-Leak-In-Status."
    )
    pdf_bytes = _build_pdf([p1, p2])

    with TestClient(app) as client:
        owner, hdr = _register(client, "proc.native@v2.example", org_name="Native Firm")
        org_id = owner["organizations"][0]["id"]
        matter_id = _create_matter(client, hdr, org_id, "MA-NAT")

        up = client.post(
            f"/api/v1/matters/{matter_id}/documents/upload",
            files={"file": ("agreement.pdf", pdf_bytes, "application/pdf")},
            headers=hdr,
        )
        assert up.status_code == 201, up.text
        doc_id = up.json()["document_id"]
        ver_id = up.json()["version_id"]

        # Initially pending with zero persisted chunks/entities
        st_before = client.get(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{ver_id}/processing",
            headers=hdr,
        )
        assert st_before.status_code == 200
        assert st_before.json()["processing_status"] == "pending"
        assert st_before.json()["chunk_count"] == 0
        assert st_before.json()["entity_count"] == 0

        # Trigger asynchronous processing dispatch (returns 202 Accepted without sync extraction)
        proc_res = client.post(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{ver_id}/process",
            json={"language": "en", "force_ocr": False},
            headers=hdr,
        )
        assert proc_res.status_code == 202, proc_res.text
        job_body = proc_res.json()
        assert job_body["status"] == "queued"
        assert job_body["document_id"] == doc_id
        assert job_body["version_id"] == ver_id
        assert "lease_token" not in job_body

        # Execute queued job in background worker
        with app.state.session_factory() as wdb:
            worker_res = run_next_processing_job(wdb, storage=app.state.storage_backend, runtime=rt, worker_id="test-w-nat")
            assert worker_res is not None and worker_res.outcome == "completed"
            assert worker_res.status_response is not None
            body = worker_res.status_response.model_dump()

        st_after = client.get(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{ver_id}/processing",
            headers=hdr,
        )
        assert st_after.status_code == 200
        after_body = st_after.json()
        assert after_body["processing_status"] == "completed"
        assert after_body["processed_at"] is not None
        assert after_body["processing_error"] is None
        assert after_body["page_count"] == 2
        assert after_body["chunk_count"] >= 2
        assert after_body["entity_count"] >= 4
        assert after_body["extraction_methods"] == ["native_pdf", "native_pdf"]
        assert after_body["ocr_pages"] == []
        # Status endpoint must never leak private extracted text or internal storage keys
        assert "Confidential-Private-Marker" not in st_after.text
        assert "extracted_text" not in after_body
        assert "object_key" not in after_body

    with app.state.session_factory() as db:
        ver = db.scalar(select(DocumentVersion).where(DocumentVersion.id == ver_id))
        assert ver is not None and ver.processing_status == "completed"
        assert isinstance(ver.extracted_text, str) and "Confidential-Private-Marker" in ver.extracted_text

        chunks = db.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_version_id == ver_id)
            .order_by(DocumentChunk.chunk_index.asc())
        ).all()
        assert len(chunks) == body["chunk_count"]
        assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
        for ch in chunks:
            assert ch.organization_id == org_id
            assert ch.matter_id == matter_id
            assert ch.document_id == doc_id
            assert ch.page_start >= 1 and ch.page_end >= ch.page_start
            assert ver.extracted_text[ch.offset_start:ch.offset_end] == ch.text
            assert ch.text_sha256 == hashlib.sha256(ch.text.encode("utf-8")).hexdigest()
            assert ch.extraction_method == "native_pdf"

        entities = db.scalars(
            select(DocumentEntity)
            .where(DocumentEntity.document_version_id == ver_id)
            .order_by(DocumentEntity.start_char.asc())
        ).all()
        assert len(entities) == body["entity_count"]
        labels = {e.label for e in entities}
        assert {"AMOUNT", "DATE", "LEGAL_REFERENCE"}.issubset(labels)
        for ent in entities:
            assert ent.organization_id == org_id
            assert ent.matter_id == matter_id
            assert ent.document_id == doc_id
            assert ver.extracted_text[ent.start_char:ent.end_char] == ent.text
            assert ent.page_number in (1, 2)


def test_ocr_path_bounded_limits_and_idempotent_reprocessing(tmp_path: pathlib.Path) -> None:
    from vaidh.config.settings import PDFConfig
    from vaidh.ingestion.pdf_extractor import PDFExtractor

    rt = _make_runtime(tmp_path, max_ocr_pages_per_document=2)
    app = create_app(runtime_config=rt, auto_migrate=True)
    storage = LocalFilesystemStorage(rt.storage_root)

    unload_calls = {"count": 0}

    class _StubOCREngine:
        def ocr_pdf_page(self, pdf_path, page_number: int, language: str = "en", source_file: str = ""):
            return OCRPageResult(
                source_file=source_file,
                page_number=page_number,
                language=language,
                text=f"OCR Page {page_number}: INR 150,000 paid on 12 January 2026 under Section 73.",
                boxes=[OCRBox(bbox=[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], text="OCR", confidence=0.95)],
                processing_time_sec=0.05,
                render_dpi=200,
                image_size=(400, 400),
                is_empty=False,
            )

        def unload(self) -> None:
            unload_calls["count"] += 1

    def _extractor_factory():
        return PDFExtractor(pdf_config=PDFConfig(), ocr_engine=_StubOCREngine())

    scan_1pg = _build_blank_image_pdf(num_pages=1)
    scan_3pg = _build_blank_image_pdf(num_pages=3)

    with TestClient(app) as client:
        owner, hdr = _register(client, "ocr.user@v2.example", org_name="OCR Law")
        org_id = owner["organizations"][0]["id"]
        matter_id = _create_matter(client, hdr, org_id, "MA-OCR")

        up1 = client.post(
            f"/api/v1/matters/{matter_id}/documents/upload",
            files={"file": ("scan_1pg.pdf", scan_1pg, "application/pdf")},
            headers=hdr,
        )
        assert up1.status_code == 201
        d1, v1 = up1.json()["document_id"], up1.json()["version_id"]

        up3 = client.post(
            f"/api/v1/matters/{matter_id}/documents/upload",
            files={"file": ("scan_3pg.pdf", scan_3pg, "application/pdf")},
            headers=hdr,
        )
        assert up3.status_code == 201
        d3, v3 = up3.json()["document_id"], up3.json()["version_id"]

    with app.state.session_factory() as db:
        user_obj = db.scalar(select(User).where(User.id == owner["user"]["id"]))
        assert user_obj is not None

        res = process_document_version(
            db,
            storage=storage,
            runtime=rt,
            user=user_obj,
            matter_id=matter_id,
            document_id=d1,
            version_id=v1,
            language="en",
            pdf_extractor_factory=_extractor_factory,
        )
        assert res.processing_status == "completed"
        assert res.ocr_pages == [1]
        assert res.extraction_methods == ["ocr"]
        assert res.chunk_count == 1
        assert res.entity_count >= 3
        assert unload_calls["count"] == 1

        orig_chunk_ids = [
            c.id for c in db.scalars(select(DocumentChunk).where(DocumentChunk.document_version_id == v1)).all()
        ]
        orig_ent_ids = [
            e.id for e in db.scalars(select(DocumentEntity).where(DocumentEntity.document_version_id == v1)).all()
        ]

        # Idempotent reprocessing does not overwrite completed extraction rows
        res_again = process_document_version(
            db,
            storage=storage,
            runtime=rt,
            user=user_obj,
            matter_id=matter_id,
            document_id=d1,
            version_id=v1,
            language="en",
            pdf_extractor_factory=lambda: (_ for _ in ()).throw(AssertionError("Should not re-extract completed version")),
        )
        assert res_again.idempotent_reuse is True
        assert res_again.processing_status == "completed"
        assert [c.id for c in db.scalars(select(DocumentChunk).where(DocumentChunk.document_version_id == v1)).all()] == orig_chunk_ids
        assert [e.id for e in db.scalars(select(DocumentEntity).where(DocumentEntity.document_version_id == v1)).all()] == orig_ent_ids

        # Exceeding max_ocr_pages_per_document (3 > 2) fails cleanly & marks failed
        with pytest.raises(Exception) as exc_info:
            process_document_version(
                db,
                storage=storage,
                runtime=rt,
                user=user_obj,
                matter_id=matter_id,
                document_id=d3,
                version_id=v3,
                language="en",
                pdf_extractor_factory=_extractor_factory,
            )
        assert getattr(exc_info.value, "status_code", None) == 422

        ver3 = db.scalar(select(DocumentVersion).where(DocumentVersion.id == v3))
        assert ver3 is not None and ver3.processing_status == "failed"
        assert ver3.processing_error and "OCR page limit" in ver3.processing_error
        assert db.scalars(select(DocumentChunk).where(DocumentChunk.document_version_id == v3)).all() == []


@pytest.mark.skipif(
    importlib.util.find_spec("easyocr") is None,
    reason="EasyOCR optional ML package not installed in minimal environment.",
)
def test_real_easyocr_controlled_scan_integration(tmp_path: pathlib.Path) -> None:
    scan_path = REPO_ROOT / "Applied_AI_Student_Pack" / "data" / "raw_pdfs" / "controlled_ocr_en_scan.pdf"
    if not scan_path.exists():
        pytest.skip("Assignment controlled_ocr_en_scan.pdf not present.")

    rt = _make_runtime(tmp_path)
    app = create_app(runtime_config=rt, auto_migrate=True)
    with TestClient(app) as client:
        owner, hdr = _register(client, "real.ocr@v2.example", org_name="Real OCR Firm")
        org_id = owner["organizations"][0]["id"]
        matter_id = _create_matter(client, hdr, org_id, "MA-REAL-OCR")

        up = client.post(
            f"/api/v1/matters/{matter_id}/documents/upload",
            files={"file": ("controlled_ocr_en_scan.pdf", scan_path.read_bytes(), "application/pdf")},
            headers=hdr,
        )
        assert up.status_code == 201
        doc_id, ver_id = up.json()["document_id"], up.json()["version_id"]

        proc = client.post(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{ver_id}/process",
            json={"language": "en", "force_ocr": False},
            headers=hdr,
        )
        assert proc.status_code == 202, proc.text
        with app.state.session_factory() as wdb:
            wres = run_next_processing_job(wdb, storage=app.state.storage_backend, runtime=rt, worker_id="test-w-ocr")
            assert wres is not None and wres.outcome == "completed"
        st_data = client.get(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{ver_id}/processing",
            headers=hdr,
        ).json()
        assert st_data["processing_status"] == "completed"
        assert st_data["ocr_pages"] == [1]
        assert st_data["chunk_count"] >= 1


def test_retry_after_failure_and_rollback_without_partial_persistence(tmp_path: pathlib.Path) -> None:
    from dataclasses import replace

    rt = replace(_make_runtime(tmp_path), processing_job_max_attempts=1)
    app = create_app(runtime_config=rt, auto_migrate=True)
    pdf_bytes = _build_pdf(["Claim for INR 90,000 dated 01 February 2026 under Section 73."])

    with TestClient(app) as client:
        owner, hdr = _register(client, "retry@v2.example", org_name="Retry Law")
        org_id = owner["organizations"][0]["id"]
        matter_id = _create_matter(client, hdr, org_id, "MA-RETRY")

        up = client.post(
            f"/api/v1/matters/{matter_id}/documents/upload",
            files={"file": ("retry.pdf", pdf_bytes, "application/pdf")},
            headers=hdr,
        )
        assert up.status_code == 201
        doc_id, ver_id = up.json()["document_id"], up.json()["version_id"]

        # Part A: Cannot /process/retry on a pending version
        r_pending_retry = client.post(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{ver_id}/process/retry",
            headers=hdr,
        )
        assert r_pending_retry.status_code == 409

        # Part B: Dispatch async job, then simulate mid-Tx2 DB persistence crash in worker
        enqueue_res = client.post(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{ver_id}/process",
            headers=hdr,
        )
        assert enqueue_res.status_code == 202, enqueue_res.text

        orig_sf = app.state.session_factory

        class _FailFinalCommitSession:
            def __init__(self, inner) -> None:
                self._inner = inner
                self._fail_next = False

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def flush(self, *args, **kwargs) -> None:
                if any(isinstance(obj, DocumentChunk) for obj in self._inner.new):
                    self._fail_next = True
                return self._inner.flush(*args, **kwargs)

            def commit(self) -> None:
                if self._fail_next or any(isinstance(obj, DocumentChunk) for obj in self._inner.new):
                    self._fail_next = False
                    raise OperationalError("INSERT", {}, Exception("simulated Tx2 chunk persist failure"))
                self._inner.commit()

        with orig_sf() as raw_db:
            wres = run_next_processing_job(
                _FailFinalCommitSession(raw_db),
                storage=app.state.storage_backend,
                runtime=rt,
                worker_id="w-fail-tx2",
            )
            assert wres is not None and wres.outcome == "dead_letter"

        with orig_sf() as db:
            ver = db.scalar(select(DocumentVersion).where(DocumentVersion.id == ver_id))
            assert ver is not None and ver.processing_status == "failed"
            assert ver.processing_error is not None
            assert db.scalars(select(DocumentChunk).where(DocumentChunk.document_version_id == ver_id)).all() == []
            assert db.scalars(select(DocumentEntity).where(DocumentEntity.document_version_id == ver_id)).all() == []

        # Part C: Explicit /process/retry dispatches linked retry job, worker succeeds with zero duplicates
        ok_res = client.post(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{ver_id}/process/retry",
            headers=hdr,
        )
        assert ok_res.status_code == 202, ok_res.text
        assert ok_res.json()["parent_job_id"] == enqueue_res.json()["job_id"]

        with orig_sf() as raw_db:
            wres_ok = run_next_processing_job(raw_db, storage=app.state.storage_backend, runtime=rt, worker_id="w-retry-ok")
            assert wres_ok is not None and wres_ok.outcome == "completed"

        st_ok = client.get(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{ver_id}/processing",
            headers=hdr,
        ).json()
        assert st_ok["processing_status"] == "completed"
        assert st_ok["chunk_count"] == 1
        assert st_ok["entity_count"] >= 3

        # Subsequent retry on already-completed version returns 409 without touching persisted data
        assert (
            client.post(
                f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{ver_id}/process/retry",
                headers=hdr,
            ).status_code
            == 409
        )


def test_concurrent_processing_prevention_and_expired_lease_fencing(tmp_path: pathlib.Path) -> None:
    from vaidh.config.settings import PDFConfig
    from vaidh.ingestion.pdf_extractor import PDFExtractor

    rt = _make_runtime(tmp_path, processing_lease_ttl_seconds=300, processing_lease_heartbeat_seconds=60)
    app = create_app(runtime_config=rt, auto_migrate=True)
    storage = LocalFilesystemStorage(rt.storage_root)

    pdf_bytes = _build_pdf(["Concurrent processing text for INR 10,000."])

    with TestClient(app) as client:
        owner, hdr = _register(client, "conc.proc@v2.example", org_name="Conc Law")
        org_id = owner["organizations"][0]["id"]
        matter_id = _create_matter(client, hdr, org_id, "MA-CONC")

        up = client.post(
            f"/api/v1/matters/{matter_id}/documents/upload",
            files={"file": ("conc.pdf", pdf_bytes, "application/pdf")},
            headers=hdr,
        )
        assert up.status_code == 201
        doc_id, ver_id = up.json()["document_id"], up.json()["version_id"]

    entered = threading.Event()
    release = threading.Event()

    class _PausedExtractor:
        def __init__(self) -> None:
            self._inner = PDFExtractor(pdf_config=PDFConfig())

        def extract_pages(self, **kwargs):
            entered.set()
            assert release.wait(timeout=10)
            return self._inner.extract_pages(**kwargs)

    errors_holder: list = []
    ok_holder: list = []

    def _worker_a() -> None:
        with app.state.session_factory() as db:
            user_obj = db.scalar(select(User).where(User.id == owner["user"]["id"]))
            ok_holder.append(
                process_document_version(
                    db,
                    storage=storage,
                    runtime=rt,
                    user=user_obj,
                    matter_id=matter_id,
                    document_id=doc_id,
                    version_id=ver_id,
                    pdf_extractor_factory=_PausedExtractor,
                )
            )

    t_a = threading.Thread(target=_worker_a)
    t_a.start()
    assert entered.wait(timeout=10)

    # DB locks are NOT held during extraction: concurrent status reads and competing /process execute immediately
    with TestClient(app) as client:
        login = client.post("/api/v1/auth/login", json={"email": "conc.proc@v2.example", "password": "StrongLegalPassword!2026"})
        hdr2 = {"Authorization": f"Bearer {login.json()['access_token']}"}
        st_mid = client.get(f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{ver_id}/processing", headers=hdr2)
        assert st_mid.status_code == 200 and st_mid.json()["processing_status"] == "processing"

        competing = client.post(
            f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{ver_id}/process",
            headers=hdr2,
        )
        assert competing.status_code == 409

    release.set()
    t_a.join(timeout=15)
    assert len(ok_holder) == 1 and ok_holder[0].processing_status == "completed"

    # Expired lease recovery & stale worker fencing check
    short_dir = tmp_path / "short"
    short_dir.mkdir(parents=True, exist_ok=True)
    rt_short = _make_runtime(short_dir, processing_lease_ttl_seconds=10, processing_lease_heartbeat_seconds=5)
    app2 = create_app(runtime_config=rt_short, auto_migrate=True)
    storage2 = LocalFilesystemStorage(rt_short.storage_root)
    with TestClient(app2) as client2:
        owner2, hdr2 = _register(client2, "lease@v2.example", org_name="Lease Law")
        o2 = owner2["organizations"][0]["id"]
        m2 = _create_matter(client2, hdr2, o2, "MA-LEASE")
        up2 = client2.post(
            f"/api/v1/matters/{m2}/documents/upload",
            files={"file": ("lease.pdf", pdf_bytes, "application/pdf")},
            headers=hdr2,
        )
        d2, v2 = up2.json()["document_id"], up2.json()["version_id"]

    t_base = datetime(2026, 12, 28, 12, 0, 0, tzinfo=timezone.utc)
    stale_entered = threading.Event()
    stale_release = threading.Event()

    class _StaleExtractor:
        def __init__(self) -> None:
            self._inner = PDFExtractor(pdf_config=PDFConfig())

        def extract_pages(self, **kwargs):
            stale_entered.set()
            assert stale_release.wait(timeout=10)
            return self._inner.extract_pages(**kwargs)

    def _stale_worker() -> None:
        with app2.state.session_factory() as db:
            u = db.scalar(select(User).where(User.id == owner2["user"]["id"]))
            try:
                process_document_version(
                    db,
                    storage=storage2,
                    runtime=rt_short,
                    user=u,
                    matter_id=m2,
                    document_id=d2,
                    version_id=v2,
                    pdf_extractor_factory=_StaleExtractor,
                    clock=lambda: t_base,
                )
            except Exception as exc:
                errors_holder.append(exc)

    ts = threading.Thread(target=_stale_worker)
    ts.start()
    assert stale_entered.wait(timeout=10)

    # Another worker arrives after lease expiry (t_base + 30s > 10s), reclaims lease, and completes
    with app2.state.session_factory() as db:
        u = db.scalar(select(User).where(User.id == owner2["user"]["id"]))
        reclaimed = process_document_version(
            db,
            storage=storage2,
            runtime=rt_short,
            user=u,
            matter_id=m2,
            document_id=d2,
            version_id=v2,
            clock=lambda: t_base + timedelta(seconds=30),
        )
        assert reclaimed.processing_status == "completed"

    stale_release.set()
    ts.join(timeout=15)
    assert len(errors_holder) == 1 and getattr(errors_holder[0], "status_code", None) == 409
    with app2.state.session_factory() as db:
        ver_final = db.scalar(select(DocumentVersion).where(DocumentVersion.id == v2))
        assert ver_final is not None and ver_final.processing_status == "completed"


def test_security_isolation_rbac_csrf_staging_failed_no_entities_and_archived(tmp_path: pathlib.Path) -> None:
    rt = _make_runtime(tmp_path)
    app = create_app(runtime_config=rt, auto_migrate=True)

    no_ent_pdf = _build_pdf(["This paragraph intentionally has ordinary prose without amounts or statutory citations."])
    doc_a_pdf = _build_pdf(["Matter A private contract referencing INR 75,000 dated 05 May 2026."])

    with TestClient(app) as client:
        owner_a, hdr_a = _register(client, "own.a@proc.example", org_name="Firm Proc A")
        org_a = owner_a["organizations"][0]["id"]
        matter_a = _create_matter(client, hdr_a, org_a, "PROC-A")

        viewer_a, hdr_v = _register(client, "view.a@proc.example", org_name="Temp Viewer Org")
        with app.state.session_factory() as db:
            db.add(
                OrganizationMembership(
                    organization_id=org_a,
                    user_id=viewer_a["user"]["id"],
                    role="viewer",
                )
            )
            db.commit()
        assert (
            client.post(
                f"/api/v1/matters/{matter_a}/members",
                json={"email": "view.a@proc.example", "role": "viewer"},
                headers=hdr_a,
            ).status_code
            == 201
        )

        owner_b, hdr_b = _register(client, "own.b@proc.example", org_name="Firm Proc B")

        up_a = client.post(
            f"/api/v1/matters/{matter_a}/documents/upload",
            files={"file": ("doc_a.pdf", doc_a_pdf, "application/pdf")},
            headers=hdr_a,
        )
        assert up_a.status_code == 201
        doc_a, ver_a = up_a.json()["document_id"], up_a.json()["version_id"]

        # 1. Viewer can read status, cannot process or retry
        assert (
            client.get(
                f"/api/v1/matters/{matter_a}/documents/{doc_a}/versions/{ver_a}/processing",
                headers=hdr_v,
            ).status_code
            == 200
        )
        assert (
            client.post(
                f"/api/v1/matters/{matter_a}/documents/{doc_a}/versions/{ver_a}/process",
                headers=hdr_v,
            ).status_code
            == 403
        )

        # 2. Cross-tenant isolation (Firm B cannot view, process, or retry Firm A version)
        assert (
            client.get(
                f"/api/v1/matters/{matter_a}/documents/{doc_a}/versions/{ver_a}/processing",
                headers=hdr_b,
            ).status_code
            == 403
        )
        assert (
            client.post(
                f"/api/v1/matters/{matter_a}/documents/{doc_a}/versions/{ver_a}/process",
                headers=hdr_b,
            ).status_code
            == 403
        )

        # 3. Cookie auth requires X-CSRF-Token on POST /process
        with TestClient(app) as cookie_client:
            lg = cookie_client.post(
                "/api/v1/auth/login",
                json={"email": "own.a@proc.example", "password": "StrongLegalPassword!2026"},
            )
            assert lg.status_code == 200
            assert (
                cookie_client.post(
                    f"/api/v1/matters/{matter_a}/documents/{doc_a}/versions/{ver_a}/process",
                ).status_code
                == 403
            )
            csrf = cookie_client.cookies.get("vaidh_csrf")
            assert csrf
            ok_csrf = cookie_client.post(
                f"/api/v1/matters/{matter_a}/documents/{doc_a}/versions/{ver_a}/process",
                headers={"X-CSRF-Token": csrf},
            )
            assert ok_csrf.status_code == 202

        with app.state.session_factory() as wdb:
            assert run_next_processing_job(wdb, storage=app.state.storage_backend, runtime=rt, worker_id="w-sec-a").outcome == "completed"

        # 4. Archived document preserves historical processing read & prevents new processing mutation
        assert client.post(f"/api/v1/matters/{matter_a}/documents/{doc_a}/archive", headers=hdr_a).status_code == 200
        assert (
            client.get(
                f"/api/v1/matters/{matter_a}/documents/{doc_a}/versions/{ver_a}/processing",
                headers=hdr_a,
            ).json()["processing_status"]
            == "completed"
        )
        assert (
            client.post(
                f"/api/v1/matters/{matter_a}/documents/{doc_a}/versions/{ver_a}/process",
                headers=hdr_a,
            ).status_code
            == 409
        )

        # 5. No-entity PDF completes cleanly with 0 entities and 1 chunk
        up_ne = client.post(
            f"/api/v1/matters/{matter_a}/documents/upload",
            files={"file": ("plain.pdf", no_ent_pdf, "application/pdf")},
            headers=hdr_a,
        )
        assert up_ne.status_code == 201
        d_ne, v_ne = up_ne.json()["document_id"], up_ne.json()["version_id"]
        pr_ne = client.post(
            f"/api/v1/matters/{matter_a}/documents/{d_ne}/versions/{v_ne}/process",
            headers=hdr_a,
        )
        assert pr_ne.status_code == 202
        with app.state.session_factory() as wdb:
            assert run_next_processing_job(wdb, storage=app.state.storage_backend, runtime=rt, worker_id="w-sec-ne").outcome == "completed"
        st_ne = client.get(f"/api/v1/matters/{matter_a}/documents/{d_ne}/versions/{v_ne}/processing", headers=hdr_a).json()
        assert st_ne["processing_status"] == "completed"
        assert st_ne["chunk_count"] == 1
        assert st_ne["entity_count"] == 0

        # 6. Staging and failed uploads cannot be processed
        up_bad = client.post(
            f"/api/v1/matters/{matter_a}/documents/upload",
            files={"file": ("stg.pdf", _build_pdf(["Staging block test"]), "application/pdf")},
            headers=hdr_a,
        )
        assert up_bad.status_code == 201
        d_bad, v_bad = up_bad.json()["document_id"], up_bad.json()["version_id"]

    with app.state.session_factory() as db:
        for bad_state in ("staging", "failed"):
            row = db.scalar(select(DocumentVersion).where(DocumentVersion.id == v_bad))
            assert row is not None
            row.upload_status = bad_state
            db.commit()
            with TestClient(app) as client:
                lg = client.post("/api/v1/auth/login", json={"email": "own.a@proc.example", "password": "StrongLegalPassword!2026"})
                h = {"Authorization": f"Bearer {lg.json()['access_token']}"}
                res = client.post(f"/api/v1/matters/{matter_a}/documents/{d_bad}/versions/{v_bad}/process", headers=h)
                assert res.status_code == 409


def test_processing_endpoint_rate_limit(tmp_path: pathlib.Path) -> None:
    rt = _make_runtime(tmp_path, processing_rate_limit_max_attempts=2)
    app = create_app(runtime_config=rt, auto_migrate=True)
    with TestClient(app) as client:
        owner, hdr = _register(client, "rl@proc.example", org_name="Rate Limit Org")
        org_id = owner["organizations"][0]["id"]
        matter_id = _create_matter(client, hdr, org_id, "MA-RL")
        up = client.post(
            f"/api/v1/matters/{matter_id}/documents/upload",
            files={"file": ("rl.pdf", _build_pdf(["Rate limit legal PDF document verification INR 500."]), "application/pdf")},
            headers=hdr,
        )
        d_id, v_id = up.json()["document_id"], up.json()["version_id"]

        assert client.post(f"/api/v1/matters/{matter_id}/documents/{d_id}/versions/{v_id}/process", headers=hdr).status_code == 202
        assert client.post(f"/api/v1/matters/{matter_id}/documents/{d_id}/versions/{v_id}/process", headers=hdr).status_code == 409
        r3 = client.post(f"/api/v1/matters/{matter_id}/documents/{d_id}/versions/{v_id}/process", headers=hdr)
        assert r3.status_code == 429
        assert "Retry-After" in r3.headers


def test_long_single_page_ocr_heartbeat_and_reopened_db_persistence(tmp_path: pathlib.Path) -> None:
    """Single slow blocking page (> lease TTL) stays alive via background heartbeats & persists across DB reopen."""
    from vaidh.config.settings import PDFConfig
    from vaidh.ingestion.pdf_extractor import PDFExtractor

    rt = _make_runtime(
        tmp_path,
        processing_lease_ttl_seconds=1,
        processing_lease_heartbeat_seconds=1,
    )
    app = create_app(runtime_config=rt, auto_migrate=True)
    storage = LocalFilesystemStorage(rt.storage_root)
    scan_pdf = _build_blank_image_pdf(num_pages=1)

    with TestClient(app) as client:
        owner, hdr = _register(client, "hb.slow@proc.example", org_name="Heartbeat Firm")
        org_id = owner["organizations"][0]["id"]
        matter_id = _create_matter(client, hdr, org_id, "MA-HB")
        up = client.post(
            f"/api/v1/matters/{matter_id}/documents/upload",
            files={"file": ("slow_ocr.pdf", scan_pdf, "application/pdf")},
            headers=hdr,
        )
        assert up.status_code == 201
        doc_id, ver_id = up.json()["document_id"], up.json()["version_id"]

    class _SlowSinglePageOCR:
        def ocr_pdf_page(self, pdf_path, page_number: int, language: str = "en", source_file: str = ""):
            # Block longer than 1s lease TTL so background heartbeat must renew mid-page
            time.sleep(2.3)
            return OCRPageResult(
                source_file=source_file,
                page_number=page_number,
                language=language,
                text="Slow-OCR single-page verified INR 320,000 dated 14 August 2026 under Section 74.",
                boxes=[OCRBox(bbox=[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], text="Slow", confidence=0.98)],
                processing_time_sec=2.3,
                render_dpi=200,
                image_size=(400, 400),
                is_empty=False,
            )

        def unload(self) -> None:
            return None

    with app.state.session_factory() as db:
        u = db.scalar(select(User).where(User.id == owner["user"]["id"]))
        res = process_document_version(
            db,
            storage=storage,
            runtime=rt,
            user=u,
            matter_id=matter_id,
            document_id=doc_id,
            version_id=ver_id,
            pdf_extractor_factory=lambda: PDFExtractor(pdf_config=PDFConfig(), ocr_engine=_SlowSinglePageOCR()),
        )
        assert res.processing_status == "completed"
        assert res.ocr_pages == [1]

    # Close original engine completely & reopen brand-new engine + session to verify durable disk persistence
    app.state.db_engine.dispose()
    reopened_engine = create_db_engine(rt.database_url)
    try:
        from vaidh.db.session import create_session_factory

        ReopenedSession = create_session_factory(reopened_engine)
        with ReopenedSession() as fresh_db:
            ver_persisted = fresh_db.scalar(select(DocumentVersion).where(DocumentVersion.id == ver_id))
            assert ver_persisted is not None
            assert ver_persisted.processing_status == "completed"
            assert isinstance(ver_persisted.extracted_text, str)
            assert "Slow-OCR single-page verified INR 320,000" in ver_persisted.extracted_text
            lease_meta = (ver_persisted.metadata_json or {}).get("processing_lease", {})
            # Tx1 epoch=1 + >=2 background renewals + final completed bump >= 3
            assert int(lease_meta.get("epoch", 0)) >= 3
            chunks = fresh_db.scalars(select(DocumentChunk).where(DocumentChunk.document_version_id == ver_id)).all()
            ents = fresh_db.scalars(select(DocumentEntity).where(DocumentEntity.document_version_id == ver_id)).all()
            assert len(chunks) == 1 and len(ents) >= 3
    finally:
        reopened_engine.dispose()


def test_process_restart_crash_recovery_and_failure_cannot_clobber_active_worker(tmp_path: pathlib.Path) -> None:
    """Crash after Tx1 leaves durable DB lease reclaimable by a brand-new process/app without duplicate rows."""
    from vaidh.api.processing_service import _record_isolated_processing_failure

    rt = _make_runtime(tmp_path, processing_lease_ttl_seconds=10, processing_lease_heartbeat_seconds=5)
    app_proc1 = create_app(runtime_config=rt, auto_migrate=True)
    pdf_bytes = _build_pdf(["Process crash recovery contract INR 640,000 dated 09 September 2026 under Section 74."])

    with TestClient(app_proc1) as c1:
        owner, hdr = _register(c1, "crash.restart@proc.example", org_name="Restart Law")
        org_id = owner["organizations"][0]["id"]
        matter_id = _create_matter(c1, hdr, org_id, "MA-RESTART")
        up = c1.post(
            f"/api/v1/matters/{matter_id}/documents/upload",
            files={"file": ("crash.pdf", pdf_bytes, "application/pdf")},
            headers=hdr,
        )
        assert up.status_code == 201
        doc_id, ver_id = up.json()["document_id"], up.json()["version_id"]

    # Simulate Worker 1 crashing hard right after Tx1 (leaving DB row in 'processing' with old token & past expiry)
    crash_time = datetime.now(timezone.utc) - timedelta(seconds=120)
    with app_proc1.state.session_factory() as db1:
        ver1 = db1.scalar(select(DocumentVersion).where(DocumentVersion.id == ver_id))
        assert ver1 is not None
        ver1.processing_status = "processing"
        meta = dict(ver1.metadata_json or {})
        meta["processing_lease"] = {
            "owner_kind": "processing",
            "owner_token": "crashed-proc1-token",
            "epoch": 1,
            "acquired_at": crash_time.isoformat(),
            "renewed_at": crash_time.isoformat(),
            "expires_at": (crash_time + timedelta(seconds=10)).isoformat(),
        }
        ver1.metadata_json = meta
        db1.commit()
    app_proc1.state.db_engine.dispose()

    # Brand-new process/app instance boots against the same DB
    app_proc2 = create_app(runtime_config=rt, auto_migrate=False)
    try:
        # Stale worker 1's delayed failure handler CANNOT overwrite an active/newer claim
        with app_proc2.state.session_factory() as db2:
            # First simulate Worker 2 claiming an active lease (epoch=2, different token)
            ver2 = db2.scalar(select(DocumentVersion).where(DocumentVersion.id == ver_id))
            assert ver2 is not None
            meta2 = dict(ver2.metadata_json or {})
            meta2["processing_lease"] = {
                "owner_kind": "processing",
                "owner_token": "active-proc2-token",
                "epoch": 2,
                "acquired_at": datetime.now(timezone.utc).isoformat(),
                "renewed_at": datetime.now(timezone.utc).isoformat(),
                "expires_at": (datetime.now(timezone.utc) + timedelta(seconds=300)).isoformat(),
            }
            ver2.metadata_json = meta2
            db2.commit()

            _record_isolated_processing_failure(
                db2,
                user_id=owner["user"]["id"],
                organization_id=org_id,
                matter_id=matter_id,
                ver_id=ver_id,
                proc_token="crashed-proc1-token",
                error_message="Late error from dead worker 1",
                now_fn=lambda: datetime.now(timezone.utc),
                mark_failed=True,
            )
            ver_after_stale_fail = db2.scalar(select(DocumentVersion).where(DocumentVersion.id == ver_id))
            assert ver_after_stale_fail is not None and ver_after_stale_fail.processing_status == "processing"

            # Now set expired lease (nested dict copy so SQLAlchemy persists update) and invoke Process 2 HTTP /process/retry
            meta3 = dict(ver_after_stale_fail.metadata_json or {})
            meta3["processing_lease"] = {
                **meta3["processing_lease"],
                "expires_at": (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat(),
            }
            ver_after_stale_fail.metadata_json = meta3
            db2.commit()

        with TestClient(app_proc2) as c2:
            lg = c2.post(
                "/api/v1/auth/login",
                json={"email": "crash.restart@proc.example", "password": "StrongLegalPassword!2026"},
            )
            hdr2 = {"Authorization": f"Bearer {lg.json()['access_token']}"}
            recovered = c2.post(
                f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{ver_id}/process/retry",
                headers=hdr2,
            )
            assert recovered.status_code == 202, recovered.text
            with app_proc2.state.session_factory() as wdb:
                wres_rec = run_next_processing_job(wdb, storage=app_proc2.state.storage_backend, runtime=rt, worker_id="w-restart")
                assert wres_rec is not None and wres_rec.outcome == "completed"
            st_rec = c2.get(
                f"/api/v1/matters/{matter_id}/documents/{doc_id}/versions/{ver_id}/processing",
                headers=hdr2,
            ).json()
            assert st_rec["processing_status"] == "completed"
            assert st_rec["chunk_count"] == 1
            assert st_rec["entity_count"] >= 3

        with app_proc2.state.session_factory() as check_db:
            assert len(check_db.scalars(select(DocumentChunk).where(DocumentChunk.document_version_id == ver_id)).all()) == 1
            assert len(check_db.scalars(select(DocumentEntity).where(DocumentEntity.document_version_id == ver_id)).all()) >= 3
    finally:
        app_proc2.state.db_engine.dispose()


def test_heartbeat_thread_lifecycle_exception_propagation_and_cancellation(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify heartbeat stops before Tx2, propagates unexpected errors safely, and never leaks live threads."""
    import asyncio
    import vaidh.api.processing_service as proc_svc
    from vaidh.config.settings import PDFConfig
    from vaidh.ingestion.pdf_extractor import PDFExtractor

    rt = _make_runtime(tmp_path, processing_lease_ttl_seconds=5, processing_lease_heartbeat_seconds=1)
    app = create_app(runtime_config=rt, auto_migrate=True)
    storage = LocalFilesystemStorage(rt.storage_root)
    pdf_bytes = _build_pdf(["Heartbeat exception propagation test document INR 55,000 dated 10 October 2026."])

    with TestClient(app) as client:
        owner, hdr = _register(client, "hb.err@proc.example", org_name="HB Err Firm")
        org_id = owner["organizations"][0]["id"]
        matter_id = _create_matter(client, hdr, org_id, "MA-HBERR")

        up_a = client.post(
            f"/api/v1/matters/{matter_id}/documents/upload",
            files={"file": ("hb_err.pdf", pdf_bytes, "application/pdf")},
            headers=hdr,
        )
        d_a, v_a = up_a.json()["document_id"], up_a.json()["version_id"]

        up_b = client.post(
            f"/api/v1/matters/{matter_id}/documents/upload",
            files={"file": ("hb_tx2.pdf", _build_pdf(["Second distinct PDF for Tx2 barrier INR 66,000 dated 11 October 2026."]), "application/pdf")},
            headers=hdr,
        )
        d_b, v_b = up_b.json()["document_id"], up_b.json()["version_id"]

        up_c = client.post(
            f"/api/v1/matters/{matter_id}/documents/upload",
            files={"file": ("hb_cancel.pdf", _build_pdf(["Third distinct PDF for cancellation test INR 77,000 dated 12 October 2026."]), "application/pdf")},
            headers=hdr,
        )
        d_c, v_c = up_c.json()["document_id"], up_c.json()["version_id"]

    # Part 1: Heartbeat thread stopped & joined BEFORE Tx2 commit begins (even under short heartbeat=1s)
    orig_lock_ver = proc_svc._lock_version_row
    orig_renew = proc_svc.renew_processing_lease
    renew_calls_after_tx2: list[str] = []
    tx2_entered = {"val": False}
    target_db_holder: dict = {"db": None}

    def _spy_lock_ver(session_arg, version_id: str, **kwargs):
        row = orig_lock_ver(session_arg, version_id, **kwargs)
        # Only inspect when main Tx2 session (after inner extraction completed) locks v_b
        if session_arg is target_db_holder["db"] and row is not None and row.id == v_b and row.processing_status == "processing":
            live_hb = [t for t in threading.enumerate() if t.name == f"vaidh-proc-hb-{v_b[:8]}" and t.is_alive()]
            assert live_hb == [], f"Heartbeat thread still alive when Tx2 locked row: {live_hb}"
            tx2_entered["val"] = True
        return row

    def _spy_renew(*args, **kwargs):
        if tx2_entered["val"] and kwargs.get("version_id") == v_b:
            renew_calls_after_tx2.append("renew_during_or_after_tx2")
        return orig_renew(*args, **kwargs)

    class _SlowOnceExtractor:
        def __init__(self) -> None:
            self._inner = PDFExtractor(pdf_config=PDFConfig())

        def extract_pages(self, **kwargs):
            time.sleep(1.3)
            return self._inner.extract_pages(**kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(proc_svc, "_lock_version_row", _spy_lock_ver)
        mp.setattr(proc_svc, "renew_processing_lease", _spy_renew)
        with app.state.session_factory() as db:
            target_db_holder["db"] = db
            u = db.scalar(select(User).where(User.id == owner["user"]["id"]))
            res_b = process_document_version(
                db,
                storage=storage,
                runtime=rt,
                user=u,
                matter_id=matter_id,
                document_id=d_b,
                version_id=v_b,
                pdf_extractor_factory=_SlowOnceExtractor,
            )
            assert res_b.processing_status == "completed"
    assert tx2_entered["val"] is True
    assert renew_calls_after_tx2 == []
    assert [t for t in threading.enumerate() if t.name == f"vaidh-proc-hb-{v_b[:8]}" and t.is_alive()] == []

    # Part 2: Background heartbeat DB error MUST abort processing cleanly (cannot silently finalize)
    def _exploding_renew(*args, **kwargs):
        raise OperationalError("UPDATE", {}, Exception("simulated heartbeat connection loss"))

    with monkeypatch.context() as mp:
        mp.setattr(proc_svc, "renew_processing_lease", _exploding_renew)
        with app.state.session_factory() as db:
            u = db.scalar(select(User).where(User.id == owner["user"]["id"]))
            with pytest.raises(Exception) as exc_hb:
                process_document_version(
                    db,
                    storage=storage,
                    runtime=rt,
                    user=u,
                    matter_id=matter_id,
                    document_id=d_a,
                    version_id=v_a,
                    pdf_extractor_factory=_SlowOnceExtractor,
                )
            assert getattr(exc_hb.value, "status_code", None) == 500

    with app.state.session_factory() as db:
        va = db.scalar(select(DocumentVersion).where(DocumentVersion.id == v_a))
        assert va is not None and va.processing_status == "failed"
        assert va.processing_error and "ProcessingHeartbeatError" in va.processing_error
        assert db.scalars(select(DocumentChunk).where(DocumentChunk.document_version_id == v_a)).all() == []
    assert [t for t in threading.enumerate() if t.name == f"vaidh-proc-hb-{v_a[:8]}" and t.is_alive()] == []

    # Part 3: BaseException / asyncio.CancelledError mid-extraction still joins & stops heartbeat thread cleanly
    class _CancellingExtractor:
        def extract_pages(self, **kwargs):
            time.sleep(0.35)
            raise asyncio.CancelledError("Simulated cancellation during extraction")

    with app.state.session_factory() as db:
        u = db.scalar(select(User).where(User.id == owner["user"]["id"]))
        with pytest.raises(asyncio.CancelledError):
            process_document_version(
                db,
                storage=storage,
                runtime=rt,
                user=u,
                matter_id=matter_id,
                document_id=d_c,
                version_id=v_c,
                pdf_extractor_factory=_CancellingExtractor,
            )
    assert [t for t in threading.enumerate() if t.name == f"vaidh-proc-hb-{v_c[:8]}" and t.is_alive()] == []


def test_heartbeat_shutdown_timeout_blocks_tx2_and_avoids_db_race(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If heartbeat renewal stalls beyond join timeout, is_alive() must abort before Tx2 & avoid DB write races."""
    import dataclasses
    import vaidh.api.processing_service as proc_svc
    from vaidh.config.settings import PDFConfig
    from vaidh.ingestion.pdf_extractor import PDFExtractor

    rt = dataclasses.replace(
        _make_runtime(tmp_path, processing_lease_ttl_seconds=10, processing_lease_heartbeat_seconds=1),
        processing_heartbeat_shutdown_timeout_seconds=0.15,
    )
    app = create_app(runtime_config=rt, auto_migrate=True)
    storage = LocalFilesystemStorage(rt.storage_root)
    pdf_bytes = _build_pdf(["Stalled heartbeat renewal timeout check INR 88,000 dated 14 October 2026."])

    with TestClient(app) as client:
        owner, hdr = _register(client, "hb.stall@proc.example", org_name="HB Stall Firm")
        org_id = owner["organizations"][0]["id"]
        matter_id = _create_matter(client, hdr, org_id, "MA-STALL")
        up = client.post(
            f"/api/v1/matters/{matter_id}/documents/upload",
            files={"file": ("stall.pdf", pdf_bytes, "application/pdf")},
            headers=hdr,
        )
        assert up.status_code == 201
        d_id, v_id = up.json()["document_id"], up.json()["version_id"]

    renew_entered = threading.Event()
    renew_release = threading.Event()
    orig_renew = proc_svc.renew_processing_lease
    orig_lock_doc = proc_svc._lock_doc_row
    orig_fail_rec = proc_svc._record_isolated_processing_failure
    tx2_doc_locks: list[str] = []
    fail_rec_calls: list[str] = []

    def _stalled_renew(*args, **kwargs):
        renew_entered.set()
        # Simulate slow DB operation exceeding shutdown join timeout (>0.15s; released after verification)
        assert renew_release.wait(timeout=10)
        return orig_renew(*args, **kwargs)

    class _WaitForStallExtractor:
        def __init__(self) -> None:
            self._inner = PDFExtractor(pdf_config=PDFConfig())

        def extract_pages(self, **kwargs):
            assert renew_entered.wait(timeout=10)
            return self._inner.extract_pages(**kwargs)

    def _spy_lock_doc(db_sess, document_id_arg: str):
        # Track any attempt by Tx2 to lock the document after Tx1 completed
        res = orig_lock_doc(db_sess, document_id_arg)
        if res is not None and res.id == d_id:
            ver_now = db_sess.scalar(select(DocumentVersion).where(DocumentVersion.id == v_id))
            if ver_now is not None and ver_now.processing_status == "processing":
                tx2_doc_locks.append(document_id_arg)
        return res

    def _spy_fail_rec(*args, **kwargs):
        fail_rec_calls.append("called")
        return orig_fail_rec(*args, **kwargs)

    try:
        with monkeypatch.context() as mp:
            mp.setattr(proc_svc, "renew_processing_lease", _stalled_renew)
            mp.setattr(proc_svc, "_lock_doc_row", _spy_lock_doc)
            mp.setattr(proc_svc, "_record_isolated_processing_failure", _spy_fail_rec)
            with app.state.session_factory() as db:
                u = db.scalar(select(User).where(User.id == owner["user"]["id"]))
                with pytest.raises(Exception) as exc_stall:
                    process_document_version(
                        db,
                        storage=storage,
                        runtime=rt,
                        user=u,
                        matter_id=matter_id,
                        document_id=d_id,
                        version_id=v_id,
                        pdf_extractor_factory=_WaitForStallExtractor,
                    )
                assert getattr(exc_stall.value, "status_code", None) == 500
    finally:
        renew_release.set()

    # Wait briefly for daemon heartbeat thread to observe release & exit cleanly
    for _ in range(40):
        live = [t for t in threading.enumerate() if t.name == f"vaidh-proc-hb-{v_id[:8]}" and t.is_alive()]
        if not live:
            break
        time.sleep(0.05)

    # Tx2 NEVER ran while heartbeat was still alive, and failure DB update NEVER raced the active renewal!
    assert tx2_doc_locks == []
    assert fail_rec_calls == []
    with app.state.session_factory() as db:
        ver_after = db.scalar(select(DocumentVersion).where(DocumentVersion.id == v_id))
        assert ver_after is not None
        assert ver_after.processing_status == "processing"
        assert db.scalars(select(DocumentChunk).where(DocumentChunk.document_version_id == v_id)).all() == []
