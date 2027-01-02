"""Matter-scoped durable PDF processing orchestration (extraction, OCR, NER, chunking).

Canonical multi-table lock acquisition order across claim, heartbeat, completion, retry, and recovery:
    Organization -> Document -> DocumentVersion -> ProcessingJob
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import logging
import os
import pathlib
import tempfile
import threading
from typing import Any
import uuid

from fastapi import HTTPException, status
from sqlalchemy import Engine, delete, func, select, text
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from vaidh.api.document_service import (
    _begin_write_lock_tx,
    _lock_doc_row,
    _lock_version_row,
    _normalize_utc,
    _parse_iso_utc,
    _utcnow,
)
from vaidh.api.schemas import DocumentProcessingStatusResponse
from vaidh.config.runtime import RuntimeConfig
from vaidh.config.settings import ChunkConfig, OCRConfig, PDFConfig, resolve_project_root
from vaidh.db.models import (
    Document,
    DocumentChunk,
    DocumentEntity,
    DocumentVersion,
    Matter,
    ProcessingJob,
    User,
)
from vaidh.security.authz import record_db_audit, require_matter_access
from vaidh.security.isolation import ClientIsolationError
from vaidh.storage.base import (
    ObjectNotFoundError,
    ObjectStorageBackend,
    StorageError,
    StorageIntegrityError,
)

logger = logging.getLogger("vaidh.api.processing")

_VALID_LANGUAGES = frozenset({"en", "hi"})


class ProcessingLeaseLostError(RuntimeError):
    """Raised when an active processing worker loses its fenced database lease."""


class ProcessingHeartbeatError(RuntimeError):
    """Raised when periodic processing lease renewal fails unexpectedly."""


class ProcessingHeartbeatShutdownError(ProcessingHeartbeatError):
    """Raised when a heartbeat thread remains alive past shutdown timeout (blocks Tx2)."""


class ProcessingBoundedError(RuntimeError):
    """Raised cleanly when bounded PDF/OCR/text processing limits are exceeded."""


@dataclass(frozen=True)
class _PreparedChunkRow:
    chunk_index: int
    page_start: int
    page_end: int
    offset_start: int
    offset_end: int
    text: str
    text_sha256: str
    extraction_method: str


@dataclass(frozen=True)
class _PreparedEntityRow:
    label: str
    text: str
    normalized_value: str | None
    start_char: int
    end_char: int
    page_number: int | None
    extraction_method: str
    confidence: float | None
    language: str


def _extract_proc_lease(ver: DocumentVersion) -> dict[str, Any]:
    meta = ver.metadata_json if isinstance(ver.metadata_json, dict) else {}
    lease = meta.get("processing_lease")
    return dict(lease) if isinstance(lease, dict) else {}


def _build_proc_lease(
    *,
    owner_kind: str,
    owner_token: str | None,
    epoch: int,
    now: datetime,
    ttl_seconds: int | None,
    acquired_at: str | None = None,
    worker_id: str | None = None,
    job_id: str | None = None,
) -> dict[str, Any]:
    ref = _normalize_utc(now)
    expires_iso: str | None = None
    if ttl_seconds is not None:
        expires_iso = (ref + timedelta(seconds=max(1, int(ttl_seconds)))).isoformat()
    payload: dict[str, Any] = {
        "owner_kind": owner_kind,
        "owner_token": owner_token,
        "epoch": int(epoch),
        "acquired_at": acquired_at or ref.isoformat(),
        "renewed_at": ref.isoformat(),
        "expires_at": expires_iso,
    }
    if worker_id is not None:
        payload["worker_id"] = worker_id
    if job_id is not None:
        payload["job_id"] = job_id
    return payload


def _lock_job_row(
    db: Session,
    job_id: str,
    *,
    skip_locked: bool = False,
) -> ProcessingJob | None:
    stmt = (
        select(ProcessingJob)
        .where(ProcessingJob.id == job_id)
        .execution_options(populate_existing=True)
    )
    bind = db.get_bind()
    if bind is not None and bind.dialect.name == "postgresql":
        stmt = stmt.with_for_update(skip_locked=skip_locked)
    return db.scalar(stmt)


def _apply_bounded_db_timeouts(db: Session, *, lock_timeout_ms: int, statement_timeout_ms: int) -> None:
    bind = db.get_bind()
    if bind is None:
        return
    lock_ms = max(100, int(lock_timeout_ms))
    stmt_ms = max(500, int(statement_timeout_ms))
    if bind.dialect.name == "sqlite":
        db.execute(text(f"PRAGMA busy_timeout = {lock_ms}"))
    elif bind.dialect.name == "postgresql":
        db.execute(text(f"SET LOCAL lock_timeout = '{lock_ms}ms'"))
        db.execute(text(f"SET LOCAL statement_timeout = '{stmt_ms}ms'"))


def _set_proc_lease(ver: DocumentVersion, lease: dict[str, Any]) -> None:
    base_meta = dict(ver.metadata_json) if isinstance(ver.metadata_json, dict) else {}
    base_meta["processing_lease"] = lease
    ver.metadata_json = base_meta
    flag_modified(ver, "metadata_json")


def _set_proc_summary(ver: DocumentVersion, summary: dict[str, Any]) -> None:
    base_meta = dict(ver.metadata_json) if isinstance(ver.metadata_json, dict) else {}
    base_meta["processing_summary"] = summary
    ver.metadata_json = base_meta
    flag_modified(ver, "metadata_json")


def renew_processing_lease(
    bind_or_session: Engine | Session,
    *,
    version_id: str,
    owner_token: str,
    expected_epoch: int | None = None,
    lease_ttl_seconds: int = 300,
    now: datetime | None = None,
    job_id: str | None = None,
    worker_id: str | None = None,
    db_lock_timeout_ms: int = 2000,
    db_statement_timeout_ms: int = 5000,
) -> bool:
    """Renew an active processing lease (both DocumentVersion and ProcessingJob atomically in lock order)."""
    if not owner_token:
        return False
    ref_now = _normalize_utc(now or _utcnow())
    bind = bind_or_session.get_bind() if isinstance(bind_or_session, Session) else bind_or_session
    if bind is None:
        return False

    with Session(bind=bind, expire_on_commit=False) as lease_db:
        if bind.dialect.name == "sqlite":
            lease_db.execute(text(f"PRAGMA busy_timeout = {max(100, int(db_lock_timeout_ms))}"))
        _begin_write_lock_tx(lease_db)
        if bind.dialect.name == "postgresql":
            _apply_bounded_db_timeouts(
                lease_db,
                lock_timeout_ms=db_lock_timeout_ms,
                statement_timeout_ms=db_statement_timeout_ms,
            )

        # Canonical lock order: DocumentVersion -> ProcessingJob
        ver = _lock_version_row(lease_db, version_id)
        if ver is None or ver.processing_status != "processing":
            lease_db.rollback()
            return False

        cur_lease = _extract_proc_lease(ver)
        if cur_lease.get("owner_kind") != "processing" or cur_lease.get("owner_token") != owner_token:
            lease_db.rollback()
            return False
        cur_epoch = int(cur_lease.get("epoch", 0))
        if expected_epoch is not None and cur_epoch != expected_epoch:
            lease_db.rollback()
            return False
        if job_id is not None and cur_lease.get("job_id") != job_id:
            lease_db.rollback()
            return False

        locked_job: ProcessingJob | None = None
        if job_id is not None:
            locked_job = _lock_job_row(lease_db, job_id)
            if (
                locked_job is None
                or locked_job.document_version_id != ver.id
                or locked_job.status != "running"
                or locked_job.lease_token != owner_token
                or int(locked_job.lease_epoch) != cur_epoch
                or (
                    locked_job.lease_expires_at is not None
                    and _normalize_utc(locked_job.lease_expires_at) <= ref_now
                )
            ):
                lease_db.rollback()
                return False

        next_epoch = cur_epoch + 1
        next_expires = ref_now + timedelta(seconds=max(1, int(lease_ttl_seconds)))
        effective_worker = worker_id if worker_id is not None else cur_lease.get("worker_id")
        _set_proc_lease(
            ver,
            _build_proc_lease(
                owner_kind="processing",
                owner_token=owner_token,
                epoch=next_epoch,
                now=ref_now,
                ttl_seconds=lease_ttl_seconds,
                acquired_at=cur_lease.get("acquired_at"),
                worker_id=effective_worker,
                job_id=job_id if job_id is not None else cur_lease.get("job_id"),
            ),
        )
        if locked_job is not None:
            locked_job.lease_epoch = next_epoch
            locked_job.lease_expires_at = next_expires

        lease_db.commit()
        return True


def _sanitize_error_message(exc: Exception) -> str:
    """Return a clean client/DB-safe error summary free of local paths and secrets."""
    if isinstance(exc, ProcessingBoundedError):
        return str(exc)[:450]
    if isinstance(exc, ObjectNotFoundError):
        return "Stored PDF object could not be found in backend storage."
    if isinstance(exc, StorageIntegrityError):
        return "Stored PDF integrity checksum verification failed."
    if isinstance(exc, StorageError):
        return f"Document storage read failure ({type(exc).__name__})."
    return f"Document processing failed ({type(exc).__name__})."


def _record_isolated_processing_failure(
    db: Session,
    *,
    user_id: str,
    organization_id: str,
    matter_id: str,
    ver_id: str,
    proc_token: str,
    error_message: str,
    now_fn: Callable[[], datetime],
    mark_failed: bool = True,
) -> None:
    """Persist processing failure status & audit event in an independent DB transaction."""
    try:
        db.rollback()
    except Exception:
        pass

    bind = db.get_bind()
    if bind is None:
        return

    clean_err = error_message.strip()[:500] or "Document processing failed."
    try:
        with Session(bind=bind, expire_on_commit=False) as aux_db:
            if mark_failed:
                _begin_write_lock_tx(aux_db)
                ver = _lock_version_row(aux_db, ver_id)
                if ver is not None and ver.processing_status == "processing":
                    cur_lease = _extract_proc_lease(ver)
                    if cur_lease.get("owner_kind") == "processing" and cur_lease.get("owner_token") == proc_token:
                        ver.processing_status = "failed"
                        ver.processing_error = clean_err
                        _set_proc_lease(
                            ver,
                            _build_proc_lease(
                                owner_kind="failed",
                                owner_token=proc_token,
                                epoch=int(cur_lease.get("epoch", 0)) + 1,
                                now=_normalize_utc(now_fn()),
                                ttl_seconds=1,
                                acquired_at=cur_lease.get("acquired_at"),
                            ),
                        )
            record_db_audit(
                aux_db,
                event_type="document_version_processing_failed",
                outcome="failed",
                user_id=user_id,
                organization_id=organization_id,
                active_matter_id=matter_id,
                target_resource_type="document_version",
                target_resource_id=ver_id,
                reason=clean_err,
                metadata={"error": clean_err},
            )
            aux_db.commit()
    except Exception as exc:
        logger.error("Isolated processing failure audit write failed (%s)", type(exc).__name__)
    finally:
        try:
            db.expire_all()
        except Exception:
            pass


def _build_status_response(
    db: Session,
    *,
    doc: Document,
    ver: DocumentVersion,
    idempotent_reuse: bool = False,
) -> DocumentProcessingStatusResponse:
    chunk_count = int(
        db.scalar(
            select(func.count())
            .select_from(DocumentChunk)
            .where(
                DocumentChunk.document_version_id == ver.id,
                DocumentChunk.document_id == doc.id,
                DocumentChunk.matter_id == doc.matter_id,
                DocumentChunk.organization_id == doc.organization_id,
            )
        )
        or 0
    )
    entity_count = int(
        db.scalar(
            select(func.count())
            .select_from(DocumentEntity)
            .where(
                DocumentEntity.document_version_id == ver.id,
                DocumentEntity.document_id == doc.id,
                DocumentEntity.matter_id == doc.matter_id,
                DocumentEntity.organization_id == doc.organization_id,
            )
        )
        or 0
    )
    meta = ver.metadata_json if isinstance(ver.metadata_json, dict) else {}
    summary = meta.get("processing_summary") if isinstance(meta.get("processing_summary"), dict) else {}
    methods = summary.get("extraction_methods")
    ocr_pages = summary.get("ocr_pages")
    latest_job = db.scalar(
        select(ProcessingJob)
        .where(
            ProcessingJob.document_version_id == ver.id,
            ProcessingJob.document_id == doc.id,
            ProcessingJob.matter_id == doc.matter_id,
            ProcessingJob.organization_id == doc.organization_id,
        )
        .order_by(ProcessingJob.queued_at.desc(), ProcessingJob.id.desc())
        .limit(1)
    )
    return DocumentProcessingStatusResponse(
        document_id=doc.id,
        version_id=ver.id,
        matter_id=doc.matter_id,
        organization_id=doc.organization_id,
        version_label=ver.version_label,
        version_number=int(getattr(ver, "version_number", 1) or 1),
        lifecycle_state=doc.lifecycle_state,
        upload_status=ver.upload_status,
        processing_status=ver.processing_status,
        processing_error=ver.processing_error,
        processed_at=ver.processed_at,
        page_count=ver.page_count,
        extracted_char_count=len(ver.extracted_text) if isinstance(ver.extracted_text, str) else 0,
        chunk_count=chunk_count,
        entity_count=entity_count,
        language=summary.get("language") if isinstance(summary.get("language"), str) else None,
        extraction_methods=list(methods) if isinstance(methods, list) else [],
        ocr_pages=[int(p) for p in ocr_pages] if isinstance(ocr_pages, list) else [],
        idempotent_reuse=idempotent_reuse,
        latest_job_id=latest_job.id if latest_job is not None else None,
        latest_job_status=latest_job.status if latest_job is not None else None,
    )


def get_document_version_processing_status(
    db: Session,
    *,
    runtime: RuntimeConfig,
    user: User,
    matter_id: str,
    document_id: str,
    version_id: str,
) -> DocumentProcessingStatusResponse:
    """Return authorized, sanitized processing status and persisted counts without exposing private text."""
    try:
        matter, _, _ = require_matter_access(
            db,
            user_id=user.id,
            matter_id=matter_id,
            min_role="viewer",
            demo_mode=runtime.demo_mode,
        )
    except ClientIsolationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    doc = db.scalar(
        select(Document).where(
            Document.id == document_id,
            Document.matter_id == matter.id,
            Document.organization_id == matter.organization_id,
        )
    )
    ver = (
        db.scalar(
            select(DocumentVersion).where(
                DocumentVersion.id == version_id,
                DocumentVersion.document_id == doc.id,
                DocumentVersion.matter_id == matter.id,
                DocumentVersion.organization_id == matter.organization_id,
            )
        )
        if doc is not None
        else None
    )
    if doc is None or ver is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document version not found in authorized matter.",
        )

    return _build_status_response(db, doc=doc, ver=ver)


def _stream_verified_pdf_to_temp(
    storage: ObjectStorageBackend,
    *,
    object_key: str,
    expected_sha256: str,
    expected_byte_size: int | None,
    max_bytes: int,
) -> pathlib.Path:
    """Stream verified PDF bytes to a bounded temp file without holding full document in RAM."""
    meta = storage.verify_object(object_key, expected_sha256)
    if expected_byte_size is not None and meta.byte_size != int(expected_byte_size):
        raise StorageIntegrityError("Stored object byte size does not match version metadata.")
    if meta.byte_size > max_bytes:
        raise ProcessingBoundedError(f"Stored PDF exceeds maximum processing limit ({max_bytes} bytes).")

    fd, raw_tmp = tempfile.mkstemp(prefix="vaidh_proc_", suffix=".pdf")
    tmp_path = pathlib.Path(raw_tmp)
    total = 0
    try:
        with os.fdopen(fd, "wb") as handle:
            for chunk in storage.open_object(object_key, expected_sha256=expected_sha256):
                total += len(chunk)
                if total > max_bytes:
                    raise ProcessingBoundedError(f"Stored PDF exceeds maximum processing limit ({max_bytes} bytes).")
                handle.write(chunk)
        return tmp_path
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _resolve_chunk_pages_and_method(
    page_map: list[dict[str, Any]],
    *,
    offset_start: int,
    offset_end: int,
    fallback_pages: int,
) -> tuple[int, int, str]:
    matched_pages: list[int] = []
    methods: set[str] = set()
    for entry in page_map:
        p_start = int(entry["offset_start"])
        p_end = int(entry["offset_end"])
        if offset_start < p_end and offset_end > p_start:
            matched_pages.append(int(entry["page"]))
            methods.add(str(entry["extraction_method"]))
    if not matched_pages:
        page_start = 1
        page_end = max(1, fallback_pages)
        method = "native_pdf"
    else:
        page_start = min(matched_pages)
        page_end = max(matched_pages)
        if methods == {"ocr"}:
            method = "ocr"
        elif methods == {"native_pdf"}:
            method = "native_pdf"
        else:
            method = "hybrid_ocr"
    return page_start, page_end, method


def _extract_and_prepare(
    tmp_pdf_path: pathlib.Path,
    *,
    runtime: RuntimeConfig,
    doc_id: str,
    ver_id: str,
    matter_code: str,
    doc_type: str,
    doc_title: str,
    language: str,
    force_ocr: bool,
    heartbeat_fn: Callable[[datetime], None],
    now_fn: Callable[[], datetime],
    initial_heartbeat_at: datetime,
    pdf_extractor_factory: Callable[[], Any] | None = None,
    entity_extractor_factory: Callable[[], Any] | None = None,
) -> tuple[str, int, list[_PreparedChunkRow], list[_PreparedEntityRow], dict[str, Any]]:
    """Run existing PDFExtractor, EasyOCREngine, LegalEntityExtractor, and chunker with bounded resources."""
    import pymupdf

    from vaidh.ingestion.chunker import chunk_document_text
    from vaidh.ingestion.entity_extractor import LegalEntityExtractor
    from vaidh.ingestion.ocr_engine import EasyOCREngine
    from vaidh.ingestion.pdf_extractor import PDFExtractor

    if entity_extractor_factory is not None:
        entity_extractor = entity_extractor_factory()
    else:
        use_spacy = False
        if language == "en":
            import importlib.util

            if importlib.util.find_spec("spacy") is not None:
                import spacy.util

                use_spacy = bool(spacy.util.is_package("en_core_web_sm"))
        entity_extractor = LegalEntityExtractor(spacy_model="en_core_web_sm", use_spacy=use_spacy)

    with pymupdf.open(tmp_pdf_path) as pdf_doc:
        if pdf_doc.is_encrypted:
            raise ProcessingBoundedError("Encrypted PDFs cannot be processed.")
        total_pages = len(pdf_doc)
        if total_pages < 1 or total_pages > runtime.max_pdf_pages:
            raise ProcessingBoundedError(
                f"PDF page count ({total_pages}) is outside allowed range 1..{runtime.max_pdf_pages}."
            )

    ocr_engine: Any = None
    if pdf_extractor_factory is not None:
        pdf_extractor = pdf_extractor_factory()
    else:
        model_dir = resolve_project_root() / "workspace" / "models" / "easyocr"
        pdf_cfg = PDFConfig()
        ocr_engine = EasyOCREngine(
            config=OCRConfig(lazy_load=True, max_cached_readers=1, gpu=False),
            render_dpi=pdf_cfg.render_dpi,
            model_dir=model_dir,
        )
        pdf_extractor = PDFExtractor(pdf_config=pdf_cfg, ocr_engine=ocr_engine)

    last_hb = _normalize_utc(initial_heartbeat_at)
    joined_parts: list[str] = []
    page_map: list[dict[str, Any]] = []
    page_methods: list[str] = []
    ocr_pages: list[int] = []
    ocr_total_time_sec = 0.0
    cursor = 0
    raw_entity_rows: list[_PreparedEntityRow] = []

    try:
        for page_num in range(1, total_pages + 1):
            cur_now = _normalize_utc(now_fn())
            if (cur_now - last_hb).total_seconds() >= runtime.processing_lease_heartbeat_seconds:
                heartbeat_fn(cur_now)
                last_hb = cur_now

            extracted_doc = pdf_extractor.extract_pages(
                pdf_path=tmp_pdf_path,
                page_numbers=[page_num],
                language=language,
                document_id=doc_id,
                force_ocr=force_ocr,
                allow_ocr_fallback=True,
            )
            page_res = extracted_doc.pages[0]

            if page_res.extraction_method == "ocr":
                ocr_pages.append(page_res.page_number)
                if len(ocr_pages) > runtime.max_ocr_pages_per_document:
                    raise ProcessingBoundedError(
                        f"OCR page limit ({runtime.max_ocr_pages_per_document}) exceeded for CPU-bounded processing."
                    )
                if page_res.ocr_time_sec is not None:
                    ocr_total_time_sec += float(page_res.ocr_time_sec)

            page_methods.append(page_res.extraction_method)

            if joined_parts:
                joined_parts.append("\n")
                cursor += 1
            p_start = cursor
            p_text = page_res.text or ""
            joined_parts.append(p_text)
            cursor += len(p_text)
            p_end = cursor

            if cursor > runtime.max_extracted_text_chars:
                raise ProcessingBoundedError(
                    f"Extracted text exceeds maximum character limit ({runtime.max_extracted_text_chars})."
                )

            page_map.append(
                {
                    "page": page_res.page_number,
                    "offset_start": p_start,
                    "offset_end": p_end,
                    "extraction_method": page_res.extraction_method,
                }
            )

            mentions = entity_extractor.extract(
                text=p_text,
                document_id=doc_id,
                version_id=ver_id,
                page_number=page_res.page_number,
                language=language,
            )
            for mention in mentions:
                g_start = p_start + int(mention.start_char)
                g_end = p_start + int(mention.end_char)
                if g_start < p_start or g_end <= g_start or g_end > p_end:
                    raise RuntimeError("Extracted entity offset outside extracted page bounds.")
                if not mention.text.strip() or not mention.label.strip():
                    continue
                conf_val: float | None = float(mention.confidence) if mention.confidence is not None else None
                if conf_val is not None:
                    conf_val = max(0.0, min(1.0, conf_val))
                raw_entity_rows.append(
                    _PreparedEntityRow(
                        label=mention.label[:64],
                        text=mention.text,
                        normalized_value=mention.normalized_value[:500] if mention.normalized_value else None,
                        start_char=g_start,
                        end_char=g_end,
                        page_number=mention.page_number,
                        extraction_method=mention.extraction_method[:64],
                        confidence=conf_val,
                        language=(mention.language or language)[:16],
                    )
                )
    finally:
        if ocr_engine is not None and hasattr(ocr_engine, "unload"):
            ocr_engine.unload()
        elif hasattr(pdf_extractor, "ocr_engine") and getattr(pdf_extractor, "ocr_engine", None) is not None:
            inner_ocr = getattr(pdf_extractor, "ocr_engine")
            if hasattr(inner_ocr, "unload"):
                inner_ocr.unload()
        if hasattr(entity_extractor, "unload"):
            entity_extractor.unload()

    heartbeat_fn(_normalize_utc(now_fn()))

    joined_text = "".join(joined_parts)
    for ent_row in raw_entity_rows:
        if joined_text[ent_row.start_char:ent_row.end_char] != ent_row.text:
            raise RuntimeError("Entity text verification failed against joined document text.")

    prepared_chunks: list[_PreparedChunkRow] = []
    if joined_text.strip():
        doc_sha = hashlib.sha256(joined_text.encode("utf-8")).hexdigest()
        raw_chunks = chunk_document_text(
            {
                "document_id": doc_id,
                "case_family_id": matter_code,
                "document_type": doc_type,
                "title": doc_title,
                "language": language,
                "text": joined_text,
                "text_sha256": doc_sha,
                "page_map": page_map,
            },
            split="private_matter",
            config=ChunkConfig(),
        )
        heartbeat_fn(_normalize_utc(now_fn()))
        for chunk in raw_chunks:
            if joined_text[chunk.offset_start:chunk.offset_end] != chunk.text:
                raise RuntimeError("Chunk offset verification failed against joined document text.")
            if not chunk.text.strip():
                continue
            p_start, p_end, chunk_method = _resolve_chunk_pages_and_method(
                page_map,
                offset_start=chunk.offset_start,
                offset_end=chunk.offset_end,
                fallback_pages=total_pages,
            )
            prepared_chunks.append(
                _PreparedChunkRow(
                    chunk_index=chunk.chunk_index,
                    page_start=p_start,
                    page_end=p_end,
                    offset_start=chunk.offset_start,
                    offset_end=chunk.offset_end,
                    text=chunk.text,
                    text_sha256=hashlib.sha256(chunk.text.encode("utf-8")).hexdigest(),
                    extraction_method=chunk_method,
                )
            )

    summary = {
        "language": language,
        "extraction_methods": page_methods,
        "ocr_pages": ocr_pages,
        "ocr_total_time_sec": round(ocr_total_time_sec, 4),
        "chunk_count": len(prepared_chunks),
        "entity_count": len(raw_entity_rows),
        "extracted_char_count": len(joined_text),
    }
    return joined_text, total_pages, prepared_chunks, raw_entity_rows, summary


def process_document_version(
    db: Session,
    *,
    storage: ObjectStorageBackend,
    runtime: RuntimeConfig,
    user: User,
    matter_id: str,
    document_id: str,
    version_id: str,
    language: str = "en",
    force_ocr: bool = False,
    retry_only: bool = False,
    pdf_extractor_factory: Callable[[], Any] | None = None,
    entity_extractor_factory: Callable[[], Any] | None = None,
    clock: Callable[[], datetime] | None = None,
) -> DocumentProcessingStatusResponse:
    """Process an authorized, stored PDF version durably without holding DB row locks during extraction."""
    now_fn = clock or _utcnow
    lang_clean = (language or "en").strip().lower()
    if lang_clean not in _VALID_LANGUAGES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Unsupported language. Supported values: 'en', 'hi'.",
        )

    try:
        matter, _, _ = require_matter_access(
            db,
            user_id=user.id,
            matter_id=matter_id,
            min_role="editor",
            demo_mode=runtime.demo_mode,
        )
    except ClientIsolationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Tx1: Acquire short lock, verify state, claim durable processing lease
    # ------------------------------------------------------------------
    tx1_now = _normalize_utc(now_fn())
    proc_token = uuid.uuid4().hex
    lease_state = {"epoch": 1}

    _begin_write_lock_tx(db, release_clean_read_tx=True)
    doc = _lock_doc_row(db, document_id)
    ver = _lock_version_row(db, version_id)
    if (
        doc is None
        or ver is None
        or doc.matter_id != matter.id
        or doc.organization_id != matter.organization_id
        or ver.document_id != doc.id
        or ver.matter_id != matter.id
        or ver.organization_id != matter.organization_id
    ):
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document version not found in authorized matter.",
        )

    if doc.lifecycle_state != "active":
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Archived documents cannot undergo processing mutations.",
        )

    if ver.upload_status != "stored" or not ver.object_key:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Only stored and verified document versions can be processed.",
        )

    if ver.processing_status == "completed":
        resp = _build_status_response(db, doc=doc, ver=ver, idempotent_reuse=True)
        db.rollback()
        if retry_only:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Document version processing is already completed.",
            )
        return resp

    cur_lease = _extract_proc_lease(ver)
    if ver.processing_status == "processing":
        lease_exp = _parse_iso_utc(cur_lease.get("expires_at"))
        if lease_exp is not None and lease_exp > tx1_now:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Document version is currently being processed.",
            )
    elif ver.processing_status == "pending" and retry_only:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Retry is only allowed for failed or expired processing attempts.",
        )
    elif ver.processing_status not in {"pending", "failed"}:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document version is not in a processable state.",
        )

    lease_state["epoch"] = int(cur_lease.get("epoch", 0)) + 1
    ver.processing_status = "processing"
    ver.processing_error = None
    _set_proc_lease(
        ver,
        _build_proc_lease(
            owner_kind="processing",
            owner_token=proc_token,
            epoch=lease_state["epoch"],
            now=tx1_now,
            ttl_seconds=runtime.processing_lease_ttl_seconds,
        ),
    )
    user_id_val = user.id
    org_id_val = matter.organization_id
    matter_id_val = matter.id
    matter_code_val = matter.matter_code
    doc_id_val = doc.id
    ver_id_val = ver.id
    doc_type_val = doc.document_type
    doc_title_val = doc.title
    object_key = ver.object_key
    expected_sha256 = ver.sha256
    expected_byte_size = ver.byte_size

    record_db_audit(
        db,
        event_type="document_version_processing_started",
        outcome="allowed",
        user_id=user_id_val,
        organization_id=org_id_val,
        active_matter_id=matter_id_val,
        target_resource_type="document_version",
        target_resource_id=ver_id_val,
        reason="Claimed processing lease for stored document version.",
        metadata={
            "document_id": doc_id_val,
            "language": lang_clean,
            "force_ocr": bool(force_ocr),
            "retry": bool(retry_only),
        },
    )
    db.commit()

    return _run_leased_processing_pipeline(
        db,
        storage=storage,
        runtime=runtime,
        user_id=user_id_val,
        organization_id=org_id_val,
        matter_id=matter_id_val,
        matter_code=matter_code_val,
        document_id=doc_id_val,
        version_id=ver_id_val,
        doc_type=doc_type_val,
        doc_title=doc_title_val,
        object_key=object_key,
        expected_sha256=expected_sha256,
        expected_byte_size=expected_byte_size,
        language=lang_clean,
        force_ocr=bool(force_ocr),
        proc_token=proc_token,
        initial_epoch=lease_state["epoch"],
        tx1_now=tx1_now,
        job_id=None,
        worker_id=None,
        pdf_extractor_factory=pdf_extractor_factory,
        entity_extractor_factory=entity_extractor_factory,
        clock=now_fn,
        raise_raw_exceptions=False,
    )


def _run_leased_processing_pipeline(
    db: Session,
    *,
    storage: ObjectStorageBackend,
    runtime: RuntimeConfig,
    user_id: str | None,
    organization_id: str,
    matter_id: str,
    matter_code: str,
    document_id: str,
    version_id: str,
    doc_type: str,
    doc_title: str,
    object_key: str,
    expected_sha256: str | None,
    expected_byte_size: int | None,
    language: str,
    force_ocr: bool,
    proc_token: str,
    initial_epoch: int,
    tx1_now: datetime,
    job_id: str | None = None,
    worker_id: str | None = None,
    pdf_extractor_factory: Callable[[], Any] | None = None,
    entity_extractor_factory: Callable[[], Any] | None = None,
    clock: Callable[[], datetime] | None = None,
    raise_raw_exceptions: bool = False,
) -> DocumentProcessingStatusResponse:
    """Execute unlocked extraction/OCR/NER/chunking with heartbeat renewal and fenced Tx2 commit."""
    now_fn = clock or _utcnow
    lang_clean = (language or "en").strip().lower()
    user_id_val = user_id
    org_id_val = organization_id
    matter_id_val = matter_id
    matter_code_val = matter_code
    doc_id_val = document_id
    ver_id_val = version_id
    doc_type_val = doc_type
    doc_title_val = doc_title
    lease_state = {"epoch": int(initial_epoch)}
    bind = db.get_bind()

    hb_lock = threading.Lock()
    lease_runtime: dict[str, Any] = {
        "last_heartbeat_at": _normalize_utc(tx1_now),
        "lost_exc": None,
        "hb_exc": None,
        "stopped": False,
        "in_flight": False,
        "hb_still_alive": False,
    }

    def _heartbeat_tick(at_time: datetime) -> None:
        if bind is None:
            return
        with hb_lock:
            if lease_runtime["stopped"]:
                return
            if lease_runtime["lost_exc"] is not None:
                raise lease_runtime["lost_exc"]
            if lease_runtime["hb_exc"] is not None:
                raise lease_runtime["hb_exc"]
            if lease_runtime["in_flight"]:
                return
            cur_ref = _normalize_utc(at_time)
            if (cur_ref - lease_runtime["last_heartbeat_at"]).total_seconds() < runtime.processing_lease_heartbeat_seconds:
                return
            expected_epoch = lease_state["epoch"]
            lease_runtime["in_flight"] = True

        # Execute DB renewal outside hb_lock so shutdown never blocks waiting on DB I/O
        try:
            ok = renew_processing_lease(
                bind,
                version_id=ver_id_val,
                owner_token=proc_token,
                expected_epoch=expected_epoch,
                lease_ttl_seconds=runtime.processing_lease_ttl_seconds,
                now=cur_ref,
                job_id=job_id,
                worker_id=worker_id,
                db_lock_timeout_ms=runtime.db_lock_timeout_ms,
                db_statement_timeout_ms=runtime.db_statement_timeout_ms,
            )
        except Exception as exc:
            hb_err = ProcessingHeartbeatError(
                f"Processing lease renewal failed ({type(exc).__name__})."
            )
            with hb_lock:
                lease_runtime["in_flight"] = False
                if lease_runtime["hb_exc"] is None:
                    lease_runtime["hb_exc"] = hb_err
            raise hb_err from exc

        with hb_lock:
            lease_runtime["in_flight"] = False
            if not ok:
                err = ProcessingLeaseLostError("Processing lease expired or was reclaimed.")
                if lease_runtime["lost_exc"] is None:
                    lease_runtime["lost_exc"] = err
                raise err
            if lease_state["epoch"] == expected_epoch:
                lease_state["epoch"] += 1
            lease_runtime["last_heartbeat_at"] = cur_ref

    stop_hb = threading.Event()
    poll_interval = min(0.25, max(0.05, runtime.processing_lease_heartbeat_seconds / 4.0))

    def _heartbeat_loop() -> None:
        while not stop_hb.wait(poll_interval):
            try:
                _heartbeat_tick(_normalize_utc(now_fn()))
            except (ProcessingLeaseLostError, ProcessingHeartbeatError):
                stop_hb.set()
                return
            except Exception as exc:
                with hb_lock:
                    if lease_runtime["hb_exc"] is None:
                        lease_runtime["hb_exc"] = ProcessingHeartbeatError(
                            f"Background lease heartbeat failure ({type(exc).__name__})."
                        )
                stop_hb.set()
                return

    hb_thread = threading.Thread(
        target=_heartbeat_loop,
        name=f"vaidh-proc-hb-{ver_id_val[:8]}",
        daemon=True,
    )

    # ------------------------------------------------------------------
    # No-lock phase: Stream verified PDF -> extract -> OCR -> NER -> chunk
    # ------------------------------------------------------------------
    tmp_pdf_path: pathlib.Path | None = None
    try:
        try:
            hb_thread.start()
            tmp_pdf_path = _stream_verified_pdf_to_temp(
                storage,
                object_key=object_key,
                expected_sha256=expected_sha256,
                expected_byte_size=expected_byte_size,
                max_bytes=runtime.max_upload_file_bytes,
            )
            joined_text, total_pages, prepared_chunks, prepared_entities, summary = _extract_and_prepare(
                tmp_pdf_path,
                runtime=runtime,
                doc_id=doc_id_val,
                ver_id=ver_id_val,
                matter_code=matter_code_val,
                doc_type=doc_type_val,
                doc_title=doc_title_val,
                language=lang_clean,
                force_ocr=force_ocr,
                heartbeat_fn=_heartbeat_tick,
                now_fn=now_fn,
                initial_heartbeat_at=_normalize_utc(tx1_now),
                pdf_extractor_factory=pdf_extractor_factory,
                entity_extractor_factory=entity_extractor_factory,
            )
        finally:
            stop_hb.set()
            with hb_lock:
                lease_runtime["stopped"] = True
            shutdown_timeout = max(0.05, float(runtime.processing_heartbeat_shutdown_timeout_seconds))
            if hb_thread.ident is not None:
                hb_thread.join(timeout=shutdown_timeout)
            hb_still_alive = hb_thread.ident is not None and hb_thread.is_alive()
            with hb_lock:
                lease_runtime["hb_still_alive"] = hb_still_alive
            if tmp_pdf_path is not None:
                try:
                    tmp_pdf_path.unlink(missing_ok=True)
                except OSError:
                    pass

        with hb_lock:
            if lease_runtime["hb_still_alive"]:
                raise ProcessingHeartbeatShutdownError(
                    "Processing heartbeat thread did not stop before finalization; aborting Tx2."
                )
            if lease_runtime["lost_exc"] is not None:
                raise lease_runtime["lost_exc"]
            if lease_runtime["hb_exc"] is not None:
                raise lease_runtime["hb_exc"]
    except ProcessingLeaseLostError as exc:
        if raise_raw_exceptions:
            if lease_runtime["hb_still_alive"]:
                setattr(exc, "vaidh_hb_still_alive", True)
            raise
        if lease_runtime["hb_still_alive"]:
            try:
                db.rollback()
            except Exception:
                pass
            logger.error("Skipping isolated failure update while heartbeat thread still active (ver=%s)", ver_id_val)
        else:
            _record_isolated_processing_failure(
                db,
                user_id=user_id_val,
                organization_id=org_id_val,
                matter_id=matter_id_val,
                ver_id=ver_id_val,
                proc_token=proc_token,
                error_message="Processing lease was preempted or expired mid-execution.",
                now_fn=now_fn,
                mark_failed=False,
            )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Processing lease lost during execution.",
        ) from exc
    except ProcessingBoundedError as exc:
        if raise_raw_exceptions:
            if lease_runtime["hb_still_alive"]:
                setattr(exc, "vaidh_hb_still_alive", True)
            raise
        err_msg = _sanitize_error_message(exc)
        if lease_runtime["hb_still_alive"]:
            try:
                db.rollback()
            except Exception:
                pass
            logger.error("Skipping isolated failure update while heartbeat thread still active (ver=%s)", ver_id_val)
        else:
            _record_isolated_processing_failure(
                db,
                user_id=user_id_val,
                organization_id=org_id_val,
                matter_id=matter_id_val,
                ver_id=ver_id_val,
                proc_token=proc_token,
                error_message=err_msg,
                now_fn=now_fn,
                mark_failed=True,
            )
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=err_msg) from exc
    except Exception as exc:
        if raise_raw_exceptions:
            if lease_runtime["hb_still_alive"]:
                setattr(exc, "vaidh_hb_still_alive", True)
            raise
        err_msg = _sanitize_error_message(exc)
        if lease_runtime["hb_still_alive"]:
            try:
                db.rollback()
            except Exception:
                pass
            logger.error(
                "Aborting without failure DB write because heartbeat thread remains alive (ver=%s)",
                ver_id_val,
            )
        else:
            _record_isolated_processing_failure(
                db,
                user_id=user_id_val,
                organization_id=org_id_val,
                matter_id=matter_id_val,
                ver_id=ver_id_val,
                proc_token=proc_token,
                error_message=err_msg,
                now_fn=now_fn,
                mark_failed=True,
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=err_msg,
        ) from exc

    # ------------------------------------------------------------------
    # Tx2: Verify fenced lease ownership & atomically persist chunks, entities, text
    # ------------------------------------------------------------------
    try:
        _begin_write_lock_tx(db, release_clean_read_tx=True)
        _apply_bounded_db_timeouts(
            db,
            lock_timeout_ms=runtime.db_lock_timeout_ms,
            statement_timeout_ms=runtime.db_statement_timeout_ms,
        )
        # Canonical lock order: Document -> DocumentVersion -> ProcessingJob
        locked_doc = _lock_doc_row(db, document_id)
        locked_ver = _lock_version_row(db, version_id)
        locked_job = _lock_job_row(db, job_id) if job_id is not None else None
        if (
            locked_doc is None
            or locked_ver is None
            or locked_doc.matter_id != matter_id_val
            or locked_doc.organization_id != org_id_val
            or locked_ver.document_id != locked_doc.id
            or locked_ver.matter_id != matter_id_val
            or locked_ver.organization_id != org_id_val
        ):
            db.rollback()
            if raise_raw_exceptions:
                raise ProcessingLeaseLostError("Document version no longer exists in authorized matter.")
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document version no longer exists in authorized matter.",
            )

        if locked_doc.lifecycle_state != "active":
            raise ProcessingLeaseLostError("Document was archived before processing finalized.")

        with hb_lock:
            if lease_runtime["lost_exc"] is not None:
                raise lease_runtime["lost_exc"]
            cur_epoch_expected = lease_state["epoch"]

        final_lease = _extract_proc_lease(locked_ver)
        if (
            locked_ver.processing_status != "processing"
            or final_lease.get("owner_kind") != "processing"
            or final_lease.get("owner_token") != proc_token
            or int(final_lease.get("epoch", -1)) != cur_epoch_expected
        ):
            raise ProcessingLeaseLostError("Processing lease superseded before final commit.")

        if job_id is not None:
            if (
                locked_job is None
                or locked_job.document_version_id != locked_ver.id
                or locked_job.document_id != locked_doc.id
                or locked_job.matter_id != matter_id_val
                or locked_job.organization_id != org_id_val
                or locked_job.status != "running"
                or locked_job.lease_token != proc_token
                or int(locked_job.lease_epoch) != cur_epoch_expected
            ):
                raise ProcessingLeaseLostError("Processing job lease superseded before final commit.")

        db.execute(
            delete(DocumentEntity).where(
                DocumentEntity.document_version_id == locked_ver.id,
                DocumentEntity.document_id == locked_doc.id,
                DocumentEntity.matter_id == matter_id_val,
                DocumentEntity.organization_id == org_id_val,
            )
        )
        db.execute(
            delete(DocumentChunk).where(
                DocumentChunk.document_version_id == locked_ver.id,
                DocumentChunk.document_id == locked_doc.id,
                DocumentChunk.matter_id == matter_id_val,
                DocumentChunk.organization_id == org_id_val,
            )
        )

        for ch in prepared_chunks:
            db.add(
                DocumentChunk(
                    organization_id=org_id_val,
                    matter_id=matter_id_val,
                    document_id=locked_doc.id,
                    document_version_id=locked_ver.id,
                    chunk_index=ch.chunk_index,
                    page_start=ch.page_start,
                    page_end=ch.page_end,
                    offset_start=ch.offset_start,
                    offset_end=ch.offset_end,
                    text=ch.text,
                    text_sha256=ch.text_sha256,
                    extraction_method=ch.extraction_method,
                )
            )
        for ent in prepared_entities:
            db.add(
                DocumentEntity(
                    organization_id=org_id_val,
                    matter_id=matter_id_val,
                    document_id=locked_doc.id,
                    document_version_id=locked_ver.id,
                    label=ent.label,
                    text=ent.text,
                    normalized_value=ent.normalized_value,
                    start_char=ent.start_char,
                    end_char=ent.end_char,
                    page_number=ent.page_number,
                    extraction_method=ent.extraction_method,
                    confidence=ent.confidence,
                    language=ent.language,
                )
            )

        completed_at = _normalize_utc(now_fn())
        next_epoch = cur_epoch_expected + 1
        locked_ver.extracted_text = joined_text
        locked_ver.page_count = total_pages
        locked_ver.processing_status = "completed"
        locked_ver.processing_error = None
        locked_ver.processed_at = completed_at
        _set_proc_lease(
            locked_ver,
            _build_proc_lease(
                owner_kind="completed",
                owner_token=None if job_id is not None else proc_token,
                epoch=next_epoch,
                now=completed_at,
                ttl_seconds=None if job_id is not None else 1,
                acquired_at=final_lease.get("acquired_at"),
                worker_id=worker_id,
                job_id=job_id,
            ),
        )
        _set_proc_summary(locked_ver, summary)

        if locked_job is not None:
            locked_job.status = "completed"
            locked_job.completed_at = completed_at
            locked_job.lease_token = None
            locked_job.lease_expires_at = None
            locked_job.lease_epoch = next_epoch
            locked_job.last_error = None
            locked_job.last_error_code = None

        audit_meta: dict[str, Any] = {
            "document_id": locked_doc.id,
            "page_count": total_pages,
            "chunk_count": len(prepared_chunks),
            "entity_count": len(prepared_entities),
            "ocr_page_count": len(summary["ocr_pages"]),
            "language": lang_clean,
        }
        if job_id is not None:
            audit_meta["job_id"] = job_id
        if worker_id is not None:
            audit_meta["worker_id"] = worker_id

        record_db_audit(
            db,
            event_type="document_version_processed",
            outcome="allowed",
            user_id=user_id_val,
            organization_id=org_id_val,
            active_matter_id=matter_id_val,
            target_resource_type="document_version",
            target_resource_id=locked_ver.id,
            reason="Extracted text, OCR/NER outputs, and deterministic chunks persisted.",
            metadata=audit_meta,
        )
        db.commit()
        return _build_status_response(db, doc=locked_doc, ver=locked_ver, idempotent_reuse=False)
    except HTTPException:
        db.rollback()
        raise
    except ProcessingLeaseLostError as exc:
        db.rollback()
        if raise_raw_exceptions:
            raise
        _record_isolated_processing_failure(
            db,
            user_id=user_id_val,
            organization_id=org_id_val,
            matter_id=matter_id_val,
            ver_id=ver_id_val,
            proc_token=proc_token,
            error_message=str(exc),
            now_fn=now_fn,
            mark_failed=False,
        )
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except Exception as exc:
        db.rollback()
        if raise_raw_exceptions:
            raise
        err_msg = f"Failed to persist extracted chunks and entities ({type(exc).__name__})."
        _record_isolated_processing_failure(
            db,
            user_id=user_id_val,
            organization_id=org_id_val,
            matter_id=matter_id_val,
            ver_id=ver_id_val,
            proc_token=proc_token,
            error_message=err_msg,
            now_fn=now_fn,
            mark_failed=True,
        )
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=err_msg) from exc
