"""Matter-scoped crash-safe PDF upload, version management, archiving, verified download, and fenced recovery."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import logging
import re
import time
from typing import Any, BinaryIO
import uuid

from fastapi import HTTPException, UploadFile, status
from sqlalchemy import Engine, func, select, text
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from vaidh.api.schemas import (
    DocumentSummaryResponse,
    DocumentVersionResponse,
    UploadedDocumentResponse,
)
from vaidh.config.runtime import RuntimeConfig
from vaidh.db.models import Document, DocumentVersion, Matter, User
from vaidh.ingestion.pdf_validator import (
    PDFPageLimitError,
    PDFSizeLimitError,
    PDFValidationError,
    validate_and_stage_pdf,
)
from vaidh.security.authz import record_db_audit, require_matter_access
from vaidh.security.isolation import ClientIsolationError
from vaidh.storage.base import (
    ObjectNotFoundError,
    ObjectStorageBackend,
    StorageError,
    StorageIntegrityError,
    generate_object_key,
)

logger = logging.getLogger("vaidh.api.documents")

_DOCUMENT_KEY_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,159}$")
_VERSION_LABEL_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")


class UploadLeaseLostError(RuntimeError):
    """Raised when an active upload discovers its staging lease was preempted or invalidated."""


class UploadHeartbeatError(RuntimeError):
    """Raised when periodic upload lease renewal fails due to a persistence/database error."""


class _LeaseHeartbeatStream:
    """BinaryIO stream wrapper emitting periodic lease heartbeats during storage publication."""

    def __init__(
        self,
        inner: BinaryIO,
        *,
        heartbeat_fn: Callable[[datetime], None],
        interval_seconds: int,
        clock: Callable[[], datetime],
        initial_time: datetime,
    ) -> None:
        self._inner = inner
        self._heartbeat_fn = heartbeat_fn
        self._interval_seconds = max(1, int(interval_seconds))
        self._clock = clock
        self._last_heartbeat_at = _normalize_utc(initial_time)

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        now = _normalize_utc(self._clock())
        if (now - self._last_heartbeat_at).total_seconds() >= self._interval_seconds:
            self._heartbeat_fn(now)
            self._last_heartbeat_at = now
        return self._inner.read(size)


@dataclass
class StagingRecoveryReport:
    """Deterministic summary of a fenced staging-upload reconciliation pass."""

    scanned: int = 0
    skipped_active_grace: int = 0
    skipped_active_lease: int = 0
    skipped_claimed: int = 0
    recovered_stored: int = 0
    marked_failed_missing: int = 0
    cleaned_corrupt: int = 0
    refused_ownership_mismatch: int = 0
    errors: int = 0
    actions: list[dict[str, str]] = field(default_factory=list)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = datetime.fromisoformat(raw.strip())
    except ValueError:
        return None
    return _normalize_utc(parsed)


def _extract_lease(ver: DocumentVersion) -> dict[str, Any]:
    meta = ver.metadata_json if isinstance(ver.metadata_json, dict) else {}
    lease = meta.get("upload_lease")
    return dict(lease) if isinstance(lease, dict) else {}


def _build_lease(
    *,
    owner_kind: str,
    owner_token: str,
    epoch: int,
    now: datetime,
    ttl_seconds: int,
    acquired_at: str | None = None,
) -> dict[str, Any]:
    ref = _normalize_utc(now)
    expires = ref + timedelta(seconds=max(1, int(ttl_seconds)))
    return {
        "owner_kind": owner_kind,
        "owner_token": owner_token,
        "epoch": int(epoch),
        "acquired_at": acquired_at or ref.isoformat(),
        "renewed_at": ref.isoformat(),
        "expires_at": expires.isoformat(),
    }


def _set_version_lease(ver: DocumentVersion, lease: dict[str, Any]) -> None:
    base_meta = dict(ver.metadata_json) if isinstance(ver.metadata_json, dict) else {}
    base_meta["upload_lease"] = lease
    ver.metadata_json = base_meta
    flag_modified(ver, "metadata_json")


def _begin_write_lock_tx(db: Session, *, release_clean_read_tx: bool = False) -> None:
    """Acquire an eager write transaction on SQLite so concurrent writers serialize cleanly."""
    bind = db.get_bind()
    if bind is None or bind.dialect.name != "sqlite":
        return
    if db.in_transaction():
        if not release_clean_read_tx:
            return
        if not db.new and not db.dirty and not db.deleted:
            db.commit()
        else:
            return
    for attempt in range(5):
        try:
            db.execute(text("BEGIN IMMEDIATE"))
            return
        except OperationalError:
            if attempt == 4:
                raise
            time.sleep(0.02 * (attempt + 1))


def _lock_matter_row(db: Session, matter_id: str) -> Matter | None:
    stmt = select(Matter).where(Matter.id == matter_id).execution_options(populate_existing=True)
    bind = db.get_bind()
    if bind is not None and bind.dialect.name == "postgresql":
        stmt = stmt.with_for_update()
    return db.scalar(stmt)


def _lock_doc_row(db: Session, document_id: str) -> Document | None:
    stmt = select(Document).where(Document.id == document_id).execution_options(populate_existing=True)
    bind = db.get_bind()
    if bind is not None and bind.dialect.name == "postgresql":
        stmt = stmt.with_for_update()
    return db.scalar(stmt)


def _lock_version_row(
    db: Session,
    version_id: str,
    *,
    skip_locked: bool = False,
) -> DocumentVersion | None:
    stmt = (
        select(DocumentVersion)
        .where(DocumentVersion.id == version_id)
        .execution_options(populate_existing=True)
    )
    bind = db.get_bind()
    if bind is not None and bind.dialect.name == "postgresql":
        stmt = stmt.with_for_update(skip_locked=skip_locked)
    return db.scalar(stmt)


def _safe_compensating_delete(storage: ObjectStorageBackend, *, object_key: str, version_id: str) -> bool:
    """Delete an uncommitted/corrupt object and return True iff storage confirms it is absent."""
    try:
        storage.delete_object(object_key)
        return not storage.object_exists(object_key)
    except Exception as exc:
        logger.error("Compensating storage cleanup failed for version_id=%s (%s)", version_id, type(exc).__name__)
        return False


def _record_isolated_audit_and_status(
    db: Session,
    *,
    event_type: str,
    outcome: str,
    user_id: str | None,
    organization_id: str | None,
    active_matter_id: str | None,
    target_resource_type: str | None,
    target_resource_id: str | None,
    reason: str,
    metadata: dict | None = None,
    mark_version_failed_id: str | None = None,
    expected_upload_token: str | None = None,
) -> None:
    """Persist audit event (and fenced failed upload status) in an independent transaction."""
    try:
        db.rollback()
    except Exception:
        pass

    bind = db.get_bind()
    if bind is None:
        return

    try:
        with Session(bind=bind, expire_on_commit=False) as aux_db:
            if mark_version_failed_id is not None:
                _begin_write_lock_tx(aux_db)
                ver = _lock_version_row(aux_db, mark_version_failed_id)
                if ver is not None and ver.upload_status == "staging":
                    cur_lease = _extract_lease(ver)
                    token_ok = (
                        expected_upload_token is None
                        or (
                            cur_lease.get("owner_kind") == "upload"
                            and cur_lease.get("owner_token") == expected_upload_token
                        )
                    )
                    if token_ok:
                        ver.upload_status = "failed"
                        ver.is_active = False
                        _set_version_lease(
                            ver,
                            _build_lease(
                                owner_kind="failed",
                                owner_token=str(cur_lease.get("owner_token") or ""),
                                epoch=int(cur_lease.get("epoch", 0)) + 1,
                                now=_utcnow(),
                                ttl_seconds=1,
                                acquired_at=cur_lease.get("acquired_at"),
                            ),
                        )
                        doc = _lock_doc_row(aux_db, ver.document_id)
                        if doc is not None and doc.active_version_id == ver.id:
                            doc.active_version_id = None
            record_db_audit(
                aux_db,
                event_type=event_type,
                outcome=outcome,
                user_id=user_id,
                organization_id=organization_id,
                active_matter_id=active_matter_id,
                target_resource_type=target_resource_type,
                target_resource_id=target_resource_id,
                reason=reason,
                metadata=metadata,
            )
            aux_db.commit()
    except Exception as exc:
        logger.error("Isolated audit persistence failed for %s (%s)", event_type, type(exc).__name__)


def _handle_upload_abort(
    db: Session,
    *,
    storage: ObjectStorageBackend,
    user_id: str,
    matter: Matter,
    ver_id: str,
    object_key: str,
    upload_token: str,
    try_delete_storage: bool,
    reason: str,
    allow_mark_failed: bool = True,
) -> None:
    """Compensate storage safely (only if caller still owns staging record) and commit durable audit."""
    blob_absent = True
    if try_delete_storage:
        blob_absent = _safe_compensating_delete(storage, object_key=object_key, version_id=ver_id)
    else:
        try:
            blob_absent = not storage.object_exists(object_key)
        except Exception:
            blob_absent = False

    _record_isolated_audit_and_status(
        db,
        event_type="document_upload_failed",
        outcome="failed",
        user_id=user_id,
        organization_id=matter.organization_id,
        active_matter_id=matter.id,
        target_resource_type="document_version",
        target_resource_id=ver_id,
        reason=reason,
        mark_version_failed_id=ver_id if (allow_mark_failed and blob_absent) else None,
        expected_upload_token=upload_token,
    )


def renew_upload_lease(
    bind_or_session: Engine | Session,
    *,
    version_id: str,
    owner_token: str,
    expected_epoch: int | None = None,
    lease_ttl_seconds: int = 300,
    now: datetime | None = None,
) -> bool:
    """Extend an active upload's durable lease; refuses revival if preempted by recovery."""
    bind = bind_or_session if isinstance(bind_or_session, Engine) else bind_or_session.get_bind()
    if bind is None:
        return False

    ref_now = _normalize_utc(now or _utcnow())
    with Session(bind=bind, expire_on_commit=False) as lease_db:
        _begin_write_lock_tx(lease_db)
        ver = _lock_version_row(lease_db, version_id)
        if ver is None or ver.upload_status != "staging":
            lease_db.rollback()
            return False
        cur_lease = _extract_lease(ver)
        if cur_lease.get("owner_kind") != "upload" or cur_lease.get("owner_token") != owner_token:
            lease_db.rollback()
            return False
        if expected_epoch is not None and int(cur_lease.get("epoch", 0)) != int(expected_epoch):
            lease_db.rollback()
            return False
        new_lease = _build_lease(
            owner_kind="upload",
            owner_token=owner_token,
            epoch=int(cur_lease.get("epoch", 0)) + 1,
            now=ref_now,
            ttl_seconds=lease_ttl_seconds,
            acquired_at=cur_lease.get("acquired_at"),
        )
        _set_version_lease(ver, new_lease)
        lease_db.commit()
        return True


def _find_matter_duplicate_version(
    db: Session,
    *,
    matter_id: str,
    organization_id: str,
    sha256: str,
    exclude_version_id: str | None = None,
) -> DocumentVersion | None:
    stmt = (
        select(DocumentVersion)
        .where(
            DocumentVersion.matter_id == matter_id,
            DocumentVersion.organization_id == organization_id,
            DocumentVersion.sha256 == sha256,
            DocumentVersion.upload_status == "stored",
        )
        .order_by(DocumentVersion.created_at.asc(), DocumentVersion.id.asc())
    )
    if exclude_version_id is not None:
        stmt = stmt.where(DocumentVersion.id != exclude_version_id)
    return db.scalar(stmt)


def _compute_next_version_slot(
    existing_versions: list[DocumentVersion],
    requested_label: str | None,
) -> tuple[str, int]:
    used_labels = {v.version_label for v in existing_versions}
    max_num = 0
    for idx, v in enumerate(existing_versions, start=1):
        col_num = getattr(v, "version_number", None)
        if isinstance(col_num, int) and col_num > 0:
            candidate_num = col_num
        else:
            meta_num = (v.metadata_json or {}).get("version_number") if isinstance(v.metadata_json, dict) else None
            candidate_num = int(meta_num) if isinstance(meta_num, int) and meta_num > 0 else idx
        if candidate_num > max_num:
            max_num = candidate_num
    next_num = max_num + 1

    if requested_label is not None and requested_label.strip():
        label_clean = requested_label.strip()
        if not _VERSION_LABEL_RE.match(label_clean):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="version_label must be 1-64 alphanumeric, '.', '_', or '-' characters.",
            )
        if label_clean in used_labels:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Version label already exists for document.",
            )
        return label_clean, next_num

    num = next_num
    while f"v{num}" in used_labels:
        num += 1
    return f"v{num}", num


def _to_uploaded_response(
    *,
    doc: Document,
    ver: DocumentVersion,
    version_number: int,
) -> UploadedDocumentResponse:
    return UploadedDocumentResponse(
        document_id=doc.id,
        version_id=ver.id,
        matter_id=doc.matter_id,
        organization_id=doc.organization_id,
        document_key=doc.document_key,
        title=doc.title,
        document_type=doc.document_type,
        version_label=ver.version_label,
        version_number=version_number,
        filename=ver.filename,
        mime_type=ver.mime_type,
        sha256=ver.sha256,
        byte_size=int(ver.byte_size or 0),
        page_count=int(ver.page_count or 0),
        storage_backend=ver.storage_backend,
        upload_status=ver.upload_status,
        processing_status=ver.processing_status,
        is_active=ver.is_active,
        lifecycle_state=doc.lifecycle_state,
        uploaded_by_user_id=ver.uploaded_by_user_id,
        duplicate_of_version_id=ver.duplicate_of_version_id,
        revision_of_version_id=ver.revision_of_version_id,
        created_at=ver.created_at,
    )


def _to_version_response(
    ver: DocumentVersion,
    *,
    version_number: int,
    lifecycle_state: str,
) -> DocumentVersionResponse:
    return DocumentVersionResponse(
        id=ver.id,
        document_id=ver.document_id,
        matter_id=ver.matter_id,
        organization_id=ver.organization_id,
        version_label=ver.version_label,
        version_number=version_number,
        filename=ver.filename,
        mime_type=ver.mime_type,
        byte_size=ver.byte_size,
        page_count=ver.page_count,
        sha256=ver.sha256,
        upload_status=ver.upload_status,
        processing_status=ver.processing_status,
        is_active=ver.is_active,
        uploaded_by_user_id=ver.uploaded_by_user_id,
        duplicate_of_version_id=ver.duplicate_of_version_id,
        revision_of_version_id=ver.revision_of_version_id,
        lifecycle_state=lifecycle_state,
        created_at=ver.created_at,
    )


def _publish_validated_pdf_version(
    db: Session,
    *,
    storage: ObjectStorageBackend,
    runtime: RuntimeConfig,
    user: User,
    matter: Matter,
    upload_file: UploadFile,
    existing_document_id: str | None = None,
    title: str | None = None,
    document_key: str | None = None,
    document_type: str = "client_document",
    version_label: str | None = None,
    make_active: bool = True,
    allow_duplicate: bool = False,
    clock: Callable[[], datetime] | None = None,
) -> UploadedDocumentResponse:
    """Shared crash-safe two-transaction upload/version publication flow."""
    is_new_version = existing_document_id is not None

    if not is_new_version:
        doc_type_clean = (document_type or "client_document").strip()[:64] or "client_document"
        cleaned_key: str | None = None
        if document_key is not None and document_key.strip():
            cleaned_key = document_key.strip()
            if not _DOCUMENT_KEY_RE.match(cleaned_key):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail="document_key must be alphanumeric with '.', '_' or '-' characters only.",
                )
    else:
        doc_type_clean = "client_document"
        cleaned_key = None
        # Fail fast before PDF parsing when document is foreign, missing, or already archived
        pre_doc = db.scalar(
            select(Document).where(
                Document.id == existing_document_id,
                Document.matter_id == matter.id,
                Document.organization_id == matter.organization_id,
            )
        )
        if pre_doc is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found in authorized matter.",
            )
        if pre_doc.lifecycle_state != "active":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Archived documents cannot receive new versions.",
            )

    try:
        validated = validate_and_stage_pdf(
            upload_file.file,
            original_filename=upload_file.filename,
            declared_content_type=upload_file.content_type,
            max_bytes=runtime.max_upload_file_bytes,
            max_pages=runtime.max_pdf_pages,
        )
    except PDFSizeLimitError as exc:
        raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail=str(exc)) from exc
    except (PDFPageLimitError, PDFValidationError) as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

    ver_id = str(uuid.uuid4())
    upload_token = str(uuid.uuid4())
    now_fn = clock or _utcnow
    tx1_now = _normalize_utc(now_fn())
    lease_state = {"epoch": 1}

    try:
        # Tx1: Lock parent Matter (and target Document if versioning) so duplicate checks,
        # archive checks, and sequential version numbers serialize cleanly without holding locks over I/O.
        _begin_write_lock_tx(db, release_clean_read_tx=True)
        _lock_matter_row(db, matter.id)

        if is_new_version:
            assert existing_document_id is not None
            doc = _lock_doc_row(db, existing_document_id)
            if doc is None or doc.matter_id != matter.id or doc.organization_id != matter.organization_id:
                db.rollback()
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Document not found in authorized matter.",
                )
            if doc.lifecycle_state != "active":
                db.rollback()
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Archived documents cannot receive new versions.",
                )

            existing_vers = list(
                db.scalars(
                    select(DocumentVersion)
                    .where(DocumentVersion.document_id == doc.id)
                    .order_by(DocumentVersion.created_at.asc(), DocumentVersion.id.asc())
                ).all()
            )
            try:
                final_ver_label, ver_num = _compute_next_version_slot(existing_vers, version_label)
            except HTTPException:
                db.rollback()
                raise
            doc_id = doc.id
            revision_of_id = doc.active_version_id
        else:
            doc_id = str(uuid.uuid4())
            final_key = cleaned_key or f"doc-{uuid.uuid4().hex[:16]}"
            final_title = (title or validated.sanitized_filename[:-4]).strip()[:300] or "Uploaded Document"
            final_ver_label, ver_num = _compute_next_version_slot([], version_label)
            revision_of_id = None
            doc = Document(
                id=doc_id,
                organization_id=matter.organization_id,
                matter_id=matter.id,
                document_key=final_key,
                title=final_title,
                document_type=doc_type_clean,
                lifecycle_state="active",
                active_version_id=None,
                created_by_user_id=user.id,
            )
            db.add(doc)
            try:
                db.flush()
            except IntegrityError as exc:
                db.rollback()
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Document key already exists in this matter.",
                ) from exc

        dup_ver = _find_matter_duplicate_version(
            db,
            matter_id=matter.id,
            organization_id=matter.organization_id,
            sha256=validated.sha256,
        )
        if dup_ver is not None and not allow_duplicate:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Duplicate PDF content already exists in this matter; pass allow_duplicate=true to store explicitly.",
            )

        object_key = generate_object_key(
            organization_id=matter.organization_id,
            matter_id=matter.id,
            document_id=doc_id,
            version_id=ver_id,
            extension="pdf",
        )
        ver = DocumentVersion(
            id=ver_id,
            document_id=doc_id,
            organization_id=matter.organization_id,
            matter_id=matter.id,
            version_label=final_ver_label,
            version_number=ver_num,
            filename=validated.sanitized_filename,
            storage_uri=f"{storage.backend_name}://{object_key}",
            storage_backend=storage.backend_name,
            object_key=object_key,
            mime_type=validated.content_type,
            byte_size=validated.byte_size,
            page_count=validated.page_count,
            sha256=validated.sha256,
            is_active=False,
            upload_status="staging",
            processing_status="pending",
            uploaded_by_user_id=user.id,
            duplicate_of_version_id=dup_ver.id if (dup_ver is not None and allow_duplicate) else None,
            revision_of_version_id=revision_of_id,
            metadata_json={
                "uploaded_via": "multipart",
                "staging_committed": True,
                "version_number": ver_num,
                "requested_active": bool(make_active),
                "allow_duplicate": bool(allow_duplicate),
                "upload_lease": _build_lease(
                    owner_kind="upload",
                    owner_token=upload_token,
                    epoch=lease_state["epoch"],
                    now=tx1_now,
                    ttl_seconds=runtime.upload_lease_ttl_seconds,
                ),
            },
        )
        db.add(ver)
        try:
            db.commit()
        except IntegrityError as exc:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Document or version conflict while creating staging record.",
            ) from exc

        bind = db.get_bind()

        def _heartbeat_tick(at_time: datetime) -> None:
            if bind is None:
                return
            try:
                ok = renew_upload_lease(
                    bind,
                    version_id=ver_id,
                    owner_token=upload_token,
                    expected_epoch=lease_state["epoch"],
                    lease_ttl_seconds=runtime.upload_lease_ttl_seconds,
                    now=at_time,
                )
            except Exception as exc:
                raise UploadHeartbeatError("Upload lease heartbeat database failure.") from exc
            if not ok:
                raise UploadLeaseLostError("Upload lease preempted or expired during storage write.")
            lease_state["epoch"] += 1

        # Step 2: Publish validated file to ObjectStorageBackend with periodic lease heartbeats
        try:
            with validated.staging_path.open("rb") as blob_stream:
                heartbeat_stream = _LeaseHeartbeatStream(
                    blob_stream,
                    heartbeat_fn=_heartbeat_tick,
                    interval_seconds=runtime.upload_lease_heartbeat_seconds,
                    clock=now_fn,
                    initial_time=tx1_now,
                )
                storage.put_object(
                    object_key,
                    heartbeat_stream,
                    content_type=validated.content_type,
                    expected_sha256=validated.sha256,
                )
        except UploadLeaseLostError as exc:
            _handle_upload_abort(
                db,
                storage=storage,
                user_id=user.id,
                matter=matter,
                ver_id=ver_id,
                object_key=object_key,
                upload_token=upload_token,
                try_delete_storage=False,
                allow_mark_failed=False,
                reason="Upload aborted mid-stream because lease ownership was lost.",
            )
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Upload lease lost during storage publication.",
            ) from exc
        except UploadHeartbeatError as exc:
            _handle_upload_abort(
                db,
                storage=storage,
                user_id=user.id,
                matter=matter,
                ver_id=ver_id,
                object_key=object_key,
                upload_token=upload_token,
                try_delete_storage=False,
                allow_mark_failed=False,
                reason="Upload aborted mid-stream due to lease heartbeat failure.",
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Upload lease renewal failed during storage publication.",
            ) from exc
        except StorageError as exc:
            _handle_upload_abort(
                db,
                storage=storage,
                user_id=user.id,
                matter=matter,
                ver_id=ver_id,
                object_key=object_key,
                upload_token=upload_token,
                try_delete_storage=False,
                reason=f"Object storage persistence failed ({type(exc).__name__}).",
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Unable to store uploaded document.",
            ) from exc

        # Step 3: Renew upload lease before verification, confirming epoch & upload ownership
        if bind is not None:
            try:
                _heartbeat_tick(_normalize_utc(now_fn()))
            except UploadLeaseLostError as exc:
                _handle_upload_abort(
                    db,
                    storage=storage,
                    user_id=user.id,
                    matter=matter,
                    ver_id=ver_id,
                    object_key=object_key,
                    upload_token=upload_token,
                    try_delete_storage=False,
                    allow_mark_failed=False,
                    reason="Upload lease preempted before verification.",
                )
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Upload lease expired and was reclaimed before completion.",
                ) from exc
            except UploadHeartbeatError as exc:
                _handle_upload_abort(
                    db,
                    storage=storage,
                    user_id=user.id,
                    matter=matter,
                    ver_id=ver_id,
                    object_key=object_key,
                    upload_token=upload_token,
                    try_delete_storage=False,
                    allow_mark_failed=False,
                    reason="Upload lease renewal failed before verification.",
                )
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Upload lease renewal failed before verification.",
                ) from exc

        # Verify complete stored object bytes and metadata before final DB transition
        try:
            verified_meta = storage.verify_object(object_key, validated.sha256)
        except (StorageIntegrityError, ObjectNotFoundError, StorageError) as exc:
            _handle_upload_abort(
                db,
                storage=storage,
                user_id=user.id,
                matter=matter,
                ver_id=ver_id,
                object_key=object_key,
                upload_token=upload_token,
                try_delete_storage=True,
                reason=f"Post-write storage verification failed ({type(exc).__name__}).",
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Uploaded document failed post-write integrity verification.",
            ) from exc

        if verified_meta.byte_size != validated.byte_size or verified_meta.sha256 != validated.sha256:
            _handle_upload_abort(
                db,
                storage=storage,
                user_id=user.id,
                matter=matter,
                ver_id=ver_id,
                object_key=object_key,
                upload_token=upload_token,
                try_delete_storage=True,
                reason="Stored blob checksum or byte-size verification mismatch.",
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Uploaded document failed post-write integrity verification.",
            )

        # Tx2: Lock Matter -> Document -> DocumentVersion, re-check lifecycle/duplicate/fence, then finalize
        _begin_write_lock_tx(db, release_clean_read_tx=True)
        _lock_matter_row(db, matter.id)
        locked_doc = _lock_doc_row(db, doc_id)
        locked_ver = _lock_version_row(db, ver_id)
        if locked_doc is None or locked_ver is None:
            _handle_upload_abort(
                db,
                storage=storage,
                user_id=user.id,
                matter=matter,
                ver_id=ver_id,
                object_key=object_key,
                upload_token=upload_token,
                try_delete_storage=False,
                allow_mark_failed=False,
                reason="Staging metadata vanished before upload finalization.",
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Unable to finalize document upload metadata.",
            )

        cur_lease = _extract_lease(locked_ver)
        if (
            locked_ver.upload_status != "staging"
            or cur_lease.get("owner_kind") != "upload"
            or cur_lease.get("owner_token") != upload_token
            or int(cur_lease.get("epoch", 0)) != lease_state["epoch"]
        ):
            _handle_upload_abort(
                db,
                storage=storage,
                user_id=user.id,
                matter=matter,
                ver_id=ver_id,
                object_key=object_key,
                upload_token=upload_token,
                try_delete_storage=False,
                allow_mark_failed=False,
                reason="Upload lease or fencing epoch lost to concurrent recovery before Tx2 finalization.",
            )
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Upload lease expired and was reclaimed before finalization.",
            )

        # Reject concurrent archive that completed while PDF was streaming to storage
        if locked_doc.lifecycle_state != "active":
            _handle_upload_abort(
                db,
                storage=storage,
                user_id=user.id,
                matter=matter,
                ver_id=ver_id,
                object_key=object_key,
                upload_token=upload_token,
                try_delete_storage=True,
                reason="Document was archived before version upload finalized.",
            )
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Document was archived while version upload was in progress.",
            )

        # Re-check matter duplicate policy under lock in case a concurrent identical upload finished Tx2 first
        concurrent_dup = _find_matter_duplicate_version(
            db,
            matter_id=matter.id,
            organization_id=matter.organization_id,
            sha256=locked_ver.sha256,
            exclude_version_id=locked_ver.id,
        )
        if concurrent_dup is not None:
            if not allow_duplicate:
                _handle_upload_abort(
                    db,
                    storage=storage,
                    user_id=user.id,
                    matter=matter,
                    ver_id=ver_id,
                    object_key=object_key,
                    upload_token=upload_token,
                    try_delete_storage=True,
                    reason="Concurrent duplicate PDF upload finalized first.",
                )
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Duplicate PDF content already exists in this matter; pass allow_duplicate=true to store explicitly.",
                )
            if locked_ver.duplicate_of_version_id is None:
                locked_ver.duplicate_of_version_id = concurrent_dup.id

        activate_this = bool(make_active) or (locked_doc.active_version_id is None)
        if activate_this:
            active_siblings = list(
                db.scalars(
                    select(DocumentVersion)
                    .where(
                        DocumentVersion.document_id == locked_doc.id,
                        DocumentVersion.is_active.is_(True),
                        DocumentVersion.id != locked_ver.id,
                    )
                    .execution_options(populate_existing=True)
                ).all()
            )
            for sib in active_siblings:
                sib.is_active = False
            if active_siblings:
                db.flush()
            locked_ver.is_active = True
            locked_doc.active_version_id = locked_ver.id
        else:
            locked_ver.is_active = False

        locked_ver.upload_status = "stored"
        _set_version_lease(
            locked_ver,
            _build_lease(
                owner_kind="completed",
                owner_token=upload_token,
                epoch=lease_state["epoch"] + 1,
                now=_normalize_utc(now_fn()),
                ttl_seconds=1,
                acquired_at=cur_lease.get("acquired_at"),
            ),
        )

        record_db_audit(
            db,
            event_type="document_version_uploaded" if is_new_version else "document_uploaded",
            outcome="allowed",
            user_id=user.id,
            organization_id=matter.organization_id,
            active_matter_id=matter.id,
            target_resource_type="document_version",
            target_resource_id=locked_ver.id,
            reason=(
                f"Uploaded and verified PDF version '{locked_ver.version_label}'."
                if is_new_version
                else "Uploaded and verified PDF document."
            ),
            metadata={
                "document_id": locked_doc.id,
                "version_label": locked_ver.version_label,
                "version_number": ver_num,
                "byte_size": locked_ver.byte_size,
                "page_count": locked_ver.page_count,
                "storage_backend": locked_ver.storage_backend,
                "is_active": locked_ver.is_active,
                "duplicate_of_version_id": locked_ver.duplicate_of_version_id,
            },
        )
        try:
            db.commit()
        except IntegrityError as exc:
            _handle_upload_abort(
                db,
                storage=storage,
                user_id=user.id,
                matter=matter,
                ver_id=ver_id,
                object_key=object_key,
                upload_token=upload_token,
                try_delete_storage=True,
                reason="Database conflict while finalizing upload.",
            )
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Document conflict while saving upload metadata.",
            ) from exc
        except Exception as exc:
            _handle_upload_abort(
                db,
                storage=storage,
                user_id=user.id,
                matter=matter,
                ver_id=ver_id,
                object_key=object_key,
                upload_token=upload_token,
                try_delete_storage=True,
                reason=f"Database error while finalizing upload ({type(exc).__name__}).",
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Unable to finalize document upload metadata.",
            ) from exc

        return _to_uploaded_response(doc=locked_doc, ver=locked_ver, version_number=ver_num)
    finally:
        validated.cleanup()


def upload_matter_document(
    db: Session,
    *,
    storage: ObjectStorageBackend,
    runtime: RuntimeConfig,
    user: User,
    matter_id: str,
    upload_file: UploadFile,
    title: str | None = None,
    document_key: str | None = None,
    document_type: str = "client_document",
    allow_duplicate: bool = False,
    clock: Callable[[], datetime] | None = None,
) -> UploadedDocumentResponse:
    """Authorize, validate PDF, and durably create a new matter document (v1)."""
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

    return _publish_validated_pdf_version(
        db,
        storage=storage,
        runtime=runtime,
        user=user,
        matter=matter,
        upload_file=upload_file,
        existing_document_id=None,
        title=title,
        document_key=document_key,
        document_type=document_type,
        version_label="v1",
        make_active=True,
        allow_duplicate=allow_duplicate,
        clock=clock,
    )


def upload_document_version(
    db: Session,
    *,
    storage: ObjectStorageBackend,
    runtime: RuntimeConfig,
    user: User,
    matter_id: str,
    document_id: str,
    upload_file: UploadFile,
    version_label: str | None = None,
    make_active: bool = True,
    allow_duplicate: bool = False,
    clock: Callable[[], datetime] | None = None,
) -> UploadedDocumentResponse:
    """Authorize and durably upload a new immutable PDF version on an active matter document."""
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

    return _publish_validated_pdf_version(
        db,
        storage=storage,
        runtime=runtime,
        user=user,
        matter=matter,
        upload_file=upload_file,
        existing_document_id=document_id,
        version_label=version_label,
        make_active=make_active,
        allow_duplicate=allow_duplicate,
        clock=clock,
    )


def list_matter_documents(
    db: Session,
    *,
    runtime: RuntimeConfig,
    user: User,
    matter_id: str,
    include_archived: bool = True,
) -> list[DocumentSummaryResponse]:
    """List documents scoped to an authorized matter without exposing storage internals."""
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

    stmt = (
        select(Document)
        .where(
            Document.matter_id == matter.id,
            Document.organization_id == matter.organization_id,
        )
        .order_by(Document.created_at.asc(), Document.id.asc())
    )
    if not include_archived:
        stmt = stmt.where(Document.lifecycle_state == "active")
    docs = list(db.scalars(stmt).all())

    counts = dict(
        db.execute(
            select(DocumentVersion.document_id, func.count(DocumentVersion.id))
            .where(
                DocumentVersion.matter_id == matter.id,
                DocumentVersion.organization_id == matter.organization_id,
                DocumentVersion.upload_status == "stored",
            )
            .group_by(DocumentVersion.document_id)
        ).all()
    )

    return [
        DocumentSummaryResponse(
            id=d.id,
            matter_id=d.matter_id,
            organization_id=d.organization_id,
            document_key=d.document_key,
            title=d.title,
            document_type=d.document_type,
            lifecycle_state=d.lifecycle_state,
            active_version_id=d.active_version_id,
            version_count=int(counts.get(d.id, 0)),
            archived_at=d.archived_at,
            archived_by_user_id=d.archived_by_user_id,
            created_by_user_id=d.created_by_user_id,
            created_at=d.created_at,
            updated_at=d.updated_at,
        )
        for d in docs
    ]


def list_document_versions_for_matter(
    db: Session,
    *,
    runtime: RuntimeConfig,
    user: User,
    matter_id: str,
    document_id: str,
    include_incomplete: bool = False,
) -> list[DocumentVersionResponse]:
    """List authorized document versions (including historical versions on archived documents)."""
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
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found in authorized matter.",
        )

    stmt = (
        select(DocumentVersion)
        .where(
            DocumentVersion.document_id == doc.id,
            DocumentVersion.matter_id == matter.id,
            DocumentVersion.organization_id == matter.organization_id,
        )
        .order_by(DocumentVersion.created_at.asc(), DocumentVersion.id.asc())
    )
    if not include_incomplete:
        stmt = stmt.where(DocumentVersion.upload_status == "stored")

    versions = list(db.scalars(stmt).all())
    if not versions:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found in authorized matter.",
        )

    results: list[DocumentVersionResponse] = []
    for idx, ver in enumerate(versions, start=1):
        col_num = getattr(ver, "version_number", None)
        if isinstance(col_num, int) and col_num > 0:
            ver_num = col_num
        else:
            meta_num = (ver.metadata_json or {}).get("version_number") if isinstance(ver.metadata_json, dict) else None
            ver_num = int(meta_num) if isinstance(meta_num, int) and meta_num > 0 else idx
        results.append(
            _to_version_response(
                ver,
                version_number=ver_num,
                lifecycle_state=doc.lifecycle_state,
            )
        )
    return results


def archive_matter_document(
    db: Session,
    *,
    runtime: RuntimeConfig,
    user: User,
    matter_id: str,
    document_id: str,
) -> DocumentSummaryResponse:
    """Archive a document without deleting stored versions or blobs; freezes future mutations."""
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

    _begin_write_lock_tx(db, release_clean_read_tx=True)
    _lock_matter_row(db, matter.id)
    doc = _lock_doc_row(db, document_id)
    if doc is None or doc.matter_id != matter.id or doc.organization_id != matter.organization_id:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found in authorized matter.",
        )

    if doc.lifecycle_state == "archived":
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document is already archived.",
        )

    archived_at = _utcnow()
    doc.lifecycle_state = "archived"
    doc.archived_at = archived_at
    doc.archived_by_user_id = user.id

    stored_count = int(
        db.scalar(
            select(func.count())
            .select_from(DocumentVersion)
            .where(
                DocumentVersion.document_id == doc.id,
                DocumentVersion.upload_status == "stored",
            )
        )
        or 0
    )

    record_db_audit(
        db,
        event_type="document_archived",
        outcome="allowed",
        user_id=user.id,
        organization_id=matter.organization_id,
        active_matter_id=matter.id,
        target_resource_type="document",
        target_resource_id=doc.id,
        reason="Archived document while preserving all versions and stored objects.",
        metadata={
            "document_key": doc.document_key,
            "active_version_id": doc.active_version_id,
            "version_count": stored_count,
        },
    )
    db.commit()
    db.refresh(doc)

    return DocumentSummaryResponse(
        id=doc.id,
        matter_id=doc.matter_id,
        organization_id=doc.organization_id,
        document_key=doc.document_key,
        title=doc.title,
        document_type=doc.document_type,
        lifecycle_state=doc.lifecycle_state,
        active_version_id=doc.active_version_id,
        version_count=stored_count,
        archived_at=doc.archived_at,
        archived_by_user_id=doc.archived_by_user_id,
        created_by_user_id=doc.created_by_user_id,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )


def _expected_object_prefix(ver: DocumentVersion) -> str:
    return (
        f"orgs/{ver.organization_id}/matters/{ver.matter_id}/"
        f"documents/{ver.document_id}/versions/{ver.id}/"
    )


def _try_claim_staging_for_recovery(
    bind: Engine,
    *,
    version_id: str,
    ref_now: datetime,
    cutoff: datetime,
    claim_ttl_seconds: int,
    claim_token: str,
    expected_backend: str,
) -> tuple[str, dict[str, Any] | None]:
    """Phase 1: Atomically claim a truly abandoned staging record via lock + lease fencing."""
    with Session(bind=bind, expire_on_commit=False) as claim_db:
        _begin_write_lock_tx(claim_db)
        ver = _lock_version_row(claim_db, version_id, skip_locked=True)
        if ver is None or ver.upload_status != "staging":
            claim_db.rollback()
            return "skipped_claimed", None

        lease = _extract_lease(ver)
        owner_kind = lease.get("owner_kind")
        lease_expires = _parse_iso_utc(lease.get("expires_at"))
        created_utc = _normalize_utc(ver.created_at)

        if owner_kind == "upload":
            if lease_expires is not None and lease_expires > ref_now:
                claim_db.rollback()
                return "skipped_active_lease", None
            if created_utc > cutoff:
                claim_db.rollback()
                return "skipped_active_grace", None
        elif owner_kind == "recovery":
            if lease_expires is not None and lease_expires > ref_now:
                claim_db.rollback()
                return "skipped_claimed", None
        else:
            if created_utc > cutoff:
                claim_db.rollback()
                return "skipped_active_grace", None

        claim_epoch = int(lease.get("epoch", 0)) + 1
        _set_version_lease(
            ver,
            _build_lease(
                owner_kind="recovery",
                owner_token=claim_token,
                epoch=claim_epoch,
                now=ref_now,
                ttl_seconds=claim_ttl_seconds,
                acquired_at=lease.get("acquired_at"),
            ),
        )

        obj_key = ver.object_key or ""
        ref_count = (
            int(
                claim_db.scalar(
                    select(func.count()).select_from(DocumentVersion).where(DocumentVersion.object_key == obj_key)
                )
                or 0
            )
            if obj_key
            else 0
        )
        prefix_ok = bool(obj_key) and obj_key.startswith(_expected_object_prefix(ver))
        backend_ok = ver.storage_backend == expected_backend
        snapshot = {
            "id": ver.id,
            "document_id": ver.document_id,
            "organization_id": ver.organization_id,
            "matter_id": ver.matter_id,
            "object_key": obj_key,
            "sha256": ver.sha256,
            "byte_size": ver.byte_size,
            "uploaded_by_user_id": ver.uploaded_by_user_id,
            "claim_epoch": claim_epoch,
            "ownership_valid": prefix_ok and backend_ok and ref_count == 1,
        }
        claim_db.commit()
        return "claimed", snapshot


def _finalize_claimed_recovery(
    bind: Engine,
    *,
    storage: ObjectStorageBackend,
    snapshot: dict[str, Any],
    claim_token: str,
    outcome_kind: str,
    verified_byte_size: int | None = None,
    delete_corrupt_objects: bool = True,
) -> str:
    """Phase 3: Re-validate fence & ownership under row lock before committing state or deleting objects."""
    ver_id = str(snapshot["id"])
    expected_epoch = int(snapshot["claim_epoch"])

    with Session(bind=bind, expire_on_commit=False) as fin_db:
        _begin_write_lock_tx(fin_db)
        doc = _lock_doc_row(fin_db, str(snapshot["document_id"]))
        ver = _lock_version_row(fin_db, ver_id)
        if ver is None or ver.upload_status != "staging":
            fin_db.rollback()
            return "skipped_claimed"

        cur_lease = _extract_lease(ver)
        if (
            cur_lease.get("owner_kind") != "recovery"
            or cur_lease.get("owner_token") != claim_token
            or int(cur_lease.get("epoch", 0)) != expected_epoch
        ):
            fin_db.rollback()
            return "skipped_claimed"

        obj_key = ver.object_key or ""
        expected_prefix = _expected_object_prefix(ver)
        ref_count = (
            int(
                fin_db.scalar(
                    select(func.count()).select_from(DocumentVersion).where(DocumentVersion.object_key == obj_key)
                )
                or 0
            )
            if obj_key
            else 0
        )
        still_owns_object = (
            obj_key == snapshot["object_key"]
            and bool(obj_key)
            and obj_key.startswith(expected_prefix)
            and ver.storage_backend == storage.backend_name
            and ref_count == 1
        )

        if outcome_kind == "ownership_mismatch" or not still_owns_object:
            ver.upload_status = "failed"
            ver.is_active = False
            if doc is not None and doc.active_version_id == ver.id:
                doc.active_version_id = None
            _set_version_lease(
                ver,
                _build_lease(
                    owner_kind="failed",
                    owner_token=claim_token,
                    epoch=expected_epoch + 1,
                    now=_utcnow(),
                    ttl_seconds=1,
                    acquired_at=cur_lease.get("acquired_at"),
                ),
            )
            record_db_audit(
                fin_db,
                event_type="document_upload_reconcile_refused",
                outcome="blocked",
                user_id=ver.uploaded_by_user_id,
                organization_id=ver.organization_id,
                active_matter_id=ver.matter_id,
                target_resource_type="document_version",
                target_resource_id=ver.id,
                reason="Refused staging recovery due to missing/cross-tenant/shared object_key.",
            )
            fin_db.commit()
            return "refused_ownership_mismatch"

        if outcome_kind == "missing":
            ver.upload_status = "failed"
            ver.is_active = False
            if doc is not None and doc.active_version_id == ver.id:
                doc.active_version_id = None
            _set_version_lease(
                ver,
                _build_lease(
                    owner_kind="failed",
                    owner_token=claim_token,
                    epoch=expected_epoch + 1,
                    now=_utcnow(),
                    ttl_seconds=1,
                    acquired_at=cur_lease.get("acquired_at"),
                ),
            )
            record_db_audit(
                fin_db,
                event_type="document_upload_reconciled_failed",
                outcome="failed",
                user_id=ver.uploaded_by_user_id,
                organization_id=ver.organization_id,
                active_matter_id=ver.matter_id,
                target_resource_type="document_version",
                target_resource_id=ver.id,
                reason="Stale staging upload had no object in storage after lease expiry.",
            )
            fin_db.commit()
            return "marked_failed_missing"

        if outcome_kind == "recovered":
            ver.upload_status = "stored"
            other_active = fin_db.scalar(
                select(DocumentVersion.id).where(
                    DocumentVersion.document_id == ver.document_id,
                    DocumentVersion.is_active.is_(True),
                    DocumentVersion.id != ver.id,
                )
            )
            if (
                doc is not None
                and doc.lifecycle_state == "active"
                and doc.active_version_id is None
                and other_active is None
            ):
                ver.is_active = True
                doc.active_version_id = ver.id
            _set_version_lease(
                ver,
                _build_lease(
                    owner_kind="completed",
                    owner_token=claim_token,
                    epoch=expected_epoch + 1,
                    now=_utcnow(),
                    ttl_seconds=1,
                    acquired_at=cur_lease.get("acquired_at"),
                ),
            )
            record_db_audit(
                fin_db,
                event_type="document_upload_recovered",
                outcome="allowed",
                user_id=ver.uploaded_by_user_id,
                organization_id=ver.organization_id,
                active_matter_id=ver.matter_id,
                target_resource_type="document_version",
                target_resource_id=ver.id,
                reason="Recovered stale staging upload after full object verification.",
                metadata={"document_id": ver.document_id, "byte_size": verified_byte_size},
            )
            fin_db.commit()
            return "recovered_stored"

        # outcome_kind == "corrupt": fence + ownership + ref_count re-validated under lock BEFORE deleting blob
        deleted_cleanly = True
        if delete_corrupt_objects:
            deleted_cleanly = _safe_compensating_delete(storage, object_key=obj_key, version_id=ver.id)
        if deleted_cleanly:
            ver.upload_status = "failed"
        ver.is_active = False
        if doc is not None and doc.active_version_id == ver.id:
            doc.active_version_id = None
        _set_version_lease(
            ver,
            _build_lease(
                owner_kind="failed" if deleted_cleanly else "recovery",
                owner_token=claim_token,
                epoch=expected_epoch + 1,
                now=_utcnow(),
                ttl_seconds=1 if deleted_cleanly else 60,
                acquired_at=cur_lease.get("acquired_at"),
            ),
        )
        record_db_audit(
            fin_db,
            event_type="document_upload_reconciled_failed",
            outcome="failed",
            user_id=ver.uploaded_by_user_id,
            organization_id=ver.organization_id,
            active_matter_id=ver.matter_id,
            target_resource_type="document_version",
            target_resource_id=ver.id,
            reason="Stale staging object failed integrity check during reconciliation.",
        )
        fin_db.commit()
        return "cleaned_corrupt"


def reconcile_staging_uploads(
    db: Session,
    *,
    storage: ObjectStorageBackend,
    min_age_seconds: int = 300,
    claim_ttl_seconds: int = 120,
    now: datetime | None = None,
    organization_id: str | None = None,
    matter_id: str | None = None,
    delete_corrupt_objects: bool = True,
) -> StagingRecoveryReport:
    """Three-phase fenced reconciliation safe under concurrent uploads and concurrent recovery runs."""
    report = StagingRecoveryReport()
    bind = db.get_bind()
    if bind is None:
        return report

    ref_now = _normalize_utc(now or _utcnow())
    cutoff = ref_now - timedelta(seconds=max(0, int(min_age_seconds)))

    stmt = select(DocumentVersion.id).where(DocumentVersion.upload_status == "staging")
    if organization_id is not None:
        stmt = stmt.where(DocumentVersion.organization_id == organization_id)
    if matter_id is not None:
        stmt = stmt.where(DocumentVersion.matter_id == matter_id)

    candidate_ids = list(db.scalars(stmt.order_by(DocumentVersion.created_at.asc())).all())
    if bind.dialect.name == "sqlite" and db.in_transaction() and not (db.new or db.dirty or db.deleted):
        db.commit()

    for cand_id in candidate_ids:
        report.scanned += 1
        claim_token = str(uuid.uuid4())
        status_tag, snapshot = _try_claim_staging_for_recovery(
            bind,
            version_id=cand_id,
            ref_now=ref_now,
            cutoff=cutoff,
            claim_ttl_seconds=claim_ttl_seconds,
            claim_token=claim_token,
            expected_backend=storage.backend_name,
        )
        if status_tag == "skipped_active_grace":
            report.skipped_active_grace += 1
            continue
        if status_tag == "skipped_active_lease":
            report.skipped_active_lease += 1
            continue
        if status_tag != "claimed" or snapshot is None:
            report.skipped_claimed += 1
            continue

        if not snapshot["ownership_valid"]:
            result_tag = _finalize_claimed_recovery(
                bind,
                storage=storage,
                snapshot=snapshot,
                claim_token=claim_token,
                outcome_kind="ownership_mismatch",
            )
            if result_tag == "refused_ownership_mismatch":
                report.refused_ownership_mismatch += 1
                report.actions.append({"version_id": cand_id, "action": result_tag})
            else:
                report.skipped_claimed += 1
            continue

        obj_key = str(snapshot["object_key"])
        try:
            exists = storage.object_exists(obj_key)
        except Exception as exc:
            report.errors += 1
            report.actions.append({"version_id": cand_id, "action": f"storage_check_error:{type(exc).__name__}"})
            continue

        if not exists:
            result_tag = _finalize_claimed_recovery(
                bind,
                storage=storage,
                snapshot=snapshot,
                claim_token=claim_token,
                outcome_kind="missing",
            )
            if result_tag == "marked_failed_missing":
                report.marked_failed_missing += 1
                report.actions.append({"version_id": cand_id, "action": result_tag})
            else:
                report.skipped_claimed += 1
            continue

        verified_size: int | None = None
        outcome_kind = "corrupt"
        try:
            verified = storage.verify_object(obj_key, str(snapshot["sha256"]))
            expected_size = snapshot["byte_size"]
            if expected_size is None or verified.byte_size == int(expected_size):
                outcome_kind = "recovered"
                verified_size = verified.byte_size
        except (StorageIntegrityError, ObjectNotFoundError, StorageError):
            outcome_kind = "corrupt"

        result_tag = _finalize_claimed_recovery(
            bind,
            storage=storage,
            snapshot=snapshot,
            claim_token=claim_token,
            outcome_kind=outcome_kind,
            verified_byte_size=verified_size,
            delete_corrupt_objects=delete_corrupt_objects,
        )
        if result_tag == "recovered_stored":
            report.recovered_stored += 1
            report.actions.append({"version_id": cand_id, "action": result_tag})
        elif result_tag == "cleaned_corrupt":
            report.cleaned_corrupt += 1
            report.actions.append({"version_id": cand_id, "action": result_tag})
        elif result_tag == "refused_ownership_mismatch":
            report.refused_ownership_mismatch += 1
            report.actions.append({"version_id": cand_id, "action": result_tag})
        else:
            report.skipped_claimed += 1

    db.expire_all()
    return report


def prepare_authorized_download(
    db: Session,
    *,
    storage: ObjectStorageBackend,
    runtime: RuntimeConfig,
    user: User,
    matter_id: str,
    document_id: str,
    version_id: str,
) -> tuple[Iterator[bytes], int, str, str]:
    """Authorize, look up DB object_key, verify full checksum & byte size, and open stream."""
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

    ver = db.scalar(
        select(DocumentVersion).where(
            DocumentVersion.id == version_id,
            DocumentVersion.document_id == document_id,
            DocumentVersion.matter_id == matter.id,
            DocumentVersion.organization_id == matter.organization_id,
        )
    )
    if ver is None or ver.upload_status != "stored" or not ver.object_key:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document version not found in authorized matter.",
        )

    try:
        meta = storage.verify_object(ver.object_key, ver.sha256)
    except ObjectNotFoundError as exc:
        _record_isolated_audit_and_status(
            db,
            event_type="document_download_failed",
            outcome="failed",
            user_id=user.id,
            organization_id=matter.organization_id,
            active_matter_id=matter.id,
            target_resource_type="document_version",
            target_resource_id=ver.id,
            reason="Stored object missing from backend during download verification.",
        )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Stored document content is unavailable.",
        ) from exc
    except (StorageIntegrityError, StorageError) as exc:
        _record_isolated_audit_and_status(
            db,
            event_type="document_download_failed",
            outcome="failed",
            user_id=user.id,
            organization_id=matter.organization_id,
            active_matter_id=matter.id,
            target_resource_type="document_version",
            target_resource_id=ver.id,
            reason=f"Stored object integrity check failed ({type(exc).__name__}).",
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Stored document integrity verification failed.",
        ) from exc

    if ver.byte_size is not None and meta.byte_size != int(ver.byte_size):
        _record_isolated_audit_and_status(
            db,
            event_type="document_download_failed",
            outcome="failed",
            user_id=user.id,
            organization_id=matter.organization_id,
            active_matter_id=matter.id,
            target_resource_type="document_version",
            target_resource_id=ver.id,
            reason="Stored object byte-size mismatch during download verification.",
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Stored document integrity verification failed.",
        )

    stream = storage.open_object(ver.object_key, expected_sha256=ver.sha256)
    _record_isolated_audit_and_status(
        db,
        event_type="document_downloaded",
        outcome="allowed",
        user_id=user.id,
        organization_id=matter.organization_id,
        active_matter_id=matter.id,
        target_resource_type="document_version",
        target_resource_id=ver.id,
        reason="Verified checksum and initiated PDF download stream.",
        metadata={"document_id": document_id, "byte_size": meta.byte_size},
    )
    return stream, meta.byte_size, ver.filename, (ver.mime_type or "application/pdf")
