"""Matter-scoped crash-safe PDF upload, verified download, and fenced staging recovery services."""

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

from vaidh.api.schemas import UploadedDocumentResponse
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


def _begin_write_lock_tx(db: Session) -> None:
    """Acquire an eager write transaction on SQLite so concurrent writers serialize cleanly."""
    bind = db.get_bind()
    if bind is None or bind.dialect.name != "sqlite":
        return
    if db.in_transaction():
        return
    for attempt in range(4):
        try:
            db.execute(text("BEGIN IMMEDIATE"))
            return
        except OperationalError:
            if attempt == 3:
                raise
            time.sleep(0.02 * (attempt + 1))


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
    clock: Callable[[], datetime] | None = None,
) -> UploadedDocumentResponse:
    """Authorize, stream-validate PDF, commit leased staging record, publish & verify blob, then finalize."""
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

    doc_type_clean = (document_type or "client_document").strip()[:64] or "client_document"
    cleaned_key: str | None = None
    if document_key is not None and document_key.strip():
        cleaned_key = document_key.strip()
        if not _DOCUMENT_KEY_RE.match(cleaned_key):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="document_key must be alphanumeric with '.', '_' or '-' characters only.",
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

    doc_id = str(uuid.uuid4())
    ver_id = str(uuid.uuid4())
    upload_token = str(uuid.uuid4())
    now_fn = clock or _utcnow
    tx1_now = _normalize_utc(now_fn())
    lease_state = {"epoch": 1}
    final_key = cleaned_key or f"doc-{uuid.uuid4().hex[:16]}"
    final_title = (title or validated.sanitized_filename[:-4]).strip()[:300] or "Uploaded Document"
    object_key = generate_object_key(
        organization_id=matter.organization_id,
        matter_id=matter.id,
        document_id=doc_id,
        version_id=ver_id,
        extension="pdf",
    )

    try:
        # Tx1: Persist durable staging metadata + active upload lease BEFORE publishing object bytes.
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
        ver = DocumentVersion(
            id=ver_id,
            document_id=doc_id,
            organization_id=matter.organization_id,
            matter_id=matter.id,
            version_label="v1",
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
            metadata_json={
                "uploaded_via": "multipart",
                "staging_committed": True,
                "upload_lease": _build_lease(
                    owner_kind="upload",
                    owner_token=upload_token,
                    epoch=lease_state["epoch"],
                    now=tx1_now,
                    ttl_seconds=runtime.upload_lease_ttl_seconds,
                ),
            },
        )
        db.add(doc)
        db.flush()
        db.add(ver)
        try:
            db.commit()
        except IntegrityError as exc:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Document key already exists in this matter.",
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

        # Tx2: Fenced promotion to stored + active under eager write / row lock
        _begin_write_lock_tx(db)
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

        locked_ver.upload_status = "stored"
        locked_ver.is_active = True
        locked_doc.active_version_id = locked_ver.id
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
            event_type="document_uploaded",
            outcome="allowed",
            user_id=user.id,
            organization_id=matter.organization_id,
            active_matter_id=matter.id,
            target_resource_type="document_version",
            target_resource_id=locked_ver.id,
            reason="Uploaded and verified PDF document.",
            metadata={
                "document_id": locked_doc.id,
                "version_label": locked_ver.version_label,
                "byte_size": locked_ver.byte_size,
                "page_count": locked_ver.page_count,
                "storage_backend": locked_ver.storage_backend,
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

        return UploadedDocumentResponse(
            document_id=locked_doc.id,
            version_id=locked_ver.id,
            matter_id=matter.id,
            organization_id=matter.organization_id,
            document_key=locked_doc.document_key,
            title=locked_doc.title,
            document_type=locked_doc.document_type,
            version_label=locked_ver.version_label,
            filename=locked_ver.filename,
            mime_type=locked_ver.mime_type,
            sha256=locked_ver.sha256,
            byte_size=int(locked_ver.byte_size or 0),
            page_count=int(locked_ver.page_count or 0),
            storage_backend=locked_ver.storage_backend,
            upload_status=locked_ver.upload_status,
            processing_status=locked_ver.processing_status,
            is_active=locked_ver.is_active,
            uploaded_by_user_id=locked_ver.uploaded_by_user_id,
            created_at=locked_ver.created_at,
        )
    finally:
        validated.cleanup()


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
            if doc is not None and doc.active_version_id is None and other_active is None:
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
    """Three-phase fenced reconciliation safe under concurrent uploads and concurrent recovery runs.

    1. Claim: short locked transaction verifies age + expired upload/recovery lease and sets a durable recovery lease.
    2. Inspect: outside DB locks, checks strict tenant prefix and verifies stored object checksum & byte size.
    3. Finalize: re-locks row, verifies recovery fence `(owner_token, epoch)` and `upload_status=='staging'` before
       promoting to `stored`, marking `failed`, or deleting corrupt exclusively owned objects.
    """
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
    # Release any read transaction snapshot held on SQLite before Phase 1 isolated write transactions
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
