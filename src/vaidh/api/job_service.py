"""Matter-scoped HTTP service layer for asynchronous processing job dispatch, inspection, and manual retry."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from vaidh.api.schemas import ProcessingJobListResponse, ProcessingJobResponse
from vaidh.config.runtime import RuntimeConfig
from vaidh.db.models import ProcessingJob, User
from vaidh.security.authz import record_db_audit, require_matter_access
from vaidh.security.isolation import ClientIsolationError
from vaidh.worker.queue_service import (
    JobAlreadyCompletedError,
    JobConflictError,
    JobParentScopeError,
    JobResourceNotFoundError,
    JobValidationError,
    enqueue_processing_job,
)

VALID_JOB_STATUSES = frozenset({"queued", "running", "completed", "dead_letter", "canceled"})


def _normalize_optional_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def to_processing_job_response(job: ProcessingJob) -> ProcessingJobResponse:
    """Serialize a ProcessingJob without exposing worker lease tokens, internal keys, or secrets."""
    queued_at_utc = _normalize_optional_utc(job.queued_at)
    assert queued_at_utc is not None
    return ProcessingJobResponse(
        job_id=job.id,
        document_id=job.document_id,
        version_id=job.document_version_id,
        matter_id=job.matter_id,
        organization_id=job.organization_id,
        parent_job_id=job.parent_job_id,
        job_type=job.job_type,
        language=job.language,
        force_ocr=bool(job.force_ocr),
        status=job.status,
        priority=int(job.priority),
        attempt_count=int(job.attempt_count),
        max_attempts=int(job.max_attempts),
        queued_at=queued_at_utc,
        started_at=_normalize_optional_utc(job.started_at),
        completed_at=_normalize_optional_utc(job.completed_at),
        dead_lettered_at=_normalize_optional_utc(job.dead_lettered_at),
        next_eligible_retry_at=_normalize_optional_utc(job.available_at) if job.status == "queued" else None,
        last_error_code=job.last_error_code,
        last_error=job.last_error,
    )


def _record_denied_job_audit(
    db: Session,
    *,
    event_type: str,
    user_id: str,
    organization_id: str | None,
    matter_id: str | None,
    target_resource_id: str,
    reason: str,
    metadata: dict[str, Any] | None = None,
) -> None:
    try:
        db.rollback()
    except Exception:
        pass
    try:
        record_db_audit(
            db,
            event_type=event_type,
            outcome="blocked",
            user_id=user_id,
            organization_id=organization_id,
            active_matter_id=matter_id,
            target_resource_type="processing_job",
            target_resource_id=target_resource_id,
            target_matter_id=matter_id,
            reason=reason,
            metadata=metadata or {},
        )
        db.commit()
    except Exception:
        try:
            db.rollback()
        except Exception:
            pass


def dispatch_document_version_processing_job(
    db: Session,
    *,
    runtime: RuntimeConfig,
    user: User,
    matter_id: str,
    document_id: str,
    version_id: str,
    language: str = "en",
    force_ocr: bool = False,
    priority: int = 100,
    retry_only: bool = False,
) -> ProcessingJobResponse:
    """Validate authorization/state and enqueue an asynchronous ProcessingJob without running OCR."""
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

    audit_ev = "processing_job_manual_retry_queued" if retry_only else "processing_job_queued"
    try:
        job = enqueue_processing_job(
            db,
            organization_id=matter.organization_id,
            matter_id=matter.id,
            document_id=document_id,
            version_id=version_id,
            requested_by_user_id=user.id,
            language=language,
            force_ocr=force_ocr,
            priority=priority,
            retry_only=retry_only,
            audit_event_type=audit_ev,
            runtime=runtime,
        )
    except JobValidationError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except JobResourceNotFoundError as exc:
        _record_denied_job_audit(
            db,
            event_type="processing_job_dispatch_denied",
            user_id=user.id,
            organization_id=matter.organization_id,
            matter_id=matter.id,
            target_resource_id=version_id,
            reason=str(exc),
            metadata={"document_id": document_id, "retry": bool(retry_only)},
        )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document version not found in authorized matter.",
        ) from exc
    except (JobAlreadyCompletedError, JobParentScopeError, JobConflictError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    return to_processing_job_response(job)


def get_matter_processing_job(
    db: Session,
    *,
    runtime: RuntimeConfig,
    user: User,
    matter_id: str,
    job_id: str,
) -> ProcessingJobResponse:
    """Return sanitized ProcessingJob status after enforcing matter read authorization."""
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

    job = db.scalar(
        select(ProcessingJob).where(
            ProcessingJob.id == job_id,
            ProcessingJob.matter_id == matter.id,
            ProcessingJob.organization_id == matter.organization_id,
        )
    )
    if job is None:
        _record_denied_job_audit(
            db,
            event_type="processing_job_status_denied",
            user_id=user.id,
            organization_id=matter.organization_id,
            matter_id=matter.id,
            target_resource_id=job_id,
            reason="Processing job not found in authorized matter.",
        )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Processing job not found in authorized matter.",
        )

    return to_processing_job_response(job)


def list_matter_processing_jobs(
    db: Session,
    *,
    runtime: RuntimeConfig,
    user: User,
    matter_id: str,
    status_filter: str | None = None,
    document_id: str | None = None,
    version_id: str | None = None,
    queued_from: datetime | None = None,
    queued_to: datetime | None = None,
    limit: int = 25,
    offset: int = 0,
) -> ProcessingJobListResponse:
    """Return paginated, tenant-scoped processing jobs for an authorized matter."""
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

    conditions = [
        ProcessingJob.organization_id == matter.organization_id,
        ProcessingJob.matter_id == matter.id,
    ]
    if status_filter is not None:
        clean_status = status_filter.strip().lower()
        if clean_status not in VALID_JOB_STATUSES:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Invalid status filter. Allowed: queued, running, completed, dead_letter, canceled.",
            )
        conditions.append(ProcessingJob.status == clean_status)

    if document_id is not None and document_id.strip():
        conditions.append(ProcessingJob.document_id == document_id.strip())
    if version_id is not None and version_id.strip():
        conditions.append(ProcessingJob.document_version_id == version_id.strip())

    q_from = _normalize_optional_utc(queued_from)
    q_to = _normalize_optional_utc(queued_to)
    if q_from is not None and q_to is not None and q_from > q_to:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="queued_from cannot be later than queued_to.",
        )
    if q_from is not None:
        conditions.append(ProcessingJob.queued_at >= q_from)
    if q_to is not None:
        conditions.append(ProcessingJob.queued_at <= q_to)

    bounded_limit = max(1, min(100, int(limit)))
    bounded_offset = max(0, int(offset))

    total = int(
        db.scalar(
            select(func.count()).select_from(ProcessingJob).where(*conditions)
        )
        or 0
    )
    rows = db.scalars(
        select(ProcessingJob)
        .where(*conditions)
        .order_by(ProcessingJob.queued_at.desc(), ProcessingJob.id.desc())
        .offset(bounded_offset)
        .limit(bounded_limit)
    ).all()

    return ProcessingJobListResponse(
        items=[to_processing_job_response(row) for row in rows],
        total=total,
        limit=bounded_limit,
        offset=bounded_offset,
    )


def retry_matter_processing_job(
    db: Session,
    *,
    runtime: RuntimeConfig,
    user: User,
    matter_id: str,
    job_id: str,
    language: str | None = None,
    force_ocr: bool | None = None,
    priority: int | None = None,
) -> ProcessingJobResponse:
    """Create a linked manual-retry ProcessingJob for a dead-lettered job without mutating history."""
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

    parent = db.scalar(
        select(ProcessingJob).where(
            ProcessingJob.id == job_id,
            ProcessingJob.matter_id == matter.id,
            ProcessingJob.organization_id == matter.organization_id,
        )
    )
    if parent is None:
        _record_denied_job_audit(
            db,
            event_type="processing_job_retry_denied",
            user_id=user.id,
            organization_id=matter.organization_id,
            matter_id=matter.id,
            target_resource_id=job_id,
            reason="Processing job not found in authorized matter.",
        )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Processing job not found in authorized matter.",
        )

    eff_lang = language if language is not None else parent.language
    eff_ocr = bool(force_ocr) if force_ocr is not None else bool(parent.force_ocr)
    eff_prio = int(priority) if priority is not None else int(parent.priority)

    try:
        new_job = enqueue_processing_job(
            db,
            organization_id=matter.organization_id,
            matter_id=matter.id,
            document_id=parent.document_id,
            version_id=parent.document_version_id,
            requested_by_user_id=user.id,
            language=eff_lang,
            force_ocr=eff_ocr,
            priority=eff_prio,
            parent_job_id=parent.id,
            retry_only=True,
            audit_event_type="processing_job_manual_retry_queued",
            runtime=runtime,
        )
    except JobValidationError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except JobResourceNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Target document version no longer exists in authorized matter.",
        ) from exc
    except JobParentScopeError as exc:
        _record_denied_job_audit(
            db,
            event_type="processing_job_retry_denied",
            user_id=user.id,
            organization_id=matter.organization_id,
            matter_id=matter.id,
            target_resource_id=parent.id,
            reason=str(exc),
        )
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except (JobAlreadyCompletedError, JobConflictError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    return to_processing_job_response(new_job)
