"""Durable PostgreSQL-backed transactional processing job queue.

Canonical multi-table lock order across all transactions:
    Organization -> Document -> DocumentVersion -> ProcessingJob
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
import logging
import os
import random
from typing import Any
import uuid

from sqlalchemy import func, or_, select
from sqlalchemy.exc import DBAPIError, IntegrityError, OperationalError
from sqlalchemy.orm import Session

from vaidh.api.document_service import (
    _begin_write_lock_tx,
    _lock_doc_row,
    _lock_version_row,
    _normalize_utc,
    _parse_iso_utc,
    _utcnow,
)
from vaidh.api.processing_service import (
    ProcessingBoundedError,
    ProcessingHeartbeatError,
    ProcessingHeartbeatShutdownError,
    ProcessingLeaseLostError,
    _apply_bounded_db_timeouts,
    _build_proc_lease,
    _extract_proc_lease,
    _lock_job_row,
    _run_leased_processing_pipeline,
    _sanitize_error_message,
    _set_proc_lease,
)
from vaidh.api.schemas import DocumentProcessingStatusResponse
from vaidh.config.runtime import RuntimeConfig
from vaidh.db.models import (
    Document,
    DocumentVersion,
    Matter,
    Organization,
    ProcessingJob,
)
from vaidh.security.authz import record_db_audit
from vaidh.storage.base import (
    ObjectNotFoundError,
    ObjectStorageBackend,
    StorageError,
    StorageIntegrityError,
    StorageIOError,
)

logger = logging.getLogger("vaidh.worker.queue")

_VALID_LANGUAGES = frozenset({"en", "hi"})


class QueueError(RuntimeError):
    """Base error for durable processing queue operations."""


class JobValidationError(QueueError):
    """Raised when enqueue parameters fail input validation."""


class JobConflictError(QueueError):
    """Raised when job creation/retry conflicts with current resource or active-job state."""


class JobResourceNotFoundError(JobConflictError):
    """Raised when the target document version or parent job does not exist in tenant scope."""


class JobParentScopeError(QueueError):
    """Raised when parent_job_id violates same-version/document/matter/org scoping."""


class JobAlreadyCompletedError(QueueError):
    """Raised when enqueueing a job for an already completed document version."""


@dataclass(frozen=True)
class ClaimedProcessingJob:
    """In-memory snapshot of an atomically claimed ProcessingJob & DocumentVersion lease."""

    job_id: str
    organization_id: str
    matter_id: str
    matter_code: str
    document_id: str
    document_version_id: str
    requested_by_user_id: str | None
    document_type: str
    document_title: str
    object_key: str
    expected_sha256: str | None
    expected_byte_size: int | None
    language: str
    force_ocr: bool
    worker_id: str
    lease_token: str
    lease_epoch: int
    lease_expires_at: datetime
    attempt_count: int
    max_attempts: int
    claimed_at: datetime


@dataclass(frozen=True)
class JobExecutionResult:
    """Structured result of executing a single claimed processing job."""

    job_id: str
    version_id: str
    outcome: str
    attempt_count: int
    status_response: DocumentProcessingStatusResponse | None = None
    next_available_at: datetime | None = None
    error_code: str | None = None
    error_message: str | None = None


@dataclass(frozen=True)
class ReaperReport:
    """Summary of an expired-lease reaper pass."""

    scanned_count: int
    requeued_count: int
    dead_lettered_count: int
    skipped_count: int
    requeued_job_ids: tuple[str, ...]
    dead_lettered_job_ids: tuple[str, ...]


def compute_retry_delay_seconds(
    *,
    attempt_count: int,
    base_delay_seconds: float,
    max_delay_seconds: float,
    jitter_ratio: float,
    rng_fn: Callable[[], float] | None = None,
) -> float:
    """Compute bounded exponential backoff with deterministic optional symmetric jitter."""
    base = max(0.0, float(base_delay_seconds))
    cap = max(base, float(max_delay_seconds))
    exponent = max(0, int(attempt_count) - 1)
    raw = min(cap, base * (2.0 ** exponent))

    jitter = min(0.5, max(0.0, float(jitter_ratio)))
    if jitter == 0.0 or raw == 0.0:
        return round(raw, 6)

    rand_source = rng_fn or random.random
    u = min(1.0, max(0.0, float(rand_source())))
    factor = 1.0 + jitter * (2.0 * u - 1.0)
    return round(max(0.0, min(cap, raw * factor)), 6)


def classify_processing_error(exc: BaseException) -> tuple[str, str, bool]:
    """Classify a processing failure as (category, error_code, retryable)."""
    if isinstance(exc, ProcessingLeaseLostError):
        return ("lease_lost", "processing_lease_lost", False)
    if isinstance(exc, ProcessingHeartbeatShutdownError):
        return ("heartbeat_shutdown", "heartbeat_shutdown_timeout", True)
    if isinstance(exc, ProcessingHeartbeatError):
        return ("retryable", "processing_heartbeat_error", True)
    if isinstance(exc, ProcessingBoundedError):
        return ("permanent", "bounded_processing_error", False)
    if isinstance(exc, StorageIntegrityError):
        return ("permanent", "storage_integrity_error", False)
    if isinstance(exc, ObjectNotFoundError):
        return ("permanent", "storage_object_not_found", False)
    if isinstance(exc, StorageIOError):
        return ("retryable", "storage_io_error", True)
    if isinstance(exc, StorageError):
        return ("retryable", "storage_transient_error", True)
    if isinstance(exc, (OperationalError, DBAPIError)):
        return ("retryable", f"db_{type(exc).__name__.lower()}", True)
    if isinstance(exc, (OSError, TimeoutError)):
        return ("retryable", f"io_{type(exc).__name__.lower()}", True)
    return ("retryable", f"unexpected_{type(exc).__name__.lower()}", True)


def _lock_org_row(
    db: Session,
    organization_id: str,
    *,
    skip_locked: bool = False,
) -> Organization | None:
    bind = db.get_bind()
    stmt = select(Organization).where(Organization.id == organization_id)
    if bind is not None and bind.dialect.name == "postgresql":
        stmt = stmt.with_for_update(skip_locked=skip_locked)
    return db.scalar(stmt)


def _lock_doc_skip(db: Session, document_id: str, *, skip_locked: bool = False) -> Document | None:
    bind = db.get_bind()
    stmt = select(Document).where(Document.id == document_id)
    if bind is not None and bind.dialect.name == "postgresql":
        stmt = stmt.with_for_update(skip_locked=skip_locked)
    return db.scalar(stmt)


def _lock_ver_skip(db: Session, version_id: str, *, skip_locked: bool = False) -> DocumentVersion | None:
    bind = db.get_bind()
    stmt = select(DocumentVersion).where(DocumentVersion.id == version_id)
    if bind is not None and bind.dialect.name == "postgresql":
        stmt = stmt.with_for_update(skip_locked=skip_locked)
    return db.scalar(stmt)


def _sync_active_version_status(ver: DocumentVersion) -> None:
    """Keep legacy version_lease/status fields synchronized cleanly."""
    if ver.processing_status is None:
        ver.processing_status = "pending"


def enqueue_processing_job(
    db: Session,
    *,
    organization_id: str,
    matter_id: str,
    document_id: str,
    version_id: str,
    requested_by_user_id: str | None = None,
    language: str = "en",
    force_ocr: bool = False,
    priority: int = 100,
    max_attempts: int | None = None,
    parent_job_id: str | None = None,
    available_at: datetime | None = None,
    retry_only: bool = False,
    audit_event_type: str = "processing_job_queued",
    runtime: RuntimeConfig | None = None,
    clock: Callable[[], datetime] | None = None,
) -> ProcessingJob:
    """Validate ownership/state and durably enqueue a new ProcessingJob row."""
    now_fn = clock or _utcnow
    now = _normalize_utc(now_fn())
    lang_clean = (language or "en").strip().lower()
    if lang_clean not in _VALID_LANGUAGES:
        raise JobValidationError("Unsupported processing language. Supported values: 'en', 'hi'.")

    eff_max_attempts = int(
        max_attempts
        if max_attempts is not None
        else (runtime.processing_job_max_attempts if runtime is not None else 3)
    )
    if eff_max_attempts < 1:
        raise JobValidationError("max_attempts must be >= 1.")

    prio = int(priority)
    if prio < 0 or prio > 10000:
        raise JobValidationError("priority must be between 0 and 10000.")

    avail_dt = _normalize_utc(available_at) if available_at is not None else now

    _begin_write_lock_tx(db, release_clean_read_tx=True)
    if runtime is not None:
        _apply_bounded_db_timeouts(
            db,
            lock_timeout_ms=runtime.db_lock_timeout_ms,
            statement_timeout_ms=runtime.db_statement_timeout_ms,
        )

    # Canonical lock order: Document -> DocumentVersion -> ProcessingJob
    doc = _lock_doc_row(db, document_id)
    ver = _lock_version_row(db, version_id)
    if (
        doc is None
        or ver is None
        or doc.organization_id != organization_id
        or doc.matter_id != matter_id
        or ver.document_id != doc.id
        or ver.matter_id != matter_id
        or ver.organization_id != organization_id
    ):
        db.rollback()
        raise JobResourceNotFoundError("Document version not found in authorized organization and matter.")

    if doc.lifecycle_state != "active":
        db.rollback()
        raise JobConflictError("Archived documents cannot be queued for processing.")

    if ver.upload_status != "stored" or not ver.object_key:
        db.rollback()
        raise JobConflictError("Only stored and verified document versions can be queued.")

    if ver.processing_status == "completed":
        db.rollback()
        raise JobAlreadyCompletedError("Document version processing is already completed.")

    cur_ver_lease = _extract_proc_lease(ver)
    lease_is_expired = False
    if ver.processing_status == "processing":
        lease_exp = _parse_iso_utc(cur_ver_lease.get("expires_at"))
        if lease_exp is not None and lease_exp > now:
            db.rollback()
            raise JobConflictError("Document version currently has an active processing lease.")
        lease_is_expired = True

    existing_active = db.scalar(
        select(ProcessingJob)
        .where(
            ProcessingJob.document_version_id == ver.id,
            ProcessingJob.job_type == "process_version",
            ProcessingJob.status.in_(("queued", "running")),
        )
        .limit(1)
    )
    if existing_active is not None:
        db.rollback()
        raise JobConflictError("An active queued or running job already exists for this version.")

    effective_parent_id = parent_job_id
    if retry_only and effective_parent_id is None:
        latest_dlq = db.scalar(
            select(ProcessingJob)
            .where(
                ProcessingJob.document_version_id == ver.id,
                ProcessingJob.document_id == doc.id,
                ProcessingJob.matter_id == matter_id,
                ProcessingJob.organization_id == organization_id,
                ProcessingJob.status == "dead_letter",
            )
            .order_by(ProcessingJob.queued_at.desc(), ProcessingJob.id.desc())
            .limit(1)
        )
        if latest_dlq is not None:
            effective_parent_id = latest_dlq.id
        elif ver.processing_status != "failed" and not lease_is_expired:
            db.rollback()
            raise JobConflictError("Retry is only allowed for failed, dead-lettered, or expired processing attempts.")

    parent_epoch = 0
    if effective_parent_id is not None:
        parent_job = _lock_job_row(db, effective_parent_id)
        if (
            parent_job is None
            or parent_job.organization_id != organization_id
            or parent_job.matter_id != matter_id
            or parent_job.document_id != doc.id
            or parent_job.document_version_id != ver.id
        ):
            db.rollback()
            raise JobParentScopeError(
                "parent_job_id must reference a job within the exact same document version, matter, and organization."
            )
        if parent_job.status != "dead_letter":
            db.rollback()
            raise JobConflictError("Manual retry requires parent_job_id with status='dead_letter'.")
        already_retried_child = db.scalar(
            select(ProcessingJob.id)
            .where(
                ProcessingJob.parent_job_id == parent_job.id,
                ProcessingJob.document_version_id == ver.id,
            )
            .limit(1)
        )
        if already_retried_child is not None:
            db.rollback()
            raise JobConflictError("This dead-lettered processing job has already been retried.")
        parent_epoch = int(parent_job.lease_epoch or 0)

    queued_epoch = max(int(cur_ver_lease.get("epoch", 0)), parent_epoch) + 1

    job = ProcessingJob(
        id=str(uuid.uuid4()),
        organization_id=organization_id,
        matter_id=matter_id,
        document_id=doc.id,
        document_version_id=ver.id,
        requested_by_user_id=requested_by_user_id,
        parent_job_id=effective_parent_id,
        job_type="process_version",
        language=lang_clean,
        force_ocr=bool(force_ocr),
        status="queued",
        priority=prio,
        attempt_count=0,
        max_attempts=eff_max_attempts,
        available_at=avail_dt,
        queued_at=now,
        lease_epoch=queued_epoch,
    )
    db.add(job)
    try:
        db.flush()
    except IntegrityError as exc:
        db.rollback()
        raise JobConflictError("Processing job conflicts with an active or invalid constraint.") from exc

    ver.processing_status = "pending"
    ver.processing_error = None
    _set_proc_lease(
        ver,
        _build_proc_lease(
            owner_kind="queued",
            owner_token=None,
            epoch=queued_epoch,
            now=now,
            ttl_seconds=None,
            acquired_at=cur_ver_lease.get("acquired_at"),
            worker_id=None,
            job_id=job.id,
        ),
    )

    event_name = (audit_event_type or "processing_job_queued").strip()[:80] or "processing_job_queued"
    record_db_audit(
        db,
        event_type=event_name,
        outcome="allowed",
        user_id=requested_by_user_id,
        organization_id=organization_id,
        active_matter_id=matter_id,
        target_resource_type="processing_job",
        target_resource_id=job.id,
        reason=(
            "Queued manual retry processing job linked to dead-lettered parent."
            if effective_parent_id is not None
            else "Queued durable background processing job."
        ),
        metadata={
            "document_id": doc.id,
            "version_id": ver.id,
            "parent_job_id": effective_parent_id,
            "language": lang_clean,
            "force_ocr": bool(force_ocr),
            "priority": prio,
            "max_attempts": eff_max_attempts,
            "retry": bool(retry_only or effective_parent_id is not None),
        },
    )
    db.commit()
    db.refresh(job)
    return job


def _list_fair_candidate_orgs(
    db: Session,
    *,
    now: datetime,
    max_concurrent_per_org: int,
) -> list[str]:
    """Return eligible organization IDs ordered by least running jobs, then earliest priority/time."""
    ready_rows = db.execute(
        select(
            ProcessingJob.organization_id,
            func.min(ProcessingJob.priority).label("min_prio"),
            func.min(ProcessingJob.available_at).label("min_avail"),
            func.min(ProcessingJob.queued_at).label("min_queued"),
        )
        .where(
            ProcessingJob.status == "queued",
            ProcessingJob.available_at <= now,
            ProcessingJob.attempt_count < ProcessingJob.max_attempts,
        )
        .group_by(ProcessingJob.organization_id)
    ).all()
    if not ready_rows:
        return []

    running_rows = db.execute(
        select(
            ProcessingJob.organization_id,
            func.count(ProcessingJob.id).label("running_count"),
        )
        .where(ProcessingJob.status == "running")
        .group_by(ProcessingJob.organization_id)
    ).all()
    running_by_org = {row[0]: int(row[1]) for row in running_rows}

    eligible: list[tuple[int, int, datetime, datetime, str]] = []
    for org_id, min_prio, min_avail, min_queued in ready_rows:
        run_cnt = running_by_org.get(org_id, 0)
        if run_cnt < max_concurrent_per_org:
            eligible.append(
                (
                    run_cnt,
                    int(min_prio),
                    _normalize_utc(min_avail),
                    _normalize_utc(min_queued),
                    str(org_id),
                )
            )
    eligible.sort()
    return [item[4] for item in eligible]


def claim_next_processing_job(
    db: Session,
    *,
    runtime: RuntimeConfig,
    worker_id: str | None = None,
    clock: Callable[[], datetime] | None = None,
) -> ClaimedProcessingJob | None:
    """Fairly & race-safely claim one ready job using Organization -> Document -> Version -> Job order."""
    now_fn = clock or _utcnow
    now = _normalize_utc(now_fn())
    eff_worker_id = (
        (worker_id or runtime.worker_id or "").strip()
        or f"worker-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    )
    max_per_org = max(1, int(runtime.max_concurrent_jobs_per_org))

    candidate_orgs = _list_fair_candidate_orgs(
        db,
        now=now,
        max_concurrent_per_org=max_per_org,
    )
    if db.in_transaction():
        db.rollback()
    if not candidate_orgs:
        return None

    for org_id in candidate_orgs:
        while True:
            # Strict single-org transaction guarantees zero cross-org lock acquisition
            _begin_write_lock_tx(db, release_clean_read_tx=True)
            _apply_bounded_db_timeouts(
                db,
                lock_timeout_ms=runtime.db_lock_timeout_ms,
                statement_timeout_ms=runtime.db_statement_timeout_ms,
            )

            # 1. Lock Organization row first to serialize org concurrency accounting
            locked_org = _lock_org_row(db, org_id, skip_locked=True)
            if locked_org is None:
                db.rollback()
                break

            cur_running = int(
                db.scalar(
                    select(func.count())
                    .select_from(ProcessingJob)
                    .where(
                        ProcessingJob.organization_id == org_id,
                        ProcessingJob.status == "running",
                    )
                )
                or 0
            )
            if cur_running >= max_per_org:
                db.rollback()
                break

            # 2. Scan candidate job tuples WITHOUT locking ProcessingJob yet (canonical order!)
            candidates = db.execute(
                select(
                    ProcessingJob.id,
                    ProcessingJob.document_id,
                    ProcessingJob.document_version_id,
                )
                .where(
                    ProcessingJob.organization_id == org_id,
                    ProcessingJob.status == "queued",
                    ProcessingJob.available_at <= now,
                    ProcessingJob.attempt_count < ProcessingJob.max_attempts,
                )
                .order_by(
                    ProcessingJob.priority.asc(),
                    ProcessingJob.available_at.asc(),
                    ProcessingJob.queued_at.asc(),
                    ProcessingJob.id.asc(),
                )
                .limit(10)
            ).all()

            if not candidates:
                db.rollback()
                break

            recheck_org = False
            for cand_job_id, cand_doc_id, cand_ver_id in candidates:
                claimed_snapshot: ClaimedProcessingJob | None = None
                terminal_cleanup = False

                with db.begin_nested():
                    # Strict lock order: Document -> DocumentVersion -> ProcessingJob
                    doc = _lock_doc_skip(db, cand_doc_id, skip_locked=True)
                    ver = _lock_ver_skip(db, cand_ver_id, skip_locked=True)
                    job = _lock_job_row(db, cand_job_id, skip_locked=True)

                    if job is None or doc is None or ver is None:
                        continue
                    if (
                        job.organization_id != org_id
                        or doc.organization_id != org_id
                        or ver.organization_id != org_id
                        or doc.matter_id != job.matter_id
                        or ver.matter_id != job.matter_id
                        or ver.document_id != doc.id
                        or job.document_version_id != ver.id
                    ):
                        continue
                    if (
                        job.status != "queued"
                        or _normalize_utc(job.available_at) > now
                        or int(job.attempt_count) >= int(job.max_attempts)
                    ):
                        continue

                    if ver.processing_status == "completed":
                        job.status = "completed"
                        job.completed_at = ver.processed_at or now
                        job.lease_token = None
                        job.lease_expires_at = None
                        job.last_error = None
                        job.last_error_code = None
                        terminal_cleanup = True
                    elif doc.lifecycle_state != "active" or ver.upload_status != "stored" or not ver.object_key:
                        job.status = "canceled"
                        job.lease_token = None
                        job.lease_expires_at = None
                        job.last_error = "Target document version is no longer active and stored."
                        job.last_error_code = "version_ineligible"
                        terminal_cleanup = True
                    else:
                        cur_ver_lease = _extract_proc_lease(ver)
                        if ver.processing_status == "processing":
                            ver_exp = _parse_iso_utc(cur_ver_lease.get("expires_at"))
                            if ver_exp is not None and ver_exp > now:
                                # Active lease (e.g., sync call) holds DocumentVersion; skip safely
                                continue

                        matter = db.scalar(select(Matter).where(Matter.id == doc.matter_id))
                        matter_code = matter.matter_code if matter is not None else doc.matter_id

                        lease_token = uuid.uuid4().hex
                        next_epoch = max(int(job.lease_epoch or 0), int(cur_ver_lease.get("epoch", 0))) + 1
                        ttl_sec = max(1, int(runtime.processing_lease_ttl_seconds))
                        lease_expires_at = now + timedelta(seconds=ttl_sec)
                        new_attempt = int(job.attempt_count) + 1

                        job.status = "running"
                        job.worker_id = eff_worker_id
                        job.lease_token = lease_token
                        job.lease_epoch = next_epoch
                        job.lease_expires_at = lease_expires_at
                        job.attempt_count = new_attempt
                        job.started_at = now
                        job.last_error = None
                        job.last_error_code = None

                        ver.processing_status = "processing"
                        ver.processing_error = None
                        _set_proc_lease(
                            ver,
                            _build_proc_lease(
                                owner_kind="processing",
                                owner_token=lease_token,
                                epoch=next_epoch,
                                now=now,
                                ttl_seconds=ttl_sec,
                                worker_id=eff_worker_id,
                                job_id=job.id,
                            ),
                        )

                        record_db_audit(
                            db,
                            event_type="processing_job_claimed",
                            outcome="allowed",
                            user_id=job.requested_by_user_id,
                            organization_id=org_id,
                            active_matter_id=doc.matter_id,
                            target_resource_type="processing_job",
                            target_resource_id=job.id,
                            reason="Worker claimed durable processing lease.",
                            metadata={
                                "document_id": doc.id,
                                "version_id": ver.id,
                                "worker_id": eff_worker_id,
                                "attempt_count": new_attempt,
                                "lease_epoch": next_epoch,
                            },
                        )
                        claimed_snapshot = ClaimedProcessingJob(
                            job_id=job.id,
                            organization_id=org_id,
                            matter_id=doc.matter_id,
                            matter_code=matter_code,
                            document_id=doc.id,
                            document_version_id=ver.id,
                            requested_by_user_id=job.requested_by_user_id,
                            document_type=doc.document_type,
                            document_title=doc.title,
                            object_key=ver.object_key,
                            expected_sha256=ver.sha256,
                            expected_byte_size=ver.byte_size,
                            language=job.language,
                            force_ocr=bool(job.force_ocr),
                            worker_id=eff_worker_id,
                            lease_token=lease_token,
                            lease_epoch=next_epoch,
                            lease_expires_at=lease_expires_at,
                            attempt_count=new_attempt,
                            max_attempts=int(job.max_attempts),
                            claimed_at=now,
                        )

                if claimed_snapshot is not None:
                    db.commit()
                    return claimed_snapshot
                if terminal_cleanup:
                    db.commit()
                    recheck_org = True
                    break

            if recheck_org:
                continue
            db.rollback()
            break

    return None


def _record_audit_only(
    db: Session,
    *,
    event_type: str,
    outcome: str,
    claimed: ClaimedProcessingJob,
    reason: str,
    metadata: dict[str, Any],
) -> None:
    try:
        db.rollback()
    except Exception:
        pass
    try:
        record_db_audit(
            db,
            event_type=event_type,
            outcome=outcome,
            user_id=claimed.requested_by_user_id,
            organization_id=claimed.organization_id,
            active_matter_id=claimed.matter_id,
            target_resource_type="processing_job",
            target_resource_id=claimed.job_id,
            reason=reason,
            metadata=metadata,
        )
        db.commit()
    except Exception as audit_exc:
        logger.error("Worker audit write failed (%s)", type(audit_exc).__name__)
        try:
            db.rollback()
        except Exception:
            pass


def execute_claimed_processing_job(
    db: Session,
    claimed: ClaimedProcessingJob,
    *,
    storage: ObjectStorageBackend,
    runtime: RuntimeConfig,
    pdf_extractor_factory: Callable[[], Any] | None = None,
    entity_extractor_factory: Callable[[], Any] | None = None,
    clock: Callable[[], datetime] | None = None,
    rng_fn: Callable[[], float] | None = None,
) -> JobExecutionResult:
    """Execute a claimed job through the leased pipeline and handle completion/retry/dead-letter."""
    now_fn = clock or _utcnow
    try:
        status_resp = _run_leased_processing_pipeline(
            db,
            storage=storage,
            runtime=runtime,
            user_id=claimed.requested_by_user_id,
            organization_id=claimed.organization_id,
            matter_id=claimed.matter_id,
            matter_code=claimed.matter_code,
            document_id=claimed.document_id,
            version_id=claimed.document_version_id,
            doc_type=claimed.document_type,
            doc_title=claimed.document_title,
            object_key=claimed.object_key,
            expected_sha256=claimed.expected_sha256,
            expected_byte_size=claimed.expected_byte_size,
            language=claimed.language,
            force_ocr=claimed.force_ocr,
            proc_token=claimed.lease_token,
            initial_epoch=claimed.lease_epoch,
            tx1_now=claimed.claimed_at,
            job_id=claimed.job_id,
            worker_id=claimed.worker_id,
            pdf_extractor_factory=pdf_extractor_factory,
            entity_extractor_factory=entity_extractor_factory,
            clock=now_fn,
            raise_raw_exceptions=True,
        )
        return JobExecutionResult(
            job_id=claimed.job_id,
            version_id=claimed.document_version_id,
            outcome="completed",
            attempt_count=claimed.attempt_count,
            status_response=status_resp,
        )
    except Exception as exc:
        hb_still_alive = bool(getattr(exc, "vaidh_hb_still_alive", False)) or isinstance(
            exc, ProcessingHeartbeatShutdownError
        )
        if hb_still_alive:
            _record_audit_only(
                db,
                event_type="processing_job_heartbeat_shutdown_aborted",
                outcome="failed",
                claimed=claimed,
                reason="Heartbeat thread remained alive past shutdown timeout; skipped failure DB mutation.",
                metadata={
                    "document_id": claimed.document_id,
                    "version_id": claimed.document_version_id,
                    "worker_id": claimed.worker_id,
                    "attempt_count": claimed.attempt_count,
                },
            )
            return JobExecutionResult(
                job_id=claimed.job_id,
                version_id=claimed.document_version_id,
                outcome="heartbeat_shutdown_aborted",
                attempt_count=claimed.attempt_count,
                error_code="heartbeat_shutdown_timeout",
                error_message="Heartbeat thread remained alive past shutdown timeout.",
            )

        category, error_code, retryable = classify_processing_error(exc)
        clean_err = _sanitize_error_message(exc)[:500]
        if category == "lease_lost":
            _record_audit_only(
                db,
                event_type="processing_job_lease_lost",
                outcome="denied",
                claimed=claimed,
                reason="Worker aborted execution after losing its fenced lease.",
                metadata={
                    "document_id": claimed.document_id,
                    "version_id": claimed.document_version_id,
                    "worker_id": claimed.worker_id,
                    "attempt_count": claimed.attempt_count,
                },
            )
            return JobExecutionResult(
                job_id=claimed.job_id,
                version_id=claimed.document_version_id,
                outcome="lease_lost",
                attempt_count=claimed.attempt_count,
                error_code=error_code,
                error_message=clean_err,
            )

        try:
            db.rollback()
        except Exception:
            pass

        fail_now = _normalize_utc(now_fn())
        _begin_write_lock_tx(db, release_clean_read_tx=True)
        _apply_bounded_db_timeouts(
            db,
            lock_timeout_ms=runtime.db_lock_timeout_ms,
            statement_timeout_ms=runtime.db_statement_timeout_ms,
        )
        # Canonical lock order: Document -> DocumentVersion -> ProcessingJob
        doc = _lock_doc_row(db, claimed.document_id)
        ver = _lock_version_row(db, claimed.document_version_id)
        job = _lock_job_row(db, claimed.job_id)

        if (
            doc is None
            or ver is None
            or job is None
            or job.status != "running"
            or job.lease_token != claimed.lease_token
            or ver.processing_status != "processing"
        ):
            db.rollback()
            return JobExecutionResult(
                job_id=claimed.job_id,
                version_id=claimed.document_version_id,
                outcome="lease_lost",
                attempt_count=claimed.attempt_count,
                error_code="processing_lease_lost",
                error_message="Processing lease superseded before failure state could be recorded.",
            )

        cur_ver_lease = _extract_proc_lease(ver)
        if cur_ver_lease.get("owner_token") != claimed.lease_token or int(job.lease_epoch) != int(
            cur_ver_lease.get("epoch", -1)
        ):
            db.rollback()
            return JobExecutionResult(
                job_id=claimed.job_id,
                version_id=claimed.document_version_id,
                outcome="lease_lost",
                attempt_count=claimed.attempt_count,
                error_code="processing_lease_lost",
                error_message="Processing version/job lease diverged or was preempted.",
            )

        next_epoch = int(job.lease_epoch) + 1
        should_retry = retryable and (int(job.attempt_count) < int(job.max_attempts))

        job.worker_id = None
        job.lease_token = None
        job.lease_expires_at = None
        job.lease_epoch = next_epoch
        job.last_error = clean_err
        job.last_error_code = error_code

        if should_retry:
            delay_sec = compute_retry_delay_seconds(
                attempt_count=int(job.attempt_count),
                base_delay_seconds=runtime.processing_retry_base_delay_seconds,
                max_delay_seconds=runtime.processing_retry_max_delay_seconds,
                jitter_ratio=runtime.processing_retry_jitter_ratio,
                rng_fn=rng_fn,
            )
            next_avail = fail_now + timedelta(seconds=delay_sec)
            job.status = "queued"
            job.available_at = next_avail

            ver.processing_status = "pending"
            ver.processing_error = None
            _set_proc_lease(
                ver,
                _build_proc_lease(
                    owner_kind="queued",
                    owner_token=None,
                    epoch=next_epoch,
                    now=fail_now,
                    ttl_seconds=None,
                    acquired_at=cur_ver_lease.get("acquired_at"),
                    worker_id=None,
                    job_id=claimed.job_id,
                ),
            )

            record_db_audit(
                db,
                event_type="processing_job_retry_scheduled",
                outcome="failed",
                user_id=claimed.requested_by_user_id,
                organization_id=claimed.organization_id,
                active_matter_id=claimed.matter_id,
                target_resource_type="processing_job",
                target_resource_id=claimed.job_id,
                reason=clean_err,
                metadata={
                    "document_id": claimed.document_id,
                    "version_id": claimed.document_version_id,
                    "attempt_count": claimed.attempt_count,
                    "max_attempts": claimed.max_attempts,
                    "retry_delay_seconds": delay_sec,
                    "error_code": error_code,
                },
            )
            db.commit()
            return JobExecutionResult(
                job_id=claimed.job_id,
                version_id=claimed.document_version_id,
                outcome="requeued",
                attempt_count=claimed.attempt_count,
                next_available_at=next_avail,
                error_code=error_code,
                error_message=clean_err,
            )

        ver.processing_status = "failed"
        ver.processing_error = clean_err
        _set_proc_lease(
            ver,
            _build_proc_lease(
                owner_kind="dead_letter",
                owner_token=None,
                epoch=next_epoch,
                now=fail_now,
                ttl_seconds=None,
                acquired_at=cur_ver_lease.get("acquired_at"),
                worker_id=None,
                job_id=claimed.job_id,
            ),
        )

        job.status = "dead_letter"
        job.dead_lettered_at = fail_now
        record_db_audit(
            db,
            event_type="processing_job_dead_lettered",
            outcome="failed",
            user_id=claimed.requested_by_user_id,
            organization_id=claimed.organization_id,
            active_matter_id=claimed.matter_id,
            target_resource_type="processing_job",
            target_resource_id=claimed.job_id,
            reason=clean_err,
            metadata={
                "document_id": claimed.document_id,
                "version_id": claimed.document_version_id,
                "attempt_count": claimed.attempt_count,
                "max_attempts": claimed.max_attempts,
                "permanent_error": not retryable,
                "error_code": error_code,
            },
        )
        db.commit()
        return JobExecutionResult(
            job_id=claimed.job_id,
            version_id=claimed.document_version_id,
            outcome="dead_letter",
            attempt_count=claimed.attempt_count,
            error_code=error_code,
            error_message=clean_err,
        )


def run_next_processing_job(
    db: Session,
    *,
    storage: ObjectStorageBackend,
    runtime: RuntimeConfig,
    worker_id: str | None = None,
    pdf_extractor_factory: Callable[[], Any] | None = None,
    entity_extractor_factory: Callable[[], Any] | None = None,
    clock: Callable[[], datetime] | None = None,
    rng_fn: Callable[[], float] | None = None,
) -> JobExecutionResult | None:
    """Claim one eligible job (if any) and execute it synchronously within this worker."""
    claimed = claim_next_processing_job(
        db,
        runtime=runtime,
        worker_id=worker_id,
        clock=clock,
    )
    if claimed is None:
        return None
    return execute_claimed_processing_job(
        db,
        claimed,
        storage=storage,
        runtime=runtime,
        pdf_extractor_factory=pdf_extractor_factory,
        entity_extractor_factory=entity_extractor_factory,
        clock=clock,
        rng_fn=rng_fn,
    )


def reap_expired_processing_jobs(
    db: Session,
    *,
    runtime: RuntimeConfig,
    limit: int = 50,
    clock: Callable[[], datetime] | None = None,
    rng_fn: Callable[[], float] | None = None,
) -> ReaperReport:
    """Idempotently reclaim expired running ProcessingJob leases without deleting PDF blobs."""
    now_fn = clock or _utcnow
    now = _normalize_utc(now_fn())
    max_rows = max(1, int(limit))

    stale_candidates = db.execute(
        select(
            ProcessingJob.id,
            ProcessingJob.document_id,
            ProcessingJob.document_version_id,
        )
        .where(
            ProcessingJob.status == "running",
            or_(
                ProcessingJob.lease_expires_at.is_(None),
                ProcessingJob.lease_expires_at <= now,
            ),
        )
        .order_by(
            ProcessingJob.lease_expires_at.asc(),
            ProcessingJob.queued_at.asc(),
            ProcessingJob.id.asc(),
        )
        .limit(max_rows)
    ).all()
    if db.in_transaction():
        db.rollback()

    requeued_ids: list[str] = []
    dead_letter_ids: list[str] = []
    skipped_count = 0

    for cand_job_id, cand_doc_id, cand_ver_id in stale_candidates:
        _begin_write_lock_tx(db, release_clean_read_tx=True)
        _apply_bounded_db_timeouts(
            db,
            lock_timeout_ms=runtime.db_lock_timeout_ms,
            statement_timeout_ms=runtime.db_statement_timeout_ms,
        )

        # Canonical lock order: Document -> DocumentVersion -> ProcessingJob
        doc = _lock_doc_skip(db, cand_doc_id, skip_locked=True)
        ver = _lock_ver_skip(db, cand_ver_id, skip_locked=True)
        job = _lock_job_row(db, cand_job_id, skip_locked=True)

        if doc is None or ver is None or job is None:
            db.rollback()
            skipped_count += 1
            continue

        if job.status != "running":
            db.rollback()
            skipped_count += 1
            continue

        if job.lease_expires_at is not None and _normalize_utc(job.lease_expires_at) > now:
            # Renewed before reaper acquired locks
            db.rollback()
            skipped_count += 1
            continue

        cur_ver_lease = _extract_proc_lease(ver)
        prev_worker = job.worker_id
        prev_token = job.lease_token
        prev_epoch = int(job.lease_epoch or 0)
        next_epoch = max(prev_epoch, int(cur_ver_lease.get("epoch", 0))) + 1
        ver_lease_matches_job = (
            ver.processing_status == "processing"
            and cur_ver_lease.get("owner_kind") == "processing"
            and prev_token is not None
            and cur_ver_lease.get("owner_token") == prev_token
            and int(cur_ver_lease.get("epoch", -1)) == prev_epoch
            and cur_ver_lease.get("job_id") in (None, job.id)
        )

        if ver.processing_status == "completed":
            # Defensive healing if version completed cleanly without job row update
            job.status = "completed"
            job.completed_at = ver.processed_at or now
            job.lease_token = None
            job.lease_expires_at = None
            job.lease_epoch = next_epoch
            db.commit()
            skipped_count += 1
            continue

        if int(job.attempt_count) < int(job.max_attempts):
            err_msg = "Worker processing lease expired and was reclaimed for retry."
            delay_sec = compute_retry_delay_seconds(
                attempt_count=max(1, int(job.attempt_count)),
                base_delay_seconds=runtime.processing_retry_base_delay_seconds,
                max_delay_seconds=runtime.processing_retry_max_delay_seconds,
                jitter_ratio=runtime.processing_retry_jitter_ratio,
                rng_fn=rng_fn,
            )
            next_avail = now + timedelta(seconds=delay_sec)

            job.status = "queued"
            job.available_at = next_avail
            job.worker_id = None
            job.lease_token = None
            job.lease_expires_at = None
            job.lease_epoch = next_epoch
            job.last_error = err_msg
            job.last_error_code = "lease_expired"

            if ver_lease_matches_job:
                ver.processing_status = "pending"
                ver.processing_error = None
                _set_proc_lease(
                    ver,
                    _build_proc_lease(
                        owner_kind="queued",
                        owner_token=None,
                        epoch=next_epoch,
                        now=now,
                        ttl_seconds=None,
                        acquired_at=cur_ver_lease.get("acquired_at"),
                        worker_id=None,
                        job_id=job.id,
                    ),
                )

            record_db_audit(
                db,
                event_type="processing_job_lease_reclaimed",
                outcome="allowed",
                user_id=job.requested_by_user_id,
                organization_id=job.organization_id,
                active_matter_id=job.matter_id,
                target_resource_type="processing_job",
                target_resource_id=job.id,
                reason=err_msg,
                metadata={
                    "document_id": job.document_id,
                    "version_id": job.document_version_id,
                    "previous_worker_id": prev_worker,
                    "attempt_count": int(job.attempt_count),
                    "retry_delay_seconds": delay_sec,
                    "new_lease_epoch": next_epoch,
                },
            )
            db.commit()
            requeued_ids.append(job.id)
        else:
            err_msg = "Worker processing lease expired after reaching maximum attempts."
            job.status = "dead_letter"
            job.dead_lettered_at = now
            job.worker_id = None
            job.lease_token = None
            job.lease_expires_at = None
            job.lease_epoch = next_epoch
            job.last_error = err_msg
            job.last_error_code = "lease_expired_max_attempts"

            if ver_lease_matches_job:
                ver.processing_status = "failed"
                ver.processing_error = err_msg
                _set_proc_lease(
                    ver,
                    _build_proc_lease(
                        owner_kind="dead_letter",
                        owner_token=None,
                        epoch=next_epoch,
                        now=now,
                        ttl_seconds=None,
                        acquired_at=cur_ver_lease.get("acquired_at"),
                        worker_id=None,
                        job_id=job.id,
                    ),
                )

            record_db_audit(
                db,
                event_type="processing_job_dead_lettered",
                outcome="failed",
                user_id=job.requested_by_user_id,
                organization_id=job.organization_id,
                active_matter_id=job.matter_id,
                target_resource_type="processing_job",
                target_resource_id=job.id,
                reason=err_msg,
                metadata={
                    "document_id": job.document_id,
                    "version_id": job.document_version_id,
                    "previous_worker_id": prev_worker,
                    "attempt_count": int(job.attempt_count),
                    "max_attempts": int(job.max_attempts),
                    "new_lease_epoch": next_epoch,
                },
            )
            db.commit()
            dead_letter_ids.append(job.id)

    return ReaperReport(
        scanned_count=len(stale_candidates),
        requeued_count=len(requeued_ids),
        dead_lettered_count=len(dead_letter_ids),
        skipped_count=skipped_count,
        requeued_job_ids=tuple(requeued_ids),
        dead_lettered_job_ids=tuple(dead_letter_ids),
    )
