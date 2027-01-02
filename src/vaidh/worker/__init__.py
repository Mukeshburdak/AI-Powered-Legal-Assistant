"""Vaidh background worker package for durable PostgreSQL-backed document processing."""

from __future__ import annotations

from typing import Any

__all__ = [
    "ClaimedProcessingJob",
    "JobAlreadyCompletedError",
    "JobConflictError",
    "JobExecutionResult",
    "JobParentScopeError",
    "JobResourceNotFoundError",
    "JobValidationError",
    "ProcessingWorker",
    "QueueError",
    "ReaperReport",
    "claim_next_processing_job",
    "classify_processing_error",
    "compute_retry_delay_seconds",
    "enqueue_processing_job",
    "execute_claimed_processing_job",
    "reap_expired_processing_jobs",
    "run_next_processing_job",
]


def __getattr__(name: str) -> Any:
    if name in {
        "ClaimedProcessingJob",
        "JobAlreadyCompletedError",
        "JobConflictError",
        "JobExecutionResult",
        "JobParentScopeError",
        "JobResourceNotFoundError",
        "JobValidationError",
        "QueueError",
        "ReaperReport",
        "claim_next_processing_job",
        "classify_processing_error",
        "compute_retry_delay_seconds",
        "enqueue_processing_job",
        "execute_claimed_processing_job",
        "reap_expired_processing_jobs",
        "run_next_processing_job",
    }:
        from vaidh.worker import queue_service

        return getattr(queue_service, name)
    if name == "ProcessingWorker":
        from vaidh.worker.runner import ProcessingWorker

        return ProcessingWorker
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
