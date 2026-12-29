"""Standalone worker loop lifecycle, reaper scheduling, and graceful signal shutdown."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
import logging
import os
import signal
import threading
from typing import Any
import uuid

from sqlalchemy.orm import Session

from vaidh.api.document_service import _normalize_utc, _utcnow
from vaidh.config.runtime import RuntimeConfig
from vaidh.storage.base import ObjectStorageBackend
from vaidh.worker.queue_service import (
    JobExecutionResult,
    reap_expired_processing_jobs,
    run_next_processing_job,
)

logger = logging.getLogger("vaidh.worker.runner")


class ProcessingWorker:
    """Graceful single-process worker loop for durable document processing jobs."""

    def __init__(
        self,
        *,
        session_factory: Callable[[], Session],
        storage: ObjectStorageBackend,
        runtime: RuntimeConfig,
        worker_id: str | None = None,
        pdf_extractor_factory: Callable[[], Any] | None = None,
        entity_extractor_factory: Callable[[], Any] | None = None,
        clock: Callable[[], datetime] | None = None,
        rng_fn: Callable[[], float] | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._storage = storage
        self._runtime = runtime
        self._worker_id = (worker_id or runtime.worker_id).strip() or f"worker-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self._pdf_extractor_factory = pdf_extractor_factory
        self._entity_extractor_factory = entity_extractor_factory
        self._clock = clock or _utcnow
        self._rng_fn = rng_fn
        self._stop_event = threading.Event()
        self._last_reap_at: datetime | None = None
        self._signals_installed = False

    @property
    def worker_id(self) -> str:
        return self._worker_id

    @property
    def shutdown_requested(self) -> bool:
        return self._stop_event.is_set()

    def request_shutdown(self, *_args: Any) -> None:
        """Signal the worker loop to exit cleanly after any in-flight job finishes."""
        logger.info("Worker shutdown requested (worker_id=%s)", self._worker_id)
        self._stop_event.set()

    def install_signal_handlers(self) -> dict[int, Any]:
        """Install SIGINT/SIGTERM handlers on the main thread, returning previous handlers."""
        if threading.current_thread() is not threading.main_thread():
            return {}
        previous: dict[int, Any] = {}
        for sig_name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is None:
                continue
            try:
                previous[int(sig)] = signal.getsignal(sig)
                signal.signal(sig, self.request_shutdown)
            except (ValueError, OSError):
                pass
        self._signals_installed = True
        return previous

    @staticmethod
    def restore_signal_handlers(previous: dict[int, Any]) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        for sig_num, handler in previous.items():
            try:
                signal.signal(sig_num, handler)
            except (ValueError, OSError):
                pass

    def _maybe_reap(self) -> None:
        now = _normalize_utc(self._clock())
        reap_interval = max(1.0, float(self._runtime.worker_reaper_interval_seconds))
        if self._last_reap_at is not None and (now - self._last_reap_at).total_seconds() < reap_interval:
            return
        self._last_reap_at = now
        with self._session_factory() as db:
            report = reap_expired_processing_jobs(
                db,
                runtime=self._runtime,
                clock=self._clock,
                rng_fn=self._rng_fn,
            )
        if report.requeued_count or report.dead_lettered_count:
            logger.info(
                "Reaped expired processing jobs (worker_id=%s scanned=%d requeued=%d dead_lettered=%d)",
                self._worker_id,
                report.scanned_count,
                report.requeued_count,
                report.dead_lettered_count,
            )

    def run_once(self) -> JobExecutionResult | None:
        """Run one reaper check (when due) and execute at most one ready job."""
        self._maybe_reap()
        if self._stop_event.is_set():
            return None
        with self._session_factory() as db:
            result = run_next_processing_job(
                db,
                storage=self._storage,
                runtime=self._runtime,
                worker_id=self._worker_id,
                pdf_extractor_factory=self._pdf_extractor_factory,
                entity_extractor_factory=self._entity_extractor_factory,
                clock=self._clock,
                rng_fn=self._rng_fn,
            )
        if result is not None:
            logger.info(
                "Worker job cycle finished (worker_id=%s job_id=%s outcome=%s attempt=%d)",
                self._worker_id,
                result.job_id,
                result.outcome,
                result.attempt_count,
            )
        return result

    def run_forever(
        self,
        *,
        max_iterations: int | None = None,
        handle_signals: bool = True,
    ) -> int:
        """Poll queue continuously until shutdown or max_iterations, finishing active job safely."""
        prev_handlers = self.install_signal_handlers() if handle_signals else {}
        executed_count = 0
        iterations = 0
        poll_interval = max(0.05, float(self._runtime.worker_poll_interval_seconds))
        try:
            while not self._stop_event.is_set():
                if max_iterations is not None and iterations >= max_iterations:
                    break
                iterations += 1
                try:
                    result = self.run_once()
                except Exception as exc:
                    logger.error(
                        "Worker loop error (worker_id=%s error_type=%s)",
                        self._worker_id,
                        type(exc).__name__,
                    )
                    if self._stop_event.wait(poll_interval):
                        break
                    continue
                if result is not None:
                    executed_count += 1
                    continue
                if self._stop_event.wait(poll_interval):
                    break
        finally:
            if handle_signals:
                self.restore_signal_handlers(prev_handlers)
        return executed_count
