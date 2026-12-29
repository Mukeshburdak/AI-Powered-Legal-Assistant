"""Standalone CLI entrypoint for the Vaidh durable background processing worker."""

from __future__ import annotations

import argparse
from dataclasses import replace
import logging
import sys

from sqlalchemy.orm import sessionmaker

from vaidh.config.runtime import RuntimeConfig
from vaidh.db.session import create_db_engine
from vaidh.storage.factory import create_storage_backend
from vaidh.worker.runner import ProcessingWorker


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m vaidh.worker",
        description="Run the Vaidh durable PostgreSQL document processing worker.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single reaper pass and claim/execute at most one ready job, then exit.",
    )
    parser.add_argument(
        "--worker-id",
        type=str,
        default=None,
        help="Explicit worker identifier for lease ownership and structured logs.",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=None,
        help="Idle polling interval in seconds.",
    )
    parser.add_argument(
        "--reaper-interval",
        type=float,
        default=None,
        help="Expired lease reaper interval in seconds.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    args = build_arg_parser().parse_args(argv)
    runtime = RuntimeConfig.from_env()
    updates: dict[str, object] = {}
    if args.worker_id:
        updates["worker_id"] = args.worker_id.strip()
    if args.poll_interval is not None and args.poll_interval > 0:
        updates["worker_poll_interval_seconds"] = float(args.poll_interval)
    if args.reaper_interval is not None and args.reaper_interval > 0:
        updates["worker_reaper_interval_seconds"] = float(args.reaper_interval)
    if updates:
        runtime = replace(runtime, **updates)

    engine = create_db_engine(
        runtime.database_url,
        pool_size=runtime.db_pool_size,
        max_overflow=runtime.db_max_overflow,
        pool_timeout=runtime.db_pool_timeout_seconds,
    )
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    storage = create_storage_backend(runtime)
    worker = ProcessingWorker(
        session_factory=session_factory,
        storage=storage,
        runtime=runtime,
        worker_id=runtime.worker_id,
    )
    try:
        if args.once:
            worker.run_once()
        else:
            worker.run_forever()
        return 0
    finally:
        engine.dispose()


if __name__ == "__main__":
    sys.exit(main())
