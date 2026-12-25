"""Run the Task 1 Document Processing Pipeline and print summary metrics."""

from __future__ import annotations

import json
import pathlib
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vaidh.config import get_settings
from vaidh.ingestion import Task1Pipeline


def main() -> int:
    settings = get_settings(PROJECT_ROOT)
    pipeline = Task1Pipeline(settings=settings)
    report = pipeline.run(chunk_corpus=True)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not report["failed_processing_cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
