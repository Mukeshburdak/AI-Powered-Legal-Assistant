"""Run Task 3: Relevance Dataset Validation, Ablation, Reranker Training, and Evaluation."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vaidh.config import get_settings, setup_logging
from vaidh.reranker import (
    build_reranker_dataset,
    run_task3_pipeline,
    save_reranker_dataset_artifacts,
    validate_reranker_dataset,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Task 3 Reranker Dataset, Ablation, Training, and Evaluation")
    parser.add_argument(
        "--dataset-only",
        action="store_true",
        help="Only build and validate the Task 3 checked relevance dataset and manifests.",
    )
    args = parser.parse_args()

    settings = get_settings(PROJECT_ROOT)
    settings.paths.ensure_workspace_dirs()
    setup_logging(settings)

    if args.dataset_only:
        rows = build_reranker_dataset(settings)
        summary = validate_reranker_dataset(rows, settings)
        paths = save_reranker_dataset_artifacts(rows, summary, settings)
        print(json.dumps({"validation": summary, "artifacts": {k: str(v) for k, v in paths.items()}}, indent=2))
        return 0

    report = run_task3_pipeline(settings)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
