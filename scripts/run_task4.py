"""Run Task 4: Client A Comparison, C01-C09 Claim Checks, Meeting Classifier, and Minutes."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import psutil

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vaidh.config import get_settings, setup_logging
from vaidh.meetings import (
    MeetingTrainConfig,
    generate_client_a_minutes,
    save_client_a_minutes,
    train_and_evaluate_meeting_classifier,
)
from vaidh.verification import (
    compare_client_a_documents,
    evaluate_claim_checks,
    save_client_comparison_artifacts,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Task 4 pipeline.")
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Reuse existing meeting classifier metrics/checkpoints instead of retraining.",
    )
    args = parser.parse_args()

    settings = get_settings(PROJECT_ROOT)
    settings.paths.ensure_workspace_dirs()
    setup_logging(settings)

    t0 = time.perf_counter()
    proc = psutil.Process()

    # 1. Client A dynamic document comparison
    comparison = compare_client_a_documents(settings)
    cmp_paths = save_client_comparison_artifacts(comparison, settings.paths.workspace_eval_dir)

    # 2. Claim verification C01-C09
    claim_eval = evaluate_claim_checks(settings)

    # 3. Contextual 12-role meeting classifier (Initial vs Fine-Tuned)
    metrics_path = settings.paths.workspace_eval_dir / "task4_meeting_metrics.json"
    if args.skip_training and metrics_path.exists():
        meeting_eval = json.loads(metrics_path.read_text(encoding="utf-8"))
    else:
        meeting_eval = train_and_evaluate_meeting_classifier(settings, config=MeetingTrainConfig())

    # 4. Generate Client A structured meeting minutes
    minutes = generate_client_a_minutes(settings, matter_id="matter-a")
    minutes_paths = save_client_a_minutes(minutes, settings.paths.workspace_eval_dir)

    total_sec = round(time.perf_counter() - t0, 3)
    rss_mib = round(proc.memory_info().rss / (1024 ** 2), 2)

    report = {
        "client_comparison": {
            "sources_inspected": comparison["sources_inspected"],
            "petition_vs_response_v1_summary": [
                {
                    "field": r["field"],
                    "petition_value": r["petition"]["value"],
                    "response_v1_value": r["response"]["value"],
                    "status": r["comparison_status"],
                }
                for r in comparison["petition_vs_response_v1"]
            ],
            "response_v1_vs_v2_date_change": next(
                d for d in comparison["response_v1_vs_v2_diff"] if d["field"] == "payment_date"
            ),
            "artifacts": {k: str(v) for k, v in cmp_paths.items()},
        },
        "claim_verification": {
            "metrics": claim_eval["metrics"],
            "verdicts": [
                {
                    "claim_id": p["claim_id"],
                    "verdict": p["verdict"],
                    "expected_verdict": p["expected_verdict"],
                    "correct": p["correct"],
                    "evidence_from_correct_matter": p["evidence_from_correct_matter"],
                }
                for p in claim_eval["predictions"]
            ],
            "predictions_path": str(claim_eval["preds_path"]),
            "metrics_path": str(claim_eval["metrics_path"]),
            "security_audit_log_path": str(claim_eval["security_audit_log_path"]),
        },
        "meeting_classification": {
            "backbone": meeting_eval["config"]["backbone_model"],
            "splits": meeting_eval["splits"],
            "best_epoch_selected_on_dev": meeting_eval["training_logs"]["best_epoch_selected_on_dev"],
            "best_dev_macro_f1": meeting_eval["training_logs"]["best_dev_macro_f1"],
            "train_duration_sec": meeting_eval["training_logs"]["train_duration_sec"],
            "initial_public_eval_macro_f1": meeting_eval["public_eval_comparison"]["initial_model"]["macro_f1"],
            "initial_public_eval_accuracy": meeting_eval["public_eval_comparison"]["initial_model"]["accuracy"],
            "finetuned_public_eval_macro_f1": meeting_eval["public_eval_comparison"]["finetuned_model"]["macro_f1"],
            "finetuned_public_eval_accuracy": meeting_eval["public_eval_comparison"]["finetuned_model"]["accuracy"],
            "macro_f1_delta": meeting_eval["public_eval_comparison"]["macro_f1_delta"],
            "metrics_path": str(metrics_path),
            "predictions_path": meeting_eval["predictions_path"],
        },
        "client_a_minutes": {
            "meeting_id": minutes["meeting_id"],
            "total_spans_classified": minutes["total_spans_classified"],
            "decisions_count": len(minutes["minutes"]["decisions"]),
            "proposals_count": len(minutes["minutes"]["proposals_and_tentative_suggestions"]),
            "action_items_count": len(minutes["minutes"]["action_items"]),
            "unassigned_actions_count": sum(
                1 for a in minutes["minutes"]["action_items"] if a["assignee"] == "Not stated"
            ),
            "missing_deadlines_count": sum(
                1 for a in minutes["minutes"]["action_items"] if a["deadline"] == "Not stated"
            ),
            "artifacts": {k: str(v) for k, v in minutes_paths.items()},
        },
        "total_runtime_sec": total_sec,
        "process_rss_mib": rss_mib,
    }
    report_path = settings.paths.workspace_eval_dir / "task4_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
