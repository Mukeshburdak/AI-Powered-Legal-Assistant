"""Evaluation metrics, resource measurement, and structured logging."""

from vaidh.evaluation.meeting_metrics import compute_meeting_role_metrics, load_label_schema
from vaidh.evaluation.ocr_metrics import (
    EditCounts,
    OCRDocumentEvaluation,
    check_critical_tokens,
    compute_cer,
    compute_edit_counts,
    evaluate_ocr_predictions,
    load_ocr_ground_truth,
    normalize_for_cer,
)
from vaidh.evaluation.retrieval_metrics import (
    evaluate_retrieval_method,
    is_passage_match,
    load_jsonl,
    score_query_document_level,
    score_query_passage_level,
)

__all__ = [
    "EditCounts",
    "OCRDocumentEvaluation",
    "check_critical_tokens",
    "compute_cer",
    "compute_edit_counts",
    "compute_meeting_role_metrics",
    "evaluate_ocr_predictions",
    "evaluate_retrieval_method",
    "is_passage_match",
    "load_jsonl",
    "load_label_schema",
    "load_ocr_ground_truth",
    "normalize_for_cer",
    "score_query_document_level",
    "score_query_passage_level",
]
