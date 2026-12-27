"""Evaluation metrics, resource measurement, and structured logging (lazy exports)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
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

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "EditCounts": ("vaidh.evaluation.ocr_metrics", "EditCounts"),
    "OCRDocumentEvaluation": ("vaidh.evaluation.ocr_metrics", "OCRDocumentEvaluation"),
    "check_critical_tokens": ("vaidh.evaluation.ocr_metrics", "check_critical_tokens"),
    "compute_cer": ("vaidh.evaluation.ocr_metrics", "compute_cer"),
    "compute_edit_counts": ("vaidh.evaluation.ocr_metrics", "compute_edit_counts"),
    "compute_meeting_role_metrics": ("vaidh.evaluation.meeting_metrics", "compute_meeting_role_metrics"),
    "evaluate_ocr_predictions": ("vaidh.evaluation.ocr_metrics", "evaluate_ocr_predictions"),
    "evaluate_retrieval_method": ("vaidh.evaluation.retrieval_metrics", "evaluate_retrieval_method"),
    "is_passage_match": ("vaidh.evaluation.retrieval_metrics", "is_passage_match"),
    "load_jsonl": ("vaidh.evaluation.retrieval_metrics", "load_jsonl"),
    "load_label_schema": ("vaidh.evaluation.meeting_metrics", "load_label_schema"),
    "load_ocr_ground_truth": ("vaidh.evaluation.ocr_metrics", "load_ocr_ground_truth"),
    "normalize_for_cer": ("vaidh.evaluation.ocr_metrics", "normalize_for_cer"),
    "score_query_document_level": ("vaidh.evaluation.retrieval_metrics", "score_query_document_level"),
    "score_query_passage_level": ("vaidh.evaluation.retrieval_metrics", "score_query_passage_level"),
}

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


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
