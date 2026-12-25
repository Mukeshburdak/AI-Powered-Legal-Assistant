"""12-class Macro-F1 and per-class Precision/Recall/F1 metrics for Task 4 meeting roles."""

from __future__ import annotations

import json
import pathlib
from typing import Any


def load_label_schema(schema_path: pathlib.Path | str) -> tuple[list[str], dict[str, int], dict[int, str]]:
    """Load fixed 12-label schema order from data/meetings/label_schema.json."""
    raw = json.loads(pathlib.Path(schema_path).read_text(encoding="utf-8"))
    labels_sorted = sorted(raw["labels"], key=lambda x: int(x["id"]))
    id_to_name = {int(item["id"]): item["name"] for item in labels_sorted}
    name_to_id = {item["name"]: int(item["id"]) for item in labels_sorted}
    ordered_names = [id_to_name[i] for i in range(len(labels_sorted))]
    return ordered_names, name_to_id, id_to_name


def compute_meeting_role_metrics(
    y_true: list[int],
    y_pred: list[int],
    label_names: list[str],
) -> dict[str, Any]:
    """Compute unweighted 12-class Macro-F1 and per-class P/R/F1/support (0.0 for undefined)."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: y_true={len(y_true)}, y_pred={len(y_pred)}")

    num_classes = len(label_names)
    per_class: list[dict[str, Any]] = []
    f1_sum = 0.0
    correct_total = sum(1 for t, p in zip(y_true, y_pred) if t == p)

    for class_id, class_name in enumerate(label_names):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == class_id and p == class_id)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != class_id and p == class_id)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == class_id and p != class_id)
        support = tp + fn
        pred_count = tp + fp

        precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        f1_sum += f1

        per_class.append(
            {
                "label_id": class_id,
                "label_name": class_name,
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "f1": round(f1, 6),
                "support": support,
                "predicted_count": pred_count,
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )

    macro_f1 = f1_sum / num_classes if num_classes else 0.0
    accuracy = correct_total / len(y_true) if y_true else 0.0

    return {
        "total_spans": len(y_true),
        "accuracy": round(accuracy, 6),
        "macro_f1": round(macro_f1, 6),
        "per_class": per_class,
    }
