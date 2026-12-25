"""OCR Character Error Rate (CER) evaluation against controlled reference ground truth."""

from __future__ import annotations

import json
import pathlib
import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class EditCounts:
    """Minimum edit-operation breakdown from Levenshtein alignment."""

    substitutions: int
    deletions: int
    insertions: int
    reference_length: int
    predicted_length: int

    @property
    def total_edits(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def cer(self) -> float:
        if self.reference_length == 0:
            return 0.0 if self.predicted_length == 0 else 1.0
        return self.total_edits / self.reference_length


@dataclass(frozen=True)
class OCRDocumentEvaluation:
    """Evaluation output for a single OCR document."""

    document_id: str
    language: str
    source_file: str
    page: int
    raw_cer: float
    raw_edits: dict[str, int]
    normalized_cer: float
    normalized_edits: dict[str, int]
    normalization_rule: str
    critical_token_checks: dict[str, bool]
    reference_text: str
    predicted_text: str


def normalize_for_cer(text: str, mode: str = "whitespace_normalized") -> str:
    """Apply documented Unicode and whitespace normalization without dropping meaning.

    Modes:
    - 'raw': NFC normalization only (preserves exact newlines/spaces).
    - 'whitespace_normalized': NFC + collapses whitespace runs to single spaces and strips edges.
    """
    nfc = unicodedata.normalize("NFC", text)
    if mode == "raw":
        return nfc
    if mode == "whitespace_normalized":
        return re.sub(r"\s+", " ", nfc).strip()
    raise ValueError(f"Unsupported normalization mode: {mode}")


def compute_edit_counts(reference: str, hypothesis: str) -> EditCounts:
    """Compute minimum (substitutions, deletions, insertions) via O(N*M) DP with O(M) rows."""
    n = len(reference)
    m = len(hypothesis)
    if n == 0:
        return EditCounts(substitutions=0, deletions=0, insertions=m, reference_length=0, predicted_length=m)
    if m == 0:
        return EditCounts(substitutions=0, deletions=n, insertions=0, reference_length=n, predicted_length=0)

    # Each cell stores (total_cost, subs, dels, ins)
    prev: list[tuple[int, int, int, int]] = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        rc = reference[i - 1]
        curr: list[tuple[int, int, int, int]] = [(i, 0, i, 0)]
        for j in range(1, m + 1):
            hc = hypothesis[j - 1]
            if rc == hc:
                curr.append(prev[j - 1])
            else:
                sub_cost = prev[j - 1][0] + 1
                del_cost = prev[j][0] + 1
                ins_cost = curr[j - 1][0] + 1
                if sub_cost <= del_cost and sub_cost <= ins_cost:
                    curr.append((sub_cost, prev[j - 1][1] + 1, prev[j - 1][2], prev[j - 1][3]))
                elif del_cost <= ins_cost:
                    curr.append((del_cost, prev[j][1], prev[j][2] + 1, prev[j][3]))
                else:
                    curr.append((ins_cost, curr[j - 1][1], curr[j - 1][2], curr[j - 1][3] + 1))
        prev = curr

    _, subs, dels, ins = prev[m]
    return EditCounts(
        substitutions=subs,
        deletions=dels,
        insertions=ins,
        reference_length=n,
        predicted_length=m,
    )


def compute_cer(reference: str, hypothesis: str, normalization: str = "whitespace_normalized") -> tuple[float, EditCounts]:
    """Compute Character Error Rate under the specified documented normalization rule."""
    ref_norm = normalize_for_cer(reference, mode=normalization)
    hyp_norm = normalize_for_cer(hypothesis, mode=normalization)
    counts = compute_edit_counts(ref_norm, hyp_norm)
    return counts.cer, counts


def check_critical_tokens(reference: str, hypothesis: str, language: str) -> dict[str, bool]:
    """Verify preservation of negation words, invoice IDs, and numeric amounts."""
    checks: dict[str, bool] = {}
    ref_nfc = unicodedata.normalize("NFC", reference)
    hyp_nfc = unicodedata.normalize("NFC", hypothesis)

    if "OCR-2026-004" in ref_nfc:
        checks["invoice_ref_OCR-2026-004"] = "OCR-2026-004" in hyp_nfc

    # Numeric amounts present in reference
    for num in ("80,000", "480,000", "4,80,000"):
        if num in ref_nfc:
            checks[f"amount_{num}"] = num in hyp_nfc

    if language == "en":
        if re.search(r"\bnot\b", ref_nfc, flags=re.IGNORECASE):
            checks["negation_not"] = bool(re.search(r"\bnot\b", hyp_nfc, flags=re.IGNORECASE))
    elif language == "hi":
        if "नहीं" in ref_nfc:
            checks["negation_nahin"] = "नहीं" in hyp_nfc

    return checks


def load_ocr_ground_truth(ground_truth_path: pathlib.Path) -> list[dict[str, Any]]:
    """Load controlled OCR ground truth rows from JSONL."""
    if not ground_truth_path.exists():
        raise FileNotFoundError(f"OCR ground truth file not found: {ground_truth_path}")
    rows: list[dict[str, Any]] = []
    with ground_truth_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def evaluate_ocr_predictions(
    predictions_by_doc_id: dict[str, str],
    ground_truth_path: pathlib.Path,
    output_json_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Evaluate predicted OCR texts against controlled ground truth and optionally save JSON."""
    references = load_ocr_ground_truth(ground_truth_path)
    doc_results: list[OCRDocumentEvaluation] = []

    total_raw_edits = 0
    total_raw_chars = 0
    total_norm_edits = 0
    total_norm_chars = 0

    for ref in references:
        doc_id = ref["document_id"]
        if doc_id not in predictions_by_doc_id:
            raise KeyError(f"Missing OCR prediction for ground-truth document_id '{doc_id}'")

        predicted_text = predictions_by_doc_id[doc_id]
        reference_text = ref["reference_text"]
        language = ref["language"]

        raw_cer, raw_counts = compute_cer(reference_text, predicted_text, normalization="raw")
        norm_cer, norm_counts = compute_cer(reference_text, predicted_text, normalization="whitespace_normalized")

        total_raw_edits += raw_counts.total_edits
        total_raw_chars += raw_counts.reference_length
        total_norm_edits += norm_counts.total_edits
        total_norm_chars += norm_counts.reference_length

        doc_results.append(
            OCRDocumentEvaluation(
                document_id=doc_id,
                language=language,
                source_file=ref["path"],
                page=int(ref["page"]),
                raw_cer=round(raw_cer, 6),
                raw_edits={
                    "substitutions": raw_counts.substitutions,
                    "deletions": raw_counts.deletions,
                    "insertions": raw_counts.insertions,
                    "total_edits": raw_counts.total_edits,
                    "reference_chars": raw_counts.reference_length,
                    "predicted_chars": raw_counts.predicted_length,
                },
                normalized_cer=round(norm_cer, 6),
                normalized_edits={
                    "substitutions": norm_counts.substitutions,
                    "deletions": norm_counts.deletions,
                    "insertions": norm_counts.insertions,
                    "total_edits": norm_counts.total_edits,
                    "reference_chars": norm_counts.reference_length,
                    "predicted_chars": norm_counts.predicted_length,
                },
                normalization_rule="Unicode NFC + collapse whitespace runs to single space, preserving all Hindi chars, negations, and numbers",
                critical_token_checks=check_critical_tokens(reference_text, predicted_text, language),
                reference_text=reference_text,
                predicted_text=predicted_text,
            )
        )

    macro_raw_cer = sum(r.raw_cer for r in doc_results) / len(doc_results) if doc_results else 0.0
    macro_norm_cer = sum(r.normalized_cer for r in doc_results) / len(doc_results) if doc_results else 0.0
    micro_raw_cer = (total_raw_edits / total_raw_chars) if total_raw_chars else 0.0
    micro_norm_cer = (total_norm_edits / total_norm_chars) if total_norm_chars else 0.0

    report: dict[str, Any] = {
        "sample_size": len(doc_results),
        "aggregate": {
            "micro_raw_cer": round(micro_raw_cer, 6),
            "macro_raw_cer": round(macro_raw_cer, 6),
            "micro_normalized_cer": round(micro_norm_cer, 6),
            "macro_normalized_cer": round(macro_norm_cer, 6),
            "total_raw_edits": total_raw_edits,
            "total_raw_reference_chars": total_raw_chars,
            "total_normalized_edits": total_norm_edits,
            "total_normalized_reference_chars": total_norm_chars,
        },
        "documents": [asdict(item) for item in doc_results],
    }

    if output_json_path is not None:
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        output_json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return report
