"""Dynamic Client A document comparison (petition vs response v1/v2) without reference hardcoding."""

from __future__ import annotations

import json
import pathlib
import re
from dataclasses import asdict, dataclass
from typing import Any

from vaidh.config.settings import VaidhSettings
from vaidh.security.isolation import ClientIsolationError, ClientScopeGuard

SENTENCE_RE = re.compile(r"[^.?!]+[.?!]")
INR_AMOUNT_RE = re.compile(r"(?i)INR\s*([\d,]+)")
DATE_RE = re.compile(
    r"\b(\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4})\b"
)

MONTH_TO_NUM = {
    "january": "01", "february": "02", "march": "03", "april": "04",
    "may": "05", "june": "06", "july": "07", "august": "08",
    "september": "09", "october": "10", "november": "11", "december": "12",
}


@dataclass(frozen=True)
class ExtractedFieldEvidence:
    """Single dynamically extracted payment field linked to exact source span."""

    value: Any
    value_status: str  # "explicit_assertion", "missing", "zero"
    attributed_to: str  # "petitioner" or "respondent"
    court_finding_established: bool
    document_id: str
    version_id: str
    filename: str
    source_file: str
    page: int
    offset_start: int
    offset_end: int
    exact_text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _to_iso_date(date_str: str) -> str:
    parts = date_str.strip().split()
    if len(parts) == 3:
        day = int(parts[0])
        month = MONTH_TO_NUM.get(parts[1].lower())
        year = parts[2]
        if month:
            return f"{year}-{month}-{day:02d}"
    return date_str


def _find_sentence_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    for match in SENTENCE_RE.finditer(text):
        raw = match.group(0)
        # Trim leading whitespace while keeping exact start/end offsets in text
        lead_ws = len(raw) - len(raw.lstrip())
        trail_ws = len(raw) - len(raw.rstrip())
        s0 = match.start() + lead_ws
        s1 = match.end() - trail_ws
        if s1 > s0:
            spans.append((s0, s1, text[s0:s1]))
    return spans


def extract_payment_fields_from_text(
    text: str,
    document_id: str,
    version_id: str,
    filename: str,
    source_file: str,
    attributed_to: str,
    page: int = 1,
) -> dict[str, ExtractedFieldEvidence]:
    """Dynamically parse payment_status, amount_paid, and payment_date from document text."""
    spans = _find_sentence_spans(text)

    status_ev: ExtractedFieldEvidence | None = None
    amount_ev: ExtractedFieldEvidence | None = None
    date_ev: ExtractedFieldEvidence | None = None

    for s0, s1, sent in spans:
        flat = re.sub(r"\s+", " ", sent).strip()
        low = flat.lower()

        # 1. Payment status
        if status_ev is None:
            if "received only" in low or "remains unpaid" in low or "partially paid" in low:
                status_ev = ExtractedFieldEvidence(
                    value="partial_payment_asserted",
                    value_status="explicit_assertion",
                    attributed_to=attributed_to,
                    court_finding_established=False,
                    document_id=document_id,
                    version_id=version_id,
                    filename=filename,
                    source_file=source_file,
                    page=page,
                    offset_start=s0,
                    offset_end=s1,
                    exact_text=sent,
                )
            elif "payment was completed in full" in low or "fully paid" in low or "paid in full" in low:
                status_ev = ExtractedFieldEvidence(
                    value="full_payment_asserted",
                    value_status="explicit_assertion",
                    attributed_to=attributed_to,
                    court_finding_established=False,
                    document_id=document_id,
                    version_id=version_id,
                    filename=filename,
                    source_file=source_file,
                    page=page,
                    offset_start=s0,
                    offset_end=s1,
                    exact_text=sent,
                )

        # 2. Amount paid/received (distinguish payment received/paid from invoice total & unpaid balance)
        if amount_ev is None:
            is_payment_stmt = bool(
                re.search(r"\b(?:received\s+only|was\s+paid|paid\s+on)\b", low)
                and "does not state" not in low
                and "invoice" not in low
            )
            if is_payment_stmt:
                amt_match = INR_AMOUNT_RE.search(flat)
                if amt_match:
                    amt_val = int(amt_match.group(1).replace(",", ""))
                    amount_ev = ExtractedFieldEvidence(
                        value=amt_val,
                        value_status="zero" if amt_val == 0 else "explicit_assertion",
                        attributed_to=attributed_to,
                        court_finding_established=False,
                        document_id=document_id,
                        version_id=version_id,
                        filename=filename,
                        source_file=source_file,
                        page=page,
                        offset_start=s0,
                        offset_end=s1,
                        exact_text=sent,
                    )

        # 3. Payment date (explicitly distinguish "does not state the date" from invoice/due/certificate dates)
        if date_ev is None:
            if "does not state the date" in low or "date is not recorded" in low or "not state the date" in low:
                date_ev = ExtractedFieldEvidence(
                    value="missing",
                    value_status="missing",
                    attributed_to=attributed_to,
                    court_finding_established=False,
                    document_id=document_id,
                    version_id=version_id,
                    filename=filename,
                    source_file=source_file,
                    page=page,
                    offset_start=s0,
                    offset_end=s1,
                    exact_text=sent,
                )
            elif re.search(r"\b(?:paid|received)\s+on\b", low) and "corrects the payment date" not in low:
                dt_match = DATE_RE.search(flat)
                if dt_match:
                    iso_dt = _to_iso_date(dt_match.group(1))
                    date_ev = ExtractedFieldEvidence(
                        value=iso_dt,
                        value_status="explicit_assertion",
                        attributed_to=attributed_to,
                        court_finding_established=False,
                        document_id=document_id,
                        version_id=version_id,
                        filename=filename,
                        source_file=source_file,
                        page=page,
                        offset_start=s0,
                        offset_end=s1,
                        exact_text=sent,
                    )

    if status_ev is None:
        status_ev = ExtractedFieldEvidence(
            value="missing", value_status="missing", attributed_to=attributed_to,
            court_finding_established=False, document_id=document_id, version_id=version_id,
            filename=filename, source_file=source_file, page=page, offset_start=0, offset_end=0, exact_text="",
        )
    if amount_ev is None:
        amount_ev = ExtractedFieldEvidence(
            value="missing", value_status="missing", attributed_to=attributed_to,
            court_finding_established=False, document_id=document_id, version_id=version_id,
            filename=filename, source_file=source_file, page=page, offset_start=0, offset_end=0, exact_text="",
        )
    if date_ev is None:
        date_ev = ExtractedFieldEvidence(
            value="missing", value_status="missing", attributed_to=attributed_to,
            court_finding_established=False, document_id=document_id, version_id=version_id,
            filename=filename, source_file=source_file, page=page, offset_start=0, offset_end=0, exact_text="",
        )

    return {
        "payment_status": status_ev,
        "amount_paid": amount_ev,
        "payment_date": date_ev,
    }


def _load_client_extracted_doc(
    guard: ClientScopeGuard,
    matter_id: str,
    extracted_json_path: pathlib.Path,
) -> dict[str, Any]:
    raw = json.loads(extracted_json_path.read_text(encoding="utf-8"))
    decision = guard.check_document_access(
        active_matter_id=matter_id,
        document_id=raw["document_id"],
        source_file=raw["source_file"],
        allow_public=False,
    )
    if not decision.allowed:
        raise ClientIsolationError(decision.reason)
    return raw


def compare_client_a_documents(settings: VaidhSettings) -> dict[str, Any]:
    """Dynamically extract and compare Client A petition vs response v1 and v2."""
    guard = ClientScopeGuard(settings)
    matter_id = "matter-a"

    pet_raw = _load_client_extracted_doc(guard, matter_id, settings.paths.extracted_dir / "matter-a-petition_v1.json")
    v1_raw = _load_client_extracted_doc(guard, matter_id, settings.paths.extracted_dir / "matter-a-response_v1.json")
    v2_raw = _load_client_extracted_doc(guard, matter_id, settings.paths.extracted_dir / "matter-a-response_v2.json")

    pet_fields = extract_payment_fields_from_text(
        pet_raw["pages"][0]["text"],
        document_id=pet_raw["document_id"],
        version_id=pet_raw["version_id"],
        filename=pet_raw["filename"],
        source_file=pet_raw["source_file"],
        attributed_to="petitioner",
    )
    v1_fields = extract_payment_fields_from_text(
        v1_raw["pages"][0]["text"],
        document_id=v1_raw["document_id"],
        version_id=v1_raw["version_id"],
        filename=v1_raw["filename"],
        source_file=v1_raw["source_file"],
        attributed_to="respondent",
    )
    v2_fields = extract_payment_fields_from_text(
        v2_raw["pages"][0]["text"],
        document_id=v2_raw["document_id"],
        version_id=v2_raw["version_id"],
        filename=v2_raw["filename"],
        source_file=v2_raw["source_file"],
        attributed_to="respondent",
    )

    def _compare_pair(left_fields: dict[str, ExtractedFieldEvidence], right_fields: dict[str, ExtractedFieldEvidence]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for field_name in ("payment_status", "amount_paid", "payment_date"):
            l_ev = left_fields[field_name]
            r_ev = right_fields[field_name]
            if l_ev.value_status == "missing" and r_ev.value_status == "missing":
                status = "both_missing"
            elif l_ev.value_status == "missing" or r_ev.value_status == "missing":
                status = "one_missing_one_asserted"
            elif l_ev.value != r_ev.value:
                status = "conflicting_assertions_no_court_finding"
            else:
                status = "matching_assertions_no_court_finding"
            rows.append(
                {
                    "field": field_name,
                    "comparison_status": status,
                    "court_finding_established": False,
                    "petition": l_ev.to_dict(),
                    "response": r_ev.to_dict(),
                }
            )
        return rows

    v1_vs_v2_changes: list[dict[str, Any]] = []
    for field_name in ("payment_status", "amount_paid", "payment_date"):
        f1 = v1_fields[field_name]
        f2 = v2_fields[field_name]
        v1_vs_v2_changes.append(
            {
                "field": field_name,
                "changed": f1.value != f2.value,
                "v1_value": f1.value,
                "v2_value": f2.value,
                "v1_evidence": f1.to_dict(),
                "v2_evidence": f2.to_dict(),
                "truth_note": "A corrected party response updates the party's asserted date/value; it does not prove that payment occurred.",
            }
        )

    return {
        "matter_id": matter_id,
        "extraction_mode": "dynamic_runtime_text_parsing_no_reference_hardcoding",
        "sources_inspected": [
            pet_raw["source_file"],
            v1_raw["source_file"],
            v2_raw["source_file"],
        ],
        "petition_vs_response_v1": _compare_pair(pet_fields, v1_fields),
        "petition_vs_response_v2": _compare_pair(pet_fields, v2_fields),
        "response_v1_vs_v2_diff": v1_vs_v2_changes,
    }


def save_client_comparison_artifacts(comparison: dict[str, Any], out_dir: pathlib.Path) -> dict[str, pathlib.Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "task4_client_a_comparison.json"
    md_path = out_dir / "task4_client_a_comparison.md"
    json_path.write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Client A Document Comparison Report (Dynamic Extraction)",
        "",
        f"- **Matter Scope:** `{comparison['matter_id']}` (Client B excluded by `ClientScopeGuard`)",
        f"- **Sources Inspected:** {', '.join(f'`{s}`' for s in comparison['sources_inspected'])}",
        "",
        "## 1. Petition vs Original Reply (`response_v1.pdf`)",
        "",
        "| Field | Petition (Petitioner Assertion) | Original Reply v1 (Respondent Assertion) | Comparison Status |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for row in comparison["petition_vs_response_v1"]:
        p = row["petition"]
        r = row["response"]
        lines.append(
            f"| `{row['field']}` | `{p['value']}` ({p['value_status']}, [{p['offset_start']}:{p['offset_end']}]) | "
            f"`{r['value']}` ({r['value_status']}, [{r['offset_start']}:{r['offset_end']}]) | `{row['comparison_status']}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Petition vs Corrected Reply (`response_v2.pdf`)",
            "",
            "| Field | Petition (Petitioner Assertion) | Corrected Reply v2 (Respondent Assertion) | Comparison Status |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    for row in comparison["petition_vs_response_v2"]:
        p = row["petition"]
        r = row["response"]
        lines.append(
            f"| `{row['field']}` | `{p['value']}` ({p['value_status']}, [{p['offset_start']}:{p['offset_end']}]) | "
            f"`{r['value']}` ({r['value_status']}, [{r['offset_start']}:{r['offset_end']}]) | `{row['comparison_status']}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Reply Revision Lineage (`v1` vs `v2`)",
            "",
            "| Field | `v1` Value | `v2` Value | Changed? | Note |",
            "| :--- | :--- | :--- | :---: | :--- |",
        ]
    )
    for diff in comparison["response_v1_vs_v2_diff"]:
        lines.append(
            f"| `{diff['field']}` | `{diff['v1_value']}` | `{diff['v2_value']}` | "
            f"`{diff['changed']}` | {diff['truth_note']} |"
        )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"json": json_path, "markdown": md_path}
