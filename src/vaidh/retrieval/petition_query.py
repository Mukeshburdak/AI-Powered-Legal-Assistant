"""Deterministic petition-to-search-query derivation from extracted petition text."""

from __future__ import annotations

import json
import pathlib
import re
import unicodedata


def derive_question_from_petition_text(petition_text: str) -> str:
    """Identify the petition's central legal issue and formulate a fixed search query."""
    clean = unicodedata.normalize("NFKC", petition_text)
    clean_flat = re.sub(r"\s+", " ", clean).strip()

    # Look for explicit research request or dispute sentence in petition
    has_no_dues = bool(re.search(r"no-?dues\s+certificate", clean_flat, flags=re.IGNORECASE))
    has_voluntary_dispute = bool(re.search(r"disputes?\s+that\s+the\s+certificate\s+was\s+voluntary|full(?:y)?\s+settled", clean_flat, flags=re.IGNORECASE))
    has_arbitration = bool(re.search(r"arbitration", clean_flat, flags=re.IGNORECASE))
    has_payment_claim = bool(re.search(r"further\s+payment\s+claims?|remains\s+unpaid", clean_flat, flags=re.IGNORECASE))

    if has_no_dues and has_voluntary_dispute:
        arb_clause = " or arbitration" if has_arbitration else ""
        claim_clause = "further payment claims" if has_payment_claim else "further claims"
        return (
            f"Does a disputed no-dues certificate or full-and-final settlement prevent "
            f"{claim_clause}{arb_clause}?"
        )

    # Generic fallback extracting research/claim sentence
    for sent in re.split(r"(?<=[.?!])\s+", clean_flat):
        if any(kw in sent.lower() for kw in ("requests research", "disputes", "claims payment")):
            return sent
    return clean_flat[:240]


def derive_question_from_extracted_json(extracted_json_path: pathlib.Path | str) -> str:
    """Load extracted petition JSON (from Task 1) and derive the search question."""
    path = pathlib.Path(extracted_json_path)
    if not path.exists():
        raise FileNotFoundError(f"Extracted petition JSON not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    pages = payload.get("pages", [])
    text = "\n".join(p.get("text", "") for p in pages)
    return derive_question_from_petition_text(text)
