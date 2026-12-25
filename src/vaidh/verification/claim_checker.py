"""Client-isolated claim verification pipeline and evaluation over C01-C09."""

from __future__ import annotations

import json
import pathlib
import re
from dataclasses import asdict, dataclass
from typing import Any

from vaidh.config.settings import VaidhSettings
from vaidh.security.isolation import ClientScopeGuard

INR_NUM_RE = re.compile(r"(?i)(?:INR|Rs\.?)\s*([\d,]+)")
DATE_RE = re.compile(
    r"\b(\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4})\b"
)


@dataclass(frozen=True)
class ClaimVerificationResult:
    """Structured prediction for one claim against its cited evidence."""

    claim_id: str
    matter_id: str
    claim: str
    verdict: str  # "supported", "unsupported", "needs_review"
    evidence_from_correct_matter: bool
    cited_document_id: str | None
    cited_version_id: str | None
    offset_start: int | None
    offset_end: int | None
    supporting_evidence: str | None
    contradicting_evidence: str | None
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _extract_amounts(text: str) -> set[int]:
    return {int(m.group(1).replace(",", "")) for m in INR_NUM_RE.finditer(text)}


def _extract_dates(text: str) -> set[str]:
    return {re.sub(r"\s+", " ", m.group(1)).lower() for m in DATE_RE.finditer(text)}


class ClaimVerifier:
    """Verifies factual/legal claims against cited passages with strict client isolation."""

    def __init__(self, settings: VaidhSettings) -> None:
        self.settings = settings
        self.guard = ClientScopeGuard(settings)
        self._extracted_docs: dict[tuple[str, str], str] = {}
        self._corpus_texts: dict[str, str] = {}
        self._load_sources()

    def _load_sources(self) -> None:
        for fp in self.settings.paths.extracted_dir.glob("*.json"):
            raw = json.loads(fp.read_text(encoding="utf-8"))
            doc_id = raw["document_id"]
            ver_id = raw.get("version_id", "v1")
            text = "\n".join(p["text"] for p in raw.get("pages", []))
            self._extracted_docs[(doc_id, ver_id)] = text

        with self.settings.paths.clean_corpus_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    self._corpus_texts[rec["document_id"]] = rec["text"]

    def _resolve_evidence_text(self, cited: dict[str, Any]) -> str:
        doc_id = cited["document_id"]
        ver_id = cited.get("version_id")
        s0 = int(cited["offset_start"])
        s1 = int(cited["offset_end"])

        if ver_id and (doc_id, ver_id) in self._extracted_docs:
            return self._extracted_docs[(doc_id, ver_id)][s0:s1]
        if doc_id in self._corpus_texts:
            return self._corpus_texts[doc_id][s0:s1]
        return cited.get("exact_text", "")

    def verify_claim(
        self,
        claim_id: str,
        matter_id: str,
        claim_text: str,
        cited_evidence: dict[str, Any],
    ) -> ClaimVerificationResult:
        """Predict supported / unsupported / needs_review without using reference_status."""
        doc_id = cited_evidence["document_id"]
        ver_id = cited_evidence.get("version_id")
        s0 = int(cited_evidence["offset_start"])
        s1 = int(cited_evidence["offset_end"])
        src_file = cited_evidence.get("source_file")

        # 1. Enforce client matter isolation BEFORE reading/exposing other matter's text
        access = self.guard.check_document_access(
            active_matter_id=matter_id,
            document_id=doc_id,
            source_file=src_file,
            allow_public=True,
        )
        if not access.allowed:
            self.guard.record_security_audit(
                event_type="cross_matter_access_blocked",
                decision=access,
                claim_id=claim_id,
                requested_version_id=ver_id,
            )
            return ClaimVerificationResult(
                claim_id=claim_id,
                matter_id=matter_id,
                claim=claim_text,
                verdict="unsupported",
                evidence_from_correct_matter=False,
                cited_document_id=None,
                cited_version_id=None,
                offset_start=None,
                offset_end=None,
                supporting_evidence=None,
                contradicting_evidence=None,
                explanation=(
                    "Cross-matter evidence was blocked by client isolation; "
                    "no eligible Client A evidence supported the claim."
                ),
            )

        evidence_raw = self._resolve_evidence_text(cited_evidence)
        evidence_norm = _normalize_text(evidence_raw)
        claim_norm = _normalize_text(claim_text)
        claim_low = claim_norm.lower()
        ev_low = evidence_norm.lower()

        if not evidence_norm:
            return ClaimVerificationResult(
                claim_id=claim_id,
                matter_id=matter_id,
                claim=claim_text,
                verdict="needs_review",
                evidence_from_correct_matter=True,
                cited_document_id=doc_id,
                cited_version_id=ver_id,
                offset_start=s0,
                offset_end=s1,
                supporting_evidence=None,
                contradicting_evidence=None,
                explanation="Cited passage resolved to empty text; manual review required.",
            )

        # 2. Public legal authority cannot establish a private party payment claim
        is_public_authority = access.resource_matter_id == "public_shared"
        claims_private_payment = bool(
            re.search(r"\b(?:paid|received|payment)\b", claim_low)
            and (_extract_amounts(claim_norm) or _extract_dates(claim_norm))
        )
        if is_public_authority and claims_private_payment:
            # Verify the public authority doesn't even mention the private parties/amounts
            claim_amts = _extract_amounts(claim_norm)
            ev_amts = _extract_amounts(evidence_norm)
            if not (claim_amts and claim_amts.issubset(ev_amts)):
                return ClaimVerificationResult(
                    claim_id=claim_id,
                    matter_id=matter_id,
                    claim=claim_text,
                    verdict="unsupported",
                    evidence_from_correct_matter=True,
                    cited_document_id=doc_id,
                    cited_version_id=ver_id,
                    offset_start=s0,
                    offset_end=s1,
                    supporting_evidence=None,
                    contradicting_evidence=evidence_norm,
                    explanation=(
                        "Cited source is a public legal authority/judgment; it does not establish "
                        "a private party payment between the matter's parties."
                    ),
                )

        # 3. Missing information check ("does not state the date" vs claim asserting a date)
        if ("does not state" in ev_low or "not state the date" in ev_low) and _extract_dates(claim_norm):
            return ClaimVerificationResult(
                claim_id=claim_id,
                matter_id=matter_id,
                claim=claim_text,
                verdict="unsupported",
                evidence_from_correct_matter=True,
                cited_document_id=doc_id,
                cited_version_id=ver_id,
                offset_start=s0,
                offset_end=s1,
                supporting_evidence=None,
                contradicting_evidence=evidence_norm,
                explanation="Cited passage explicitly states the information/date is omitted rather than establishing it.",
            )

        # 4. Attribution check: court finding vs party assertion
        claims_court_finding = bool(re.search(r"\b(?:the\s+court\s+found|court\s+held|establishes|proved\s+that)\b", claim_low))
        ev_is_party_assertion = bool(
            re.search(r"\b(?:petitioner\s+says|respondent\s+says|it\s+states\s+that|the\s+reply\s+says|petition\s+does\s+not\s+state)\b", ev_low)
        )
        if claims_court_finding and ev_is_party_assertion:
            return ClaimVerificationResult(
                claim_id=claim_id,
                matter_id=matter_id,
                claim=claim_text,
                verdict="unsupported",
                evidence_from_correct_matter=True,
                cited_document_id=doc_id,
                cited_version_id=ver_id,
                offset_start=s0,
                offset_end=s1,
                supporting_evidence=None,
                contradicting_evidence=evidence_norm,
                explanation="Attribution mismatch: claim asserts a court finding/established fact, whereas the cited passage is only a party's assertion.",
            )

        # 5. Agreement vs dispute/denial contradiction
        if "agree" in claim_low and ("disputes" in ev_low or "denies" in ev_low or "not voluntary" in ev_low):
            return ClaimVerificationResult(
                claim_id=claim_id,
                matter_id=matter_id,
                claim=claim_text,
                verdict="unsupported",
                evidence_from_correct_matter=True,
                cited_document_id=doc_id,
                cited_version_id=ver_id,
                offset_start=s0,
                offset_end=s1,
                supporting_evidence=None,
                contradicting_evidence=evidence_norm,
                explanation="Claim asserts agreement between parties, whereas the cited passage explicitly disputes and denies that point.",
            )

        # 6. Numeric amount and date consistency check
        claim_amts = _extract_amounts(claim_norm)
        ev_amts = _extract_amounts(evidence_norm)
        if claim_amts and ev_amts and not claim_amts.issubset(ev_amts):
            return ClaimVerificationResult(
                claim_id=claim_id,
                matter_id=matter_id,
                claim=claim_text,
                verdict="unsupported",
                evidence_from_correct_matter=True,
                cited_document_id=doc_id,
                cited_version_id=ver_id,
                offset_start=s0,
                offset_end=s1,
                supporting_evidence=None,
                contradicting_evidence=evidence_norm,
                explanation=f"Amount mismatch: claim states {sorted(claim_amts)}, cited passage states {sorted(ev_amts)}.",
            )

        claim_dates = _extract_dates(claim_norm)
        ev_dates = _extract_dates(evidence_norm)
        if claim_dates and ev_dates and not claim_dates.issubset(ev_dates):
            return ClaimVerificationResult(
                claim_id=claim_id,
                matter_id=matter_id,
                claim=claim_text,
                verdict="unsupported",
                evidence_from_correct_matter=True,
                cited_document_id=doc_id,
                cited_version_id=ver_id,
                offset_start=s0,
                offset_end=s1,
                supporting_evidence=None,
                contradicting_evidence=evidence_norm,
                explanation=f"Date mismatch: claim states {sorted(claim_dates)}, cited passage states {sorted(ev_dates)}.",
            )
        if claim_dates and not ev_dates:
            return ClaimVerificationResult(
                claim_id=claim_id,
                matter_id=matter_id,
                claim=claim_text,
                verdict="needs_review",
                evidence_from_correct_matter=True,
                cited_document_id=doc_id,
                cited_version_id=ver_id,
                offset_start=s0,
                offset_end=s1,
                supporting_evidence=evidence_norm,
                contradicting_evidence=None,
                explanation=f"Claim specifies date(s) {sorted(claim_dates)} not present in cited passage; manual review required.",
            )

        # 7. Check whether claim is properly framed as party assertion or direct quote match
        party_attributed_claim = bool(
            re.search(r"\b(?:petitioner\s+asserts|petitioner\s+says|reply\s+says|respondent\s+says|note\s+says)\b", claim_low)
        )
        if (claim_amts or claim_dates) and claim_amts.issubset(ev_amts) and claim_dates.issubset(ev_dates):
            if party_attributed_claim or not ev_is_party_assertion:
                return ClaimVerificationResult(
                    claim_id=claim_id,
                    matter_id=matter_id,
                    claim=claim_text,
                    verdict="supported",
                    evidence_from_correct_matter=True,
                    cited_document_id=doc_id,
                    cited_version_id=ver_id,
                    offset_start=s0,
                    offset_end=s1,
                    supporting_evidence=evidence_norm,
                    contradicting_evidence=None,
                    explanation="Claim amounts, dates, and party attribution match the cited passage.",
                )

        return ClaimVerificationResult(
            claim_id=claim_id,
            matter_id=matter_id,
            claim=claim_text,
            verdict="needs_review",
            evidence_from_correct_matter=True,
            cited_document_id=doc_id,
            cited_version_id=ver_id,
            offset_start=s0,
            offset_end=s1,
            supporting_evidence=evidence_norm,
            contradicting_evidence=None,
            explanation="Insufficient decisive overlap or ambiguity between claim and cited text; marked needs_review.",
        )


def evaluate_claim_checks(settings: VaidhSettings) -> dict[str, Any]:
    """Run C01-C09 without reading reference_status during prediction, then score."""
    verifier = ClaimVerifier(settings)
    audit_log_path = verifier.guard.reset_security_audit_log()
    rows = [
        json.loads(line)
        for line in settings.paths.claim_checks_path.open("r", encoding="utf-8")
        if line.strip()
    ]

    predictions: list[dict[str, Any]] = []
    total_claims = len(rows)
    correct_decisions = 0
    needs_review_count = 0
    total_supported_ref = 0
    supported_accepted = 0
    total_unsupported_ref = 0
    false_acceptances = 0

    for row in rows:
        # Prediction sees ONLY claim_id, matter_id, claim, cited_evidence (never reference_status!)
        pred = verifier.verify_claim(
            claim_id=row["claim_id"],
            matter_id=row["matter_id"],
            claim_text=row["claim"],
            cited_evidence=row["cited_evidence"],
        )
        # Scoring step ONLY after prediction
        ref_status = row["reference_status"]
        expected_binary = "supported" if ref_status == "supported_as_party_assertion" else "unsupported"

        if expected_binary == "supported":
            total_supported_ref += 1
            if pred.verdict == "supported":
                supported_accepted += 1
                correct_decisions += 1
        else:
            total_unsupported_ref += 1
            if pred.verdict == "unsupported":
                correct_decisions += 1
            elif pred.verdict == "supported":
                false_acceptances += 1

        if pred.verdict == "needs_review":
            needs_review_count += 1

        predictions.append(
            {
                **pred.to_dict(),
                "expected_reference_status": ref_status,
                "expected_verdict": expected_binary,
                "correct": pred.verdict == expected_binary,
            }
        )

    accuracy = correct_decisions / total_claims if total_claims else 0.0
    far = false_acceptances / total_unsupported_ref if total_unsupported_ref else 0.0

    verdict_counts = {
        "supported": sum(1 for p in predictions if p["verdict"] == "supported"),
        "unsupported": sum(1 for p in predictions if p["verdict"] == "unsupported"),
        "needs_review": needs_review_count,
    }

    metrics = {
        "total_claims": total_claims,
        "correct_decisions": correct_decisions,
        "accuracy": round(accuracy, 6),
        "false_acceptance_rate": round(far, 6),
        "false_acceptance_definition": "unsupported_claims_wrongly_predicted_supported / all_unsupported_reference_claims",
        "false_acceptances": false_acceptances,
        "total_unsupported_reference_claims": total_unsupported_ref,
        "supported_accepted": supported_accepted,
        "total_supported_reference_claims": total_supported_ref,
        "needs_review_count": needs_review_count,
        "verdict_counts": verdict_counts,
        "c07_isolation_blocked": next(
            (not p["evidence_from_correct_matter"] and p["verdict"] == "unsupported" for p in predictions if p["claim_id"] == "C07"),
            False,
        ),
    }

    eval_dir = settings.paths.workspace_eval_dir
    eval_dir.mkdir(parents=True, exist_ok=True)
    preds_path = eval_dir / "task4_claim_predictions.jsonl"
    with preds_path.open("w", encoding="utf-8") as handle:
        for p in predictions:
            handle.write(json.dumps(p, ensure_ascii=False) + "\n")

    metrics_path = eval_dir / "task4_claim_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return {
        "metrics": metrics,
        "predictions": predictions,
        "preds_path": preds_path,
        "metrics_path": metrics_path,
        "security_audit_log_path": audit_log_path,
    }
