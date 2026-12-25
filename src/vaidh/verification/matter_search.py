"""Matter-scoped client QA, comparison, cache, and meeting access service."""

from __future__ import annotations

import json
import pathlib
import re
from typing import Any

from vaidh.config.settings import VaidhSettings
from vaidh.ingestion.version_manager import VersionManager
from vaidh.security.cache import MatterScopedCache
from vaidh.security.isolation import ClientIsolationError, ClientScopeGuard
from vaidh.verification.comparator import compare_client_a_documents, extract_payment_fields_from_text

INVOICE_RE = re.compile(r"\b(INV-\d{4}-\d+)\b", re.IGNORECASE)
CANARY_RE = re.compile(r"\b([AB]-[A-Z]+-\d+)\b")
DATE_RE = re.compile(
    r"\b(\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4})\b"
)
INR_RE = re.compile(r"(?i)INR\s*([\d,]+)")


class MatterScopedService:
    """Enforces explicit active_matter_id on client document QA, comparisons, versions, and meetings."""

    def __init__(self, settings: VaidhSettings) -> None:
        self.settings = settings
        self.guard = ClientScopeGuard(settings)
        self.cache = MatterScopedCache(settings.paths.cache_dir, guard=self.guard)
        self.version_manager = VersionManager(settings.paths.indexes_dir / "document_versions.sqlite")

    @staticmethod
    def _validate_matter_id(active_matter_id: str) -> None:
        if active_matter_id not in ("matter-a", "matter-b"):
            raise ValueError(f"Explicit active_matter_id must be 'matter-a' or 'matter-b'; got {active_matter_id!r}")

    def list_client_documents(self, active_matter_id: str) -> list[dict[str, Any]]:
        """List ONLY extracted documents belonging to active_matter_id."""
        self._validate_matter_id(active_matter_id)
        docs: list[dict[str, Any]] = []
        for fp in self.guard.list_client_extracted_paths(active_matter_id):
            raw = json.loads(fp.read_text(encoding="utf-8"))
            decision = self.guard.check_document_access(
                active_matter_id=active_matter_id,
                document_id=raw["document_id"],
                source_file=raw["source_file"],
                allow_public=False,
            )
            if not decision.allowed:
                self.guard.record_security_audit(
                    event_type="cross_matter_listing_blocked",
                    decision=decision,
                )
                raise ClientIsolationError(decision.reason)
            docs.append(raw)
        return docs

    def get_active_version_map(self, active_matter_id: str) -> dict[str, str]:
        """Return active document_id -> version_id map strictly for active_matter_id."""
        self._validate_matter_id(active_matter_id)
        versions: dict[str, str] = {}
        for rec in self.version_manager.list_matter_documents(active_matter_id):
            if rec.is_active:
                versions[rec.document_id] = rec.version_id
        return versions

    def answer_invoice_question(
        self,
        active_matter_id: str,
        query: str,
        preferred_response_version: str | None = None,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Answer client invoice/payment questions strictly from active_matter_id's documents."""
        self._validate_matter_id(active_matter_id)
        active_versions = self.get_active_version_map(active_matter_id)
        if active_matter_id == "matter-a" and preferred_response_version in ("v1", "v2"):
            active_versions["matter-a-response"] = preferred_response_version

        cache_payload = {"query": query.strip(), "preferred_response_version": preferred_response_version}
        if use_cache:
            cached = self.cache.get(
                active_matter_id=active_matter_id,
                operation="matter_invoice_qa",
                payload=cache_payload,
                active_versions=active_versions,
            )
            if cached is not None:
                return {**cached, "cache_hit": True}

        docs = self.list_client_documents(active_matter_id)
        # Filter Client A response copy if a specific version (v1 vs v2) was requested/active
        if active_matter_id == "matter-a":
            target_ver = active_versions.get("matter-a-response", "v2")
            docs = [
                d for d in docs
                if not (d["document_id"] == "matter-a-response" and d["version_id"] != target_ver)
            ]

        req_invoices = {m.upper() for m in INVOICE_RE.findall(query)}
        findings: list[dict[str, Any]] = []

        for doc in docs:
            text = "\n".join(p["text"] for p in doc.get("pages", []))
            doc_invoices = {m.upper() for m in INVOICE_RE.findall(text)}
            if req_invoices and not (req_invoices & doc_invoices):
                continue

            fields = extract_payment_fields_from_text(
                text=text,
                document_id=doc["document_id"],
                version_id=doc["version_id"],
                filename=doc["filename"],
                source_file=doc["source_file"],
                attributed_to="respondent" if "response" in doc["document_id"] else "client_document",
            )
            amounts = sorted({int(m.replace(",", "")) for m in INR_RE.findall(text)})
            dates = sorted({m for m in DATE_RE.findall(text)})
            findings.append(
                {
                    "document_id": doc["document_id"],
                    "version_id": doc["version_id"],
                    "filename": doc["filename"],
                    "source_file": doc["source_file"],
                    "matter_id": doc["matter_id"],
                    "invoices_mentioned": sorted(doc_invoices),
                    "payment_status": fields["payment_status"].to_dict(),
                    "amount_paid": fields["amount_paid"].to_dict(),
                    "payment_date": fields["payment_date"].to_dict(),
                    "all_inr_amounts": amounts,
                    "all_dates": dates,
                    "excerpt": text.strip(),
                }
            )

        if not findings:
            answer_text = (
                f"No documents in '{active_matter_id}' match the requested invoice reference."
            )
        else:
            parts = []
            for f in findings:
                amt = f["amount_paid"]["value"]
                dt = f["payment_date"]["value"]
                parts.append(
                    f"{f['filename']} ({f['document_id']} {f['version_id']}): "
                    f"amount_paid={amt}, payment_date={dt}, status={f['payment_status']['value']}."
                )
            answer_text = " ".join(parts)

        result = {
            "active_matter_id": active_matter_id,
            "active_versions": active_versions,
            "query": query,
            "findings": findings,
            "answer_text": answer_text,
            "scope_note": f"Strictly scoped to '{active_matter_id}'; foreign client files and meetings excluded.",
            "cache_hit": False,
        }
        if use_cache:
            self.cache.set(
                active_matter_id=active_matter_id,
                operation="matter_invoice_qa",
                payload=cache_payload,
                value=result,
                active_versions=active_versions,
            )
        return result

    def get_client_comparison(self, active_matter_id: str) -> dict[str, Any]:
        """Allow Client A comparison only under matter-a scope; block foreign access."""
        self._validate_matter_id(active_matter_id)
        if active_matter_id != "matter-a":
            decision = self.guard.check_document_access(
                active_matter_id=active_matter_id,
                document_id="matter-a-petition",
                source_file="data/matters/matter-a/petition.pdf",
                allow_public=False,
            )
            self.guard.record_security_audit(
                event_type="cross_matter_comparison_blocked",
                decision=decision,
            )
            raise ClientIsolationError(decision.reason)
        return compare_client_a_documents(self.settings)

    def get_meeting_minutes(self, active_matter_id: str) -> dict[str, Any]:
        """Load Client A meeting minutes ONLY under matter-a scope; block and log Client B."""
        self._validate_matter_id(active_matter_id)
        decision = self.guard.check_meeting_access(active_matter_id=active_matter_id, meeting_id="matter-a-meeting")
        if not decision.allowed:
            self.guard.record_security_audit(
                event_type="cross_matter_meeting_blocked",
                decision=decision,
            )
            raise ClientIsolationError(decision.reason)

        minutes_path = self.settings.paths.workspace_eval_dir / "client_a_meeting_minutes.json"
        if not minutes_path.exists():
            raise FileNotFoundError(
                f"Client A meeting minutes not found at {minutes_path}; run `python scripts/run_task4.py`."
            )
        return json.loads(minutes_path.read_text(encoding="utf-8"))
