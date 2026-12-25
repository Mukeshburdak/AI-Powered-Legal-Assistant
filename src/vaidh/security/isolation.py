"""Client isolation boundaries and matter-scoped access enforcement."""

from __future__ import annotations

import datetime
import json
import pathlib
from dataclasses import dataclass
from typing import Any

from vaidh.config.settings import VaidhSettings


class ClientIsolationError(PermissionError):
    """Raised when a client matter attempts to access another client's private data."""


@dataclass(frozen=True)
class AccessDecision:
    """Audit decision for a requested document or meeting resource."""

    allowed: bool
    active_matter_id: str
    resource_id: str
    resource_matter_id: str | None
    reason: str


class ClientScopeGuard:
    """Enforces strict separation between Client A, Client B, and shared public law."""

    def __init__(self, settings: VaidhSettings) -> None:
        self.settings = settings
        self._doc_ownership: dict[str, dict[str, Any]] = {}
        self._meeting_ownership: dict[str, dict[str, Any]] = {}
        self._load_manifests()

    def _load_manifests(self) -> None:
        manifest = json.loads(self.settings.paths.document_manifest_path.read_text(encoding="utf-8"))
        for pub in manifest.get("public_raw_documents", []):
            self._doc_ownership[pub["document_id"]] = {
                "matter_id": "public_shared",
                "path": pub["path"],
                "scope": "public",
            }
        for priv in manifest.get("private_matter_documents", []):
            self._doc_ownership[priv["document_id"]] = {
                "matter_id": priv["matter_id"],
                "path": priv["path"],
                "scope": "private",
            }
        for m in manifest.get("meeting_documents", []):
            self._meeting_ownership[m["document_id"]] = {
                "matter_id": m.get("matter_id"),
                "path": m["path"],
                "scope": m.get("scope"),
                "split": m.get("split"),
            }

        # Public corpus records (244 records) are shared public law
        with self.settings.paths.splits_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    self._doc_ownership[row["document_id"]] = {
                        "matter_id": "public_shared",
                        "path": "data/clean_corpus/documents.jsonl",
                        "scope": "public",
                    }

    def check_document_access(
        self,
        active_matter_id: str,
        document_id: str,
        source_file: str | None = None,
        allow_public: bool = True,
    ) -> AccessDecision:
        """Verify whether active_matter_id is permitted to read document_id/source_file."""
        # Infer matter ownership from manifest or path prefix
        owner_info = self._doc_ownership.get(document_id)
        owner_matter = owner_info["matter_id"] if owner_info else None

        if owner_matter is None and source_file:
            norm_path = source_file.replace("\\", "/")
            if "matter-a/" in norm_path:
                owner_matter = "matter-a"
            elif "matter-b/" in norm_path:
                owner_matter = "matter-b"
            elif "clean_corpus/" in norm_path or "raw_pdfs/" in norm_path:
                owner_matter = "public_shared"

        if owner_matter == active_matter_id:
            return AccessDecision(True, active_matter_id, document_id, owner_matter, "Resource belongs to active client matter.")

        if owner_matter == "public_shared":
            if allow_public:
                return AccessDecision(True, active_matter_id, document_id, owner_matter, "Resource is shared public law.")
            return AccessDecision(False, active_matter_id, document_id, owner_matter, "Public law disallowed in strict private-only check.")

        if owner_matter is not None and owner_matter != active_matter_id:
            return AccessDecision(
                False,
                active_matter_id,
                document_id,
                owner_matter,
                f"Client isolation violation: '{active_matter_id}' cannot access '{owner_matter}' resource '{document_id}'.",
            )

        return AccessDecision(
            False,
            active_matter_id,
            document_id,
            None,
            f"Unknown ownership for resource '{document_id}'; denied by default.",
        )

    def check_meeting_access(self, active_matter_id: str, meeting_id: str) -> AccessDecision:
        """Enforce that Client A's meeting transcript/minutes are never exposed to Client B."""
        info = self._meeting_ownership.get(meeting_id)
        if info is None:
            return AccessDecision(False, active_matter_id, meeting_id, None, f"Unknown meeting_id '{meeting_id}'.")

        owner_matter = info.get("matter_id")
        if owner_matter == active_matter_id:
            return AccessDecision(True, active_matter_id, meeting_id, owner_matter, "Meeting belongs to active client matter.")

        return AccessDecision(
            False,
            active_matter_id,
            meeting_id,
            owner_matter,
            f"Meeting isolation enforced: '{active_matter_id}' cannot access meeting '{meeting_id}' (owner={owner_matter}).",
        )

    def list_client_extracted_paths(self, matter_id: str) -> list[pathlib.Path]:
        """Return ONLY extracted document JSON paths belonging to matter_id."""
        if matter_id not in ("matter-a", "matter-b"):
            raise ValueError(f"Unsupported client matter_id: {matter_id}")
        allowed: list[pathlib.Path] = []
        for fp in sorted(self.settings.paths.extracted_dir.glob("*.json")):
            raw = json.loads(fp.read_text(encoding="utf-8"))
            if raw.get("matter_id") == matter_id:
                allowed.append(fp)
        return allowed

    @property
    def security_audit_log_path(self) -> pathlib.Path:
        return self.settings.paths.logs_dir / "security_audit.jsonl"

    def reset_security_audit_log(self) -> pathlib.Path:
        """Deprecated: audit log is strictly append-only; ensures file exists without truncating."""
        self.settings.paths.logs_dir.mkdir(parents=True, exist_ok=True)
        if not self.security_audit_log_path.exists():
            self.security_audit_log_path.write_text("", encoding="utf-8")
        return self.security_audit_log_path

    def record_security_audit(
        self,
        *,
        event_type: str,
        decision: AccessDecision,
        claim_id: str | None = None,
        requested_version_id: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> pathlib.Path:
        """Append a structured cross-matter access audit entry without storing foreign document text."""
        self.settings.paths.logs_dir.mkdir(parents=True, exist_ok=True)
        record: dict[str, Any] = {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "event_type": event_type,
            "outcome": "allowed" if decision.allowed else "blocked",
            "active_matter_id": decision.active_matter_id,
            "requested_document_id": decision.resource_id,
            "requested_version_id": requested_version_id,
            "resource_matter_id": decision.resource_matter_id,
            "claim_id": claim_id,
            "reason": decision.reason,
        }
        if extra:
            record.update(extra)
        with self.security_audit_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return self.security_audit_log_path
