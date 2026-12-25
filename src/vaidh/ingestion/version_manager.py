"""SQLite-backed document version management with immutable historical citations."""

from __future__ import annotations

import json
import pathlib
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from vaidh.security.isolation import AccessDecision, ClientIsolationError

if TYPE_CHECKING:
    from vaidh.security.isolation import ClientScopeGuard


@dataclass(frozen=True)
class DocumentVersionRecord:
    """Versioned document entry stored in SQLite."""

    document_id: str
    matter_id: str
    version_id: str
    filename: str
    source_file: str
    sha256: str
    is_active: bool
    revision_of: str | None
    registered_at: str
    text: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CitationResolution:
    """Resolution result for a citation pinned to a specific document version."""

    document_id: str
    cited_version_id: str
    active_version_id: str | None
    is_superseded: bool
    superseded_notice: str | None
    matter_id: str
    filename: str
    source_file: str
    page: int
    offset_start: int
    offset_end: int
    cited_text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class VersionManager:
    """Manages document versions, active pointers, and persistent versioned citations."""

    def __init__(self, db_path: pathlib.Path | str) -> None:
        self.db_path = pathlib.Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS document_versions (
                    document_id TEXT NOT NULL,
                    matter_id TEXT NOT NULL,
                    version_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    source_file TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 0,
                    revision_of TEXT,
                    registered_at TEXT NOT NULL,
                    text TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    PRIMARY KEY (document_id, version_id)
                );

                CREATE TABLE IF NOT EXISTS citations (
                    citation_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    version_id TEXT NOT NULL,
                    matter_id TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    offset_start INTEGER NOT NULL,
                    offset_end INTEGER NOT NULL,
                    quoted_text TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (document_id, version_id)
                        REFERENCES document_versions (document_id, version_id)
                );
                """
            )

    def register_version(
        self,
        document_id: str,
        matter_id: str,
        version_id: str,
        filename: str,
        source_file: str,
        sha256: str,
        text: str,
        is_active: bool = False,
        revision_of: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> DocumentVersionRecord:
        """Insert or update version metadata without overwriting other versions."""
        now = datetime.now(timezone.utc).isoformat()
        meta = metadata or {}
        with self._connect() as conn:
            if is_active:
                conn.execute(
                    "UPDATE document_versions SET is_active = 0 WHERE document_id = ?",
                    (document_id,),
                )
            conn.execute(
                """
                INSERT INTO document_versions (
                    document_id, matter_id, version_id, filename, source_file,
                    sha256, is_active, revision_of, registered_at, text, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id, version_id) DO UPDATE SET
                    matter_id = excluded.matter_id,
                    filename = excluded.filename,
                    source_file = excluded.source_file,
                    sha256 = excluded.sha256,
                    is_active = excluded.is_active,
                    revision_of = excluded.revision_of,
                    text = excluded.text,
                    metadata_json = excluded.metadata_json
                """,
                (
                    document_id,
                    matter_id,
                    version_id,
                    filename,
                    source_file,
                    sha256,
                    1 if is_active else 0,
                    revision_of,
                    now,
                    text,
                    json.dumps(meta, ensure_ascii=False),
                ),
            )
        rec = self.get_version(document_id, version_id)
        assert rec is not None
        return rec

    def _enforce_matter_scope(
        self,
        record_matter_id: str,
        resource_id: str,
        active_matter_id: str | None,
        guard: "ClientScopeGuard | None" = None,
        allow_public: bool = True,
    ) -> None:
        if active_matter_id is None:
            return
        if record_matter_id == active_matter_id:
            return
        if record_matter_id == "public_shared" and allow_public:
            return
        decision = AccessDecision(
            allowed=False,
            active_matter_id=active_matter_id,
            resource_id=resource_id,
            resource_matter_id=record_matter_id,
            reason=(
                f"Version/citation isolation violation: '{active_matter_id}' cannot access "
                f"'{record_matter_id}' resource '{resource_id}'."
            ),
        )
        if guard is not None:
            guard.record_security_audit(event_type="cross_matter_version_blocked", decision=decision)
        raise ClientIsolationError(decision.reason)

    def set_active_version(
        self,
        document_id: str,
        version_id: str,
        active_matter_id: str | None = None,
        guard: "ClientScopeGuard | None" = None,
    ) -> DocumentVersionRecord:
        """Switch the active version pointer without modifying any stored version text."""
        target = self.get_version(document_id, version_id)
        if target is None:
            raise KeyError(f"Cannot activate missing version '{document_id}:{version_id}'")
        self._enforce_matter_scope(
            target.matter_id, document_id, active_matter_id, guard=guard, allow_public=False
        )
        with self._connect() as conn:
            conn.execute("UPDATE document_versions SET is_active = 0 WHERE document_id = ?", (document_id,))
            conn.execute(
                "UPDATE document_versions SET is_active = 1 WHERE document_id = ? AND version_id = ?",
                (document_id, version_id),
            )
        updated = self.get_version(document_id, version_id)
        assert updated is not None
        return updated

    def _row_to_record(self, row: sqlite3.Row) -> DocumentVersionRecord:
        return DocumentVersionRecord(
            document_id=row["document_id"],
            matter_id=row["matter_id"],
            version_id=row["version_id"],
            filename=row["filename"],
            source_file=row["source_file"],
            sha256=row["sha256"],
            is_active=bool(row["is_active"]),
            revision_of=row["revision_of"],
            registered_at=row["registered_at"],
            text=row["text"],
            metadata=json.loads(row["metadata_json"]),
        )

    def get_version(
        self,
        document_id: str,
        version_id: str,
        active_matter_id: str | None = None,
        guard: "ClientScopeGuard | None" = None,
    ) -> DocumentVersionRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM document_versions WHERE document_id = ? AND version_id = ?",
                (document_id, version_id),
            ).fetchone()
        if not row:
            return None
        rec = self._row_to_record(row)
        self._enforce_matter_scope(rec.matter_id, document_id, active_matter_id, guard=guard, allow_public=True)
        return rec

    def get_active_version(
        self,
        document_id: str,
        active_matter_id: str | None = None,
        guard: "ClientScopeGuard | None" = None,
    ) -> DocumentVersionRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM document_versions WHERE document_id = ? AND is_active = 1",
                (document_id,),
            ).fetchone()
        if not row:
            return None
        rec = self._row_to_record(row)
        self._enforce_matter_scope(rec.matter_id, document_id, active_matter_id, guard=guard, allow_public=True)
        return rec

    def list_versions(
        self,
        document_id: str,
        active_matter_id: str | None = None,
        guard: "ClientScopeGuard | None" = None,
    ) -> list[DocumentVersionRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM document_versions WHERE document_id = ? ORDER BY version_id ASC",
                (document_id,),
            ).fetchall()
        recs = [self._row_to_record(r) for r in rows]
        for rec in recs:
            self._enforce_matter_scope(rec.matter_id, document_id, active_matter_id, guard=guard, allow_public=True)
        return recs

    def list_matter_documents(self, active_matter_id: str) -> list[DocumentVersionRecord]:
        """List ONLY versions owned by active_matter_id."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM document_versions WHERE matter_id = ? ORDER BY document_id ASC, version_id ASC",
                (active_matter_id,),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def register_citation(
        self,
        citation_id: str,
        document_id: str,
        version_id: str,
        page: int,
        offset_start: int,
        offset_end: int,
    ) -> CitationResolution:
        """Persist a source citation anchored to an exact version and Unicode offsets."""
        rec = self.get_version(document_id, version_id)
        if rec is None:
            raise KeyError(f"Unknown version '{document_id}:{version_id}' for citation '{citation_id}'")
        quoted_text = rec.text[offset_start:offset_end]
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO citations (
                    citation_id, document_id, version_id, matter_id, page,
                    offset_start, offset_end, quoted_text, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(citation_id) DO UPDATE SET
                    offset_start = excluded.offset_start,
                    offset_end = excluded.offset_end,
                    quoted_text = excluded.quoted_text
                """,
                (citation_id, document_id, version_id, rec.matter_id, page, offset_start, offset_end, quoted_text, now),
            )
        return self.resolve_citation(citation_id)

    def resolve_citation(
        self,
        citation_id: str,
        active_matter_id: str | None = None,
        guard: "ClientScopeGuard | None" = None,
    ) -> CitationResolution:
        """Resolve a saved citation to its original version, flagging if superseded."""
        with self._connect() as conn:
            cit = conn.execute("SELECT * FROM citations WHERE citation_id = ?", (citation_id,)).fetchone()
        if cit is None:
            raise KeyError(f"Citation not found: {citation_id}")

        self._enforce_matter_scope(
            cit["matter_id"], f"citation:{citation_id}", active_matter_id, guard=guard, allow_public=True
        )
        rec = self.get_version(cit["document_id"], cit["version_id"])
        if rec is None:
            raise KeyError(f"Cited version '{cit['document_id']}:{cit['version_id']}' missing.")
        active = self.get_active_version(cit["document_id"])
        active_vid = active.version_id if active else None
        is_superseded = active_vid is not None and active_vid != rec.version_id
        notice = (
            f"Note: citation points to original {rec.version_id} ({rec.filename}); "
            f"newer active copy {active_vid} ({active.filename}) exists."
            if is_superseded and active is not None
            else None
        )
        return CitationResolution(
            document_id=rec.document_id,
            cited_version_id=rec.version_id,
            active_version_id=active_vid,
            is_superseded=is_superseded,
            superseded_notice=notice,
            matter_id=rec.matter_id,
            filename=rec.filename,
            source_file=rec.source_file,
            page=int(cit["page"]),
            offset_start=int(cit["offset_start"]),
            offset_end=int(cit["offset_end"]),
            cited_text=rec.text[int(cit["offset_start"]):int(cit["offset_end"])],
        )
