"""SHA-256 byte-level duplicate detection without deleting or overwriting files."""

from __future__ import annotations

import hashlib
import json
import pathlib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


def compute_sha256(file_path: pathlib.Path | str, chunk_bytes: int = 65536) -> str:
    """Compute hex SHA-256 digest of a file in streaming chunks."""
    path = pathlib.Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Cannot hash missing file: {path}")
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_bytes)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()


@dataclass
class FileAlias:
    """A registered filename/path sharing an exact SHA-256 byte identity."""

    filename: str
    source_file: str
    document_id: str | None
    registered_at: str


@dataclass
class DuplicateCheckResult:
    """Outcome of registering a file in DuplicateRegistry."""

    sha256: str
    byte_size: int
    is_duplicate: bool
    canonical_filename: str
    canonical_source_file: str
    current_filename: str
    current_source_file: str
    all_aliases: list[FileAlias] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["all_aliases"] = [asdict(a) for a in self.all_aliases]
        return data


class DuplicateRegistry:
    """In-memory and JSON-persisted registry tracking exact SHA-256 byte duplicates."""

    def __init__(self, registry_path: pathlib.Path | None = None, relative_to: pathlib.Path | None = None) -> None:
        self.registry_path = registry_path
        self.relative_to = relative_to
        self._by_hash: dict[str, dict[str, Any]] = {}
        if registry_path and registry_path.exists():
            self._load()

    def _rel_path(self, file_path: pathlib.Path) -> str:
        if self.relative_to is not None:
            try:
                return file_path.resolve().relative_to(self.relative_to.resolve()).as_posix()
            except ValueError:
                pass
        return file_path.as_posix()

    def _load(self) -> None:
        if self.registry_path and self.registry_path.exists():
            raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
            self._by_hash = raw.get("hashes", {})

    def save(self) -> None:
        if self.registry_path is None:
            return
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"hashes": self._by_hash}
        self.registry_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def register_file(self, file_path: pathlib.Path | str, document_id: str | None = None) -> DuplicateCheckResult:
        """Register a file by SHA-256; never deletes or overwrites original files."""
        path = pathlib.Path(file_path)
        sha256 = compute_sha256(path)
        byte_size = path.stat().st_size
        rel = self._rel_path(path)
        now = datetime.now(timezone.utc).isoformat()

        if sha256 not in self._by_hash:
            self._by_hash[sha256] = {
                "sha256": sha256,
                "byte_size": byte_size,
                "canonical_filename": path.name,
                "canonical_source_file": rel,
                "aliases": [
                    {
                        "filename": path.name,
                        "source_file": rel,
                        "document_id": document_id,
                        "registered_at": now,
                    }
                ],
            }
            is_duplicate = False
        else:
            entry = self._by_hash[sha256]
            existing_sources = {a["source_file"] for a in entry["aliases"]}
            if rel not in existing_sources:
                entry["aliases"].append(
                    {
                        "filename": path.name,
                        "source_file": rel,
                        "document_id": document_id,
                        "registered_at": now,
                    }
                )
            is_duplicate = len(entry["aliases"]) > 1

        entry = self._by_hash[sha256]
        aliases = [FileAlias(**a) for a in entry["aliases"]]
        self.save()

        return DuplicateCheckResult(
            sha256=sha256,
            byte_size=entry["byte_size"],
            is_duplicate=is_duplicate,
            canonical_filename=entry["canonical_filename"],
            canonical_source_file=entry["canonical_source_file"],
            current_filename=path.name,
            current_source_file=rel,
            all_aliases=aliases,
        )

    def get_duplicates(self) -> list[dict[str, Any]]:
        """Return all SHA-256 groups that have more than one registered filename/path."""
        return [entry for entry in self._by_hash.values() if len(entry["aliases"]) > 1]
