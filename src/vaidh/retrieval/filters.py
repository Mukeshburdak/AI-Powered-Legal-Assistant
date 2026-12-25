"""Metadata filtering and shared RetrievalResult schema for Task 2/3 retrieval."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class SearchFilters:
    """Query restrictions matching retrieval_queries.jsonl; None means no restriction."""

    court: str | None = None
    decision_date_to: str | None = None
    document_type: str | None = None
    corpus_scope: str | None = "public_corpus"

    @classmethod
    def from_query_row(cls, row: dict[str, Any]) -> "SearchFilters":
        return cls(
            court=row.get("court"),
            decision_date_to=row.get("decision_date_to"),
            document_type=row.get("document_type"),
            corpus_scope=row.get("corpus_scope", "public_corpus"),
        )


@dataclass
class RetrievalResult:
    """Unified ranked passage result returned by Sparse, Dense, Hybrid, and GraphRAG."""

    chunk_id: str
    document_id: str
    case_family_id: str
    document_type: str
    title: str
    court: str | None
    decision_date: str | None
    language: str
    split: str
    offset_start: int
    offset_end: int
    text: str
    text_sha256: str
    page_numbers: list[int]
    score: float
    method: str
    rank: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def matches_filters(record: dict[str, Any], filters: SearchFilters | None) -> bool:
    """Apply pre-ranking query filters cleanly; null filter fields impose no restriction."""
    if filters is None:
        return True

    if filters.court is not None:
        if record.get("court") != filters.court:
            return False

    if filters.document_type is not None:
        if record.get("document_type") != filters.document_type:
            return False

    if filters.decision_date_to is not None:
        rec_date = record.get("decision_date")
        if not rec_date or str(rec_date) > filters.decision_date_to:
            return False

    return True


def load_corpus_chunks(chunks_jsonl_path: Any) -> list[dict[str, Any]]:
    """Load chunk records produced by Task 1 CorpusChunker."""
    import json
    import pathlib

    path = pathlib.Path(chunks_jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"Corpus chunks file not found: {path}")
    chunks: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks
