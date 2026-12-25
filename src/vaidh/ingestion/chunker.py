"""Offset-preserving deterministic chunker for the 244-record legal corpus."""

from __future__ import annotations

import json
import logging
import pathlib
from dataclasses import asdict, dataclass
from typing import Any

from vaidh.config.settings import ChunkConfig

logger = logging.getLogger("vaidh.ingestion.chunker")


@dataclass(frozen=True)
class TextChunk:
    """Corpus passage chunk anchored to exact Unicode code-point offsets."""

    chunk_id: str
    document_id: str
    case_family_id: str
    document_type: str
    title: str
    court: str | None
    decision_date: str | None
    language: str
    split: str
    chunk_index: int
    offset_start: int
    offset_end: int
    text: str
    word_count: int
    text_sha256: str
    page_numbers: list[int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _pages_for_span(page_map: list[dict[str, Any]], start: int, end: int) -> list[int]:
    pages: list[int] = []
    for entry in page_map:
        p_start = int(entry["offset_start"])
        p_end = int(entry["offset_end"])
        if start < p_end and end > p_start:
            pages.append(int(entry["page"]))
    return pages


def _snap_end(text: str, start: int, target_end: int, text_len: int, snap_window: int) -> int:
    if target_end >= text_len:
        return text_len

    search_lo = max(start + 1, target_end - snap_window)
    search_hi = min(text_len, target_end + snap_window // 2)

    # Prefer paragraph break, then sentence boundary, then whitespace
    para_idx = text.rfind("\n\n", search_lo, search_hi)
    if para_idx != -1 and para_idx > start:
        return para_idx + 2

    for sep in (". ", ".\n", "; ", "\n", " "):
        idx = text.rfind(sep, search_lo, search_hi)
        if idx != -1 and idx > start:
            return idx + len(sep)

    return target_end


def _snap_start(text: str, raw_start: int, text_len: int) -> int:
    if raw_start <= 0 or raw_start >= text_len:
        return max(0, raw_start)
    # If landing inside a word, move forward to the next whitespace/newline boundary if nearby
    if not text[raw_start - 1].isspace() and not text[raw_start].isspace():
        ws = text.find(" ", raw_start, min(text_len, raw_start + 80))
        if ws != -1:
            return ws + 1
    return raw_start


def chunk_document_text(
    document: dict[str, Any],
    split: str,
    config: ChunkConfig | None = None,
) -> list[TextChunk]:
    """Deterministically chunk one canonical corpus record while preserving exact Unicode offsets."""
    cfg = config or ChunkConfig()
    text: str = document["text"]
    text_len = len(text)
    if text_len == 0:
        return []

    page_map = document.get("page_map") or []
    chunks: list[TextChunk] = []
    start = 0
    chunk_idx = 0

    while start < text_len:
        raw_end = min(text_len, start + cfg.chunk_size)
        end = _snap_end(text, start, raw_end, text_len, cfg.boundary_snap_window)
        if end <= start:
            end = raw_end

        # Merge tiny trailing tail into previous chunk if below min_chunk_chars
        if text_len - end > 0 and text_len - end < cfg.min_chunk_chars and end < text_len:
            end = text_len

        span_text = text[start:end]
        if span_text.strip():
            chunks.append(
                TextChunk(
                    chunk_id=f"{document['document_id']}__c{chunk_idx:04d}",
                    document_id=document["document_id"],
                    case_family_id=document["case_family_id"],
                    document_type=document["document_type"],
                    title=document.get("title") or "",
                    court=document.get("court"),
                    decision_date=document.get("decision_date"),
                    language=document.get("language", "en"),
                    split=split,
                    chunk_index=chunk_idx,
                    offset_start=start,
                    offset_end=end,
                    text=span_text,
                    word_count=len(span_text.split()),
                    text_sha256=document["text_sha256"],
                    page_numbers=_pages_for_span(page_map, start, end),
                )
            )
            chunk_idx += 1

        if end >= text_len:
            break

        next_start = _snap_start(text, max(start + 1, end - cfg.chunk_overlap), text_len)
        if next_start <= start:
            next_start = max(start + 1, end - cfg.chunk_overlap)
        start = next_start

    return chunks


class CorpusChunker:
    """Chunks all 244 canonical corpus records and verifies exact offset reconstruction."""

    def __init__(self, config: ChunkConfig | None = None) -> None:
        self.config = config or ChunkConfig()

    def load_splits(self, splits_path: pathlib.Path) -> dict[str, str]:
        splits: dict[str, str] = {}
        with splits_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    splits[row["document_id"]] = row["split"]
        return splits

    def chunk_corpus(
        self,
        documents_path: pathlib.Path,
        splits_path: pathlib.Path,
        output_jsonl_path: pathlib.Path | None = None,
    ) -> dict[str, Any]:
        """Chunk every record in documents.jsonl and verify 100% span reconstruction."""
        if not documents_path.exists():
            raise FileNotFoundError(f"Corpus documents file not found: {documents_path}")
        if not splits_path.exists():
            raise FileNotFoundError(f"Corpus splits file not found: {splits_path}")

        split_map = self.load_splits(splits_path)
        all_chunks: list[TextChunk] = []
        record_count = 0
        total_source_words = 0
        mismatches = 0

        if output_jsonl_path is not None:
            output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            out_handle = output_jsonl_path.open("w", encoding="utf-8")
        else:
            out_handle = None

        try:
            with documents_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    doc = json.loads(line)
                    record_count += 1
                    total_source_words += len(doc["text"].split())
                    split = split_map.get(doc["document_id"], "unknown")
                    doc_chunks = chunk_document_text(doc, split=split, config=self.config)

                    # Strict Unicode slice verification against canonical source text
                    src_text = doc["text"]
                    for chunk in doc_chunks:
                        if src_text[chunk.offset_start:chunk.offset_end] != chunk.text:
                            mismatches += 1
                        if out_handle is not None:
                            out_handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
                    all_chunks.extend(doc_chunks)
        finally:
            if out_handle is not None:
                out_handle.close()

        summary = {
            "records_processed": record_count,
            "total_source_words": total_source_words,
            "total_chunks": len(all_chunks),
            "offset_reconstruction_mismatches": mismatches,
            "chunk_size": self.config.chunk_size,
            "chunk_overlap": self.config.chunk_overlap,
            "output_path": str(output_jsonl_path) if output_jsonl_path else None,
        }
        logger.info("Chunked %d corpus records into %d chunks (mismatches=%d)", record_count, len(all_chunks), mismatches)
        return {"summary": summary, "chunks": all_chunks}
