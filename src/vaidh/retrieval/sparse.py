"""Sparse BM25 retrieval over the 244-record legal corpus with pre-ranking filters."""

from __future__ import annotations

import logging
import pathlib
import pickle
import re
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from vaidh.retrieval.filters import RetrievalResult, SearchFilters, load_corpus_chunks, matches_filters

logger = logging.getLogger("vaidh.retrieval.sparse")

LEGAL_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
        "been", "have", "has", "had", "into", "upon", "such", "shall", "may", "can",
        "could", "would", "should", "which", "where", "when", "what", "who", "whom",
        "their", "there", "these", "those", "than", "then", "also", "only", "under",
        "being", "between", "about", "after", "before", "above", "below",
    }
)

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-/][a-z0-9]+)*")


def tokenize_legal_text(text: str) -> list[str]:
    """Normalize and tokenize legal text while preserving section numbers and citations."""
    lowered = text.lower()
    # Normalize "s. 74" / "sec. 74" -> "section 74" for lexical alignment
    lowered = re.sub(r"\b(?:sec|secs|s)\.\s*(\d+)", r"section \1", lowered)
    tokens = TOKEN_RE.findall(lowered)
    return [tok for tok in tokens if len(tok) > 1 or tok.isdigit() if tok not in LEGAL_STOPWORDS]


class BM25Retriever:
    """BM25Okapi retriever with disk persistence and strict pre-ranking metadata filtering."""

    def __init__(self, chunks: list[dict[str, Any]], bm25: BM25Okapi | None = None) -> None:
        self.chunks = chunks
        if bm25 is not None:
            self.bm25 = bm25
        else:
            tokenized_corpus = [tokenize_legal_text(c["text"]) for c in chunks]
            self.bm25 = BM25Okapi(tokenized_corpus)

        self.indexed_record_ids = {c["document_id"] for c in chunks}

    @classmethod
    def from_chunks_jsonl(cls, chunks_jsonl_path: pathlib.Path | str) -> "BM25Retriever":
        chunks = load_corpus_chunks(chunks_jsonl_path)
        logger.info("Building BM25 index over %d chunks...", len(chunks))
        return cls(chunks=chunks)

    def save(self, index_path: pathlib.Path | str) -> pathlib.Path:
        path = pathlib.Path(index_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump({"chunks": self.chunks, "bm25": self.bm25}, handle, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Saved BM25 index to %s", path)
        return path

    @classmethod
    def load(cls, index_path: pathlib.Path | str) -> "BM25Retriever":
        path = pathlib.Path(index_path)
        if not path.exists():
            raise FileNotFoundError(f"BM25 index not found: {path}")
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        return cls(chunks=payload["chunks"], bm25=payload["bm25"])

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: SearchFilters | None = None,
    ) -> list[RetrievalResult]:
        """Score filter-eligible chunks with BM25 and return top_k ranked results."""
        if not query or not query.strip() or top_k <= 0:
            return []

        eligible_indices = [i for i, chunk in enumerate(self.chunks) if matches_filters(chunk, filters)]
        if not eligible_indices:
            return []

        q_tokens = tokenize_legal_text(query)
        if not q_tokens:
            return []

        all_scores = np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float64)
        eligible_arr = np.asarray(eligible_indices, dtype=np.int64)
        eligible_scores = all_scores[eligible_arr]

        # Sort eligible indices descending by BM25 score (stable tie-break by index)
        order = np.argsort(-eligible_scores, kind="mergesort")[:top_k]

        results: list[RetrievalResult] = []
        for rank_idx, pos in enumerate(order, start=1):
            chunk_idx = int(eligible_arr[pos])
            score = float(eligible_scores[pos])
            c = self.chunks[chunk_idx]
            results.append(
                RetrievalResult(
                    chunk_id=c["chunk_id"],
                    document_id=c["document_id"],
                    case_family_id=c["case_family_id"],
                    document_type=c["document_type"],
                    title=c.get("title", ""),
                    court=c.get("court"),
                    decision_date=c.get("decision_date"),
                    language=c.get("language", "en"),
                    split=c.get("split", "unknown"),
                    offset_start=int(c["offset_start"]),
                    offset_end=int(c["offset_end"]),
                    text=c["text"],
                    text_sha256=c["text_sha256"],
                    page_numbers=list(c.get("page_numbers", [])),
                    score=round(score, 6),
                    method="bm25",
                    rank=rank_idx,
                    metadata={"query_tokens": q_tokens},
                )
            )
        return results
