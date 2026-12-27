"""Sparse (BM25), Dense (FAISS), Hybrid retrieval, and evidence-grounded answers (lazy exports)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vaidh.retrieval.answer_generator import CitedStatement, EvidenceAnswerGenerator, GroundedAnswer
    from vaidh.retrieval.dense import DenseRetriever
    from vaidh.retrieval.filters import RetrievalResult, SearchFilters, load_corpus_chunks, matches_filters
    from vaidh.retrieval.hybrid import HybridRetriever
    from vaidh.retrieval.petition_query import derive_question_from_extracted_json, derive_question_from_petition_text
    from vaidh.retrieval.sparse import BM25Retriever, tokenize_legal_text

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BM25Retriever": ("vaidh.retrieval.sparse", "BM25Retriever"),
    "CitedStatement": ("vaidh.retrieval.answer_generator", "CitedStatement"),
    "DenseRetriever": ("vaidh.retrieval.dense", "DenseRetriever"),
    "EvidenceAnswerGenerator": ("vaidh.retrieval.answer_generator", "EvidenceAnswerGenerator"),
    "GroundedAnswer": ("vaidh.retrieval.answer_generator", "GroundedAnswer"),
    "HybridRetriever": ("vaidh.retrieval.hybrid", "HybridRetriever"),
    "RetrievalResult": ("vaidh.retrieval.filters", "RetrievalResult"),
    "SearchFilters": ("vaidh.retrieval.filters", "SearchFilters"),
    "derive_question_from_extracted_json": ("vaidh.retrieval.petition_query", "derive_question_from_extracted_json"),
    "derive_question_from_petition_text": ("vaidh.retrieval.petition_query", "derive_question_from_petition_text"),
    "load_corpus_chunks": ("vaidh.retrieval.filters", "load_corpus_chunks"),
    "matches_filters": ("vaidh.retrieval.filters", "matches_filters"),
    "tokenize_legal_text": ("vaidh.retrieval.sparse", "tokenize_legal_text"),
}

__all__ = [
    "BM25Retriever",
    "CitedStatement",
    "DenseRetriever",
    "EvidenceAnswerGenerator",
    "GroundedAnswer",
    "HybridRetriever",
    "RetrievalResult",
    "SearchFilters",
    "derive_question_from_extracted_json",
    "derive_question_from_petition_text",
    "load_corpus_chunks",
    "matches_filters",
    "tokenize_legal_text",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
