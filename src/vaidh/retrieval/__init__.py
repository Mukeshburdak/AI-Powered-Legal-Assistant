"""Sparse (BM25), Dense (FAISS), Hybrid retrieval, and evidence-grounded answers."""

from vaidh.retrieval.answer_generator import CitedStatement, EvidenceAnswerGenerator, GroundedAnswer
from vaidh.retrieval.dense import DenseRetriever
from vaidh.retrieval.filters import RetrievalResult, SearchFilters, load_corpus_chunks, matches_filters
from vaidh.retrieval.hybrid import HybridRetriever
from vaidh.retrieval.petition_query import derive_question_from_extracted_json, derive_question_from_petition_text
from vaidh.retrieval.sparse import BM25Retriever, tokenize_legal_text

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
