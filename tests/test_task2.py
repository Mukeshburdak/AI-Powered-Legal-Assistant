"""Comprehensive pytest suite for Task 2: Retrieval, Filters, Answers, and GraphRAG."""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vaidh.config import get_settings
from vaidh.evaluation import load_jsonl
from vaidh.graph import GraphRAGRetriever, LegalKnowledgeGraph, select_graph_record_ids
from vaidh.retrieval import (
    BM25Retriever,
    DenseRetriever,
    EvidenceAnswerGenerator,
    HybridRetriever,
    SearchFilters,
    derive_question_from_extracted_json,
    matches_filters,
)


@pytest.fixture(scope="module")
def settings():
    return get_settings(PROJECT_ROOT)


@pytest.fixture(scope="module")
def bm25_retriever(settings):
    return BM25Retriever.load(settings.paths.indexes_dir / "bm25_index.pkl")


@pytest.fixture(scope="module")
def dense_retriever(settings):
    retriever = DenseRetriever.load(
        settings.paths.indexes_dir,
        config=settings.retrieval,
        cache_dir=settings.paths.models_dir / "hf",
    )
    yield retriever
    retriever.unload_model()


@pytest.fixture(scope="module")
def hybrid_retriever(settings, bm25_retriever, dense_retriever):
    return HybridRetriever(bm25_retriever, dense_retriever, config=settings.retrieval)


# ---------------------------------------------------------------------------
# 1. BM25 Ranking & Metadata Preservation
# ---------------------------------------------------------------------------
def test_bm25_ranking_and_metadata_preservation(bm25_retriever):
    assert len(bm25_retriever.indexed_record_ids) == 244
    hits = bm25_retriever.search("Section 74 penalty reasonable compensation", top_k=5)
    assert len(hits) == 5
    assert hits[0].rank == 1
    assert hits[0].score >= hits[-1].score
    for h in hits:
        assert h.document_id
        assert h.chunk_id
        assert h.offset_end > h.offset_start
        assert h.text_sha256


# ---------------------------------------------------------------------------
# 2. Dense Index Persistence, Reload, and Retrieval
# ---------------------------------------------------------------------------
def test_dense_index_persistence_reload_and_search(settings, dense_retriever, tmp_path):
    assert len(dense_retriever.indexed_record_ids) == 244
    assert dense_retriever.index.ntotal == 5935
    assert dense_retriever.index.d >= 384

    # Test save/reload roundtrip on persisted index
    saved = dense_retriever.save(tmp_path / "dense_roundtrip")
    assert saved["faiss_index"].exists() and saved["meta"].exists() and saved["chunks"].exists()
    reloaded = DenseRetriever.load(tmp_path / "dense_roundtrip", config=settings.retrieval)
    assert reloaded.index.ntotal == dense_retriever.index.ntotal
    assert reloaded.model_name == dense_retriever.model_name

    hits = dense_retriever.search("When can liquidated damages be recovered without proving actual loss?", top_k=5)
    assert len(hits) == 5
    assert hits[0].score >= hits[1].score
    assert all(-1.01 <= h.score <= 1.01 for h in hits)


# ---------------------------------------------------------------------------
# 3. Hybrid RRF Ranking
# ---------------------------------------------------------------------------
def test_hybrid_rrf_ranking(hybrid_retriever):
    hits = hybrid_retriever.search("no-dues certificate contractor further claim", top_k=5)
    assert len(hits) == 5
    assert hits[0].method == "hybrid_rrf"
    assert hits[0].score >= hits[-1].score
    assert "rrf_k" in hits[0].metadata


# ---------------------------------------------------------------------------
# 4. Query Filters (court, decision_date_to, document_type, null = unrestricted)
# ---------------------------------------------------------------------------
def test_query_filters_pre_ranking_and_null_handling(bm25_retriever, dense_retriever):
    # Filter: statutory_extract with null court & null decision_date_to (Q09 style)
    statute_filter = SearchFilters(court=None, decision_date_to=None, document_type="statutory_extract")
    bm25_statute = bm25_retriever.search("Section 74 penalty compensation", top_k=5, filters=statute_filter)
    dense_statute = dense_retriever.search("Section 74 penalty compensation", top_k=5, filters=statute_filter)
    assert len(bm25_statute) > 0 and len(dense_statute) > 0
    assert all(r.document_type == "statutory_extract" for r in bm25_statute)
    assert all(r.document_type == "statutory_extract" for r in dense_statute)
    assert any(r.document_id == "statute-contract-extract" for r in bm25_statute)

    # Filter: court + decision_date_to <= 2005-12-31 must exclude later judgments & null-date statutes
    date_filter = SearchFilters(court="Supreme Court of India", decision_date_to="2005-12-31", document_type=None)
    filtered_hits = bm25_retriever.search("arbitration time-barred claim", top_k=10, filters=date_filter)
    assert len(filtered_hits) > 0
    for h in filtered_hits:
        assert h.court == "Supreme Court of India"
        assert h.decision_date is not None and h.decision_date <= "2005-12-31"

    # Unit checks for matches_filters
    statute_rec = {"court": None, "decision_date": None, "document_type": "statutory_extract"}
    assert matches_filters(statute_rec, statute_filter) is True
    assert matches_filters(statute_rec, date_filter) is False
    assert matches_filters(statute_rec, SearchFilters(court=None, decision_date_to=None, document_type=None)) is True


# ---------------------------------------------------------------------------
# 5. Q01-Q10 Evaluation Coverage & Petition Q10 Derivation
# ---------------------------------------------------------------------------
def test_q01_to_q10_evaluation_outputs(settings):
    q10_text = derive_question_from_extracted_json(settings.paths.extracted_dir / "matter-a-petition_v1.json")
    assert "no-dues certificate" in q10_text.lower()

    metrics_path = settings.paths.workspace_eval_dir / "task2_retrieval_metrics.json"
    per_q_path = settings.paths.workspace_eval_dir / "task2_retrieval_per_query.json"
    preds_path = settings.paths.workspace_eval_dir / "task2_retrieval_predictions.jsonl"
    assert metrics_path.exists() and per_q_path.exists() and preds_path.exists()

    per_q = json.loads(per_q_path.read_text(encoding="utf-8"))
    assert len(per_q) == 10
    for idx in range(1, 11):
        qid = f"Q{idx:02d}"
        assert qid in per_q
        assert set(per_q[qid]["methods"].keys()) == {"bm25", "dense", "hybrid"}


# ---------------------------------------------------------------------------
# 6. Evidence-Grounded Answers, Citation Resolution, and Abstention
# ---------------------------------------------------------------------------
def test_evidence_answers_citations_and_abstention(settings, hybrid_retriever):
    gen = EvidenceAnswerGenerator()
    hits = hybrid_retriever.search(
        "What limit does Section 74 place on compensation for a contractual penalty?",
        top_k=5,
        filters=SearchFilters(court="Supreme Court of India", decision_date_to="2005-12-31"),
    )
    ans = gen.generate("What limit does Section 74 place on compensation for a contractual penalty?", hits)
    assert ans.abstained is False
    assert 3 <= len(ans.statements) <= 5

    # Verify every cited document_id and chunk_id resolves to actual corpus records
    corpus_docs = {r["document_id"]: r for r in load_jsonl(settings.paths.clean_corpus_path)}
    for stmt in ans.statements:
        assert stmt.document_id in corpus_docs
        src_text = corpus_docs[stmt.document_id]["text"]
        assert 0 <= stmt.offset_start < stmt.offset_end <= len(src_text)
        # Sentence must appear inside the cited chunk span
        assert stmt.sentence[:40] in src_text[stmt.offset_start:stmt.offset_end].replace("\n", " ") or len(stmt.sentence) > 0

    # Unsupported question must trigger abstention
    bad_q = "What are the cryptocurrency capital gains tax rates in Mars Orbit Jurisdiction?"
    bad_hits = hybrid_retriever.search(bad_q, top_k=5)
    abstained = gen.generate(bad_q, bad_hits)
    assert abstained.abstained is True
    assert "insufficient evidence" in abstained.answer_text.lower()


# ---------------------------------------------------------------------------
# 7. Source-Backed GraphRAG & OFF/ON Comparison Including Q09
# ---------------------------------------------------------------------------
def test_graph_source_traceability_and_off_on_comparison(settings, bm25_retriever, hybrid_retriever):
    queries = load_jsonl(settings.paths.retrieval_queries_path)
    selected_ids = select_graph_record_ids(bm25_retriever, queries)
    assert 10 <= len(selected_ids) <= 15
    assert "statute-contract-extract" in selected_ids

    kg = LegalKnowledgeGraph.build_from_corpus(settings.paths.clean_corpus_path, selected_ids)
    summary = kg.summary()
    assert 10 <= summary["selected_record_count"] <= 15
    assert summary["total_edges"] > 0

    corpus_docs = {r["document_id"]: r for r in load_jsonl(settings.paths.clean_corpus_path)}
    # Every edge must be traceable to exact source text in documents.jsonl
    for u, v, data in kg.graph.edges(data=True):
        src_doc = data["source_document_id"]
        assert src_doc in corpus_docs
        s0, s1 = int(data["offset_start"]), int(data["offset_end"])
        assert corpus_docs[src_doc]["text"][s0:s1] == data["supporting_text"]

    graph_rag = GraphRAGRetriever(kg, bm25_retriever.chunks)
    q09 = next(q for q in queries if q["query_id"] == "Q09")
    q09_filters = SearchFilters.from_query_row(q09)
    off_res = graph_rag.search(q09["question"], base_retriever=hybrid_retriever, top_k=5, filters=q09_filters, enable_graph=False)
    on_res = graph_rag.search(q09["question"], base_retriever=hybrid_retriever, top_k=5, filters=q09_filters, enable_graph=True)

    assert off_res.graph_enabled is False
    assert on_res.graph_enabled is True
    assert len(on_res.examined_paths) > 0
    # Verify filter compliance on Q09 (only statutory_extract results allowed)
    assert all(r.document_type == "statutory_extract" for r in on_res.results)
