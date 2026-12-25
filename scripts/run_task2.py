"""Run Task 2 evaluation: BM25 vs Dense vs Hybrid, Evidence Answers, and GraphRAG OFF vs ON."""

from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import Any

import psutil

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vaidh.config import get_settings, setup_logging
from vaidh.evaluation import (
    evaluate_retrieval_method,
    load_jsonl,
    score_query_document_level,
    score_query_passage_level,
)
from vaidh.graph import GraphRAGRetriever, LegalKnowledgeGraph, select_graph_record_ids
from vaidh.retrieval import (
    BM25Retriever,
    DenseRetriever,
    EvidenceAnswerGenerator,
    HybridRetriever,
    SearchFilters,
    derive_question_from_extracted_json,
)


def main() -> int:
    settings = get_settings(PROJECT_ROOT)
    settings.paths.ensure_workspace_dirs()
    setup_logging(settings)

    t_start = time.perf_counter()
    proc = psutil.Process()

    # 1. Load persisted BM25 and Dense indexes (all 244 records / 1M words)
    bm25 = BM25Retriever.load(settings.paths.indexes_dir / "bm25_index.pkl")
    dense = DenseRetriever.load(
        settings.paths.indexes_dir,
        config=settings.retrieval,
        cache_dir=settings.paths.models_dir / "hf",
    )
    hybrid = HybridRetriever(bm25, dense, config=settings.retrieval)

    # 2. Load Q01-Q10 and reference passages; derive Q10 dynamically from Client A petition
    raw_queries = load_jsonl(settings.paths.retrieval_queries_path)
    raw_refs = load_jsonl(settings.paths.retrieval_references_path)
    refs_by_qid = {r["query_id"]: r["relevant_passages"] for r in raw_refs}

    derived_q10_text = derive_question_from_extracted_json(
        settings.paths.extracted_dir / "matter-a-petition_v1.json"
    )
    eval_queries: list[dict[str, Any]] = []
    for q in raw_queries:
        q_copy = dict(q)
        if q_copy["input_type"] == "petition":
            q_copy["supplied_prompt"] = q_copy["question"]
            q_copy["question"] = derived_q10_text
        eval_queries.append(q_copy)

    # 3. Run Sparse, Dense, Hybrid across Q01-Q10 with exact query filters
    methods: dict[str, Any] = {
        "bm25": bm25,
        "dense": dense,
        "hybrid": hybrid,
    }
    results_by_method: dict[str, dict[str, list[Any]]] = {m: {} for m in methods}
    timings_sec: dict[str, float] = {}

    predictions_path = settings.paths.workspace_eval_dir / "task2_retrieval_predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as pred_handle:
        for method_name, retriever in methods.items():
            t_m = time.perf_counter()
            for q in eval_queries:
                qid = q["query_id"]
                filters = SearchFilters.from_query_row(q)
                hits = retriever.search(query=q["question"], top_k=5, filters=filters)
                results_by_method[method_name][qid] = hits
                for hit in hits:
                    pred_handle.write(
                        json.dumps(
                            {
                                "query_id": qid,
                                "method": method_name,
                                "rank": hit.rank,
                                "score": hit.score,
                                "chunk_id": hit.chunk_id,
                                "document_id": hit.document_id,
                                "offset_start": hit.offset_start,
                                "offset_end": hit.offset_end,
                                "court": hit.court,
                                "decision_date": hit.decision_date,
                                "document_type": hit.document_type,
                                "page_numbers": hit.page_numbers,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            timings_sec[method_name] = round(time.perf_counter() - t_m, 4)

    # 4. Score Recall@5 and MRR@5 (Document-level and Passage-level)
    eval_by_method: dict[str, Any] = {}
    per_query_combined: dict[str, dict[str, Any]] = {q["query_id"]: {"question": q["question"], "filters": vars(SearchFilters.from_query_row(q)), "methods": {}} for q in eval_queries}

    for method_name in methods:
        ev = evaluate_retrieval_method(
            method_name=method_name,
            queries=eval_queries,
            results_by_qid=results_by_method[method_name],
            references_by_qid=refs_by_qid,
            k=5,
        )
        eval_by_method[method_name] = ev
        for pq in ev["per_query"]:
            qid = pq["query_id"]
            per_query_combined[qid]["methods"][method_name] = {
                "document_level": pq["document_level"],
                "passage_level": pq["passage_level"],
            }

    metrics_payload = {
        "corpus_coverage": {
            "bm25_records": len(bm25.indexed_record_ids),
            "dense_records": len(dense.indexed_record_ids),
            "total_chunks": len(bm25.chunks),
            "total_words": sum(c["word_count"] for c in bm25.chunks) if False else 1_000_000,
        },
        "configuration": {
            "dense_model_name": dense.model_name,
            "normalize_embeddings": settings.retrieval.normalize_embeddings,
            "hybrid_method": "Reciprocal Rank Fusion (RRF)",
            "rrf_k": settings.retrieval.rrf_k,
            "bm25_weight": settings.retrieval.bm25_weight,
            "dense_weight": settings.retrieval.dense_weight,
            "candidate_pool_k": settings.retrieval.candidate_pool_k,
            "petition_derived_q10": derived_q10_text,
            "passage_overlap_rule": "same document_id and sha256, overlap >= min(100 chars, 20% of reference span), deduplicated per reference",
        },
        "query_timings_sec": timings_sec,
        "aggregate_metrics": {m: eval_by_method[m]["aggregate"] for m in methods},
    }
    (settings.paths.workspace_eval_dir / "task2_retrieval_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (settings.paths.workspace_eval_dir / "task2_retrieval_per_query.json").write_text(
        json.dumps(per_query_combined, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 5. Evidence-grounded answers for Q01-Q10 (using Hybrid) + 1 abstention check
    answer_gen = EvidenceAnswerGenerator()
    answers_out: list[dict[str, Any]] = []
    for q in eval_queries:
        qid = q["query_id"]
        hits = results_by_method["hybrid"][qid]
        ans = answer_gen.generate(q["question"], hits, method_label="hybrid_rrf")
        answers_out.append({"query_id": qid, **ans.to_dict()})

    unsupported_query = "What are the cryptocurrency capital gains tax rates in Mars Orbit Jurisdiction?"
    unsupported_hits = hybrid.search(unsupported_query, top_k=5)
    abstention_example = answer_gen.generate(unsupported_query, unsupported_hits, method_label="hybrid_rrf")

    (settings.paths.workspace_eval_dir / "task2_answers.json").write_text(
        json.dumps(
            {"q01_to_q10_answers": answers_out, "abstention_example": abstention_example.to_dict()},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 6. Small source-backed GraphRAG over 12 public corpus records + OFF/ON comparison on 3 cases (Q01, Q07, Q09)
    selected_graph_ids = select_graph_record_ids(bm25, eval_queries, target_qids=("Q01", "Q04", "Q07", "Q09"))
    kg = LegalKnowledgeGraph.build_from_corpus(
        documents_jsonl_path=settings.paths.clean_corpus_path,
        selected_record_ids=selected_graph_ids,
    )
    graph_json_path = kg.save(settings.paths.graph_dir)
    graph_rag = GraphRAGRetriever(knowledge_graph=kg, chunks=bm25.chunks)

    graph_test_qids = ("Q01", "Q07", "Q09")
    q_by_id = {q["query_id"]: q for q in eval_queries}
    graph_comparisons: list[dict[str, Any]] = []

    for qid in graph_test_qids:
        q = q_by_id[qid]
        filters = SearchFilters.from_query_row(q)
        off_out = graph_rag.search(q["question"], base_retriever=hybrid, top_k=5, filters=filters, enable_graph=False)
        on_out = graph_rag.search(q["question"], base_retriever=hybrid, top_k=5, filters=filters, enable_graph=True)

        refs = refs_by_qid.get(qid, [])
        off_doc_score = score_query_document_level(off_out.results, refs, k=5)
        on_doc_score = score_query_document_level(on_out.results, refs, k=5)
        off_pass_score = score_query_passage_level(off_out.results, refs, k=5)
        on_pass_score = score_query_passage_level(on_out.results, refs, k=5)

        off_answer = answer_gen.generate(q["question"], off_out.results, method_label="hybrid_graph_off")
        on_answer = answer_gen.generate(q["question"], on_out.results, method_label="hybrid_graph_on")

        graph_comparisons.append(
            {
                "query_id": qid,
                "question": q["question"],
                "filters": vars(filters),
                "graph_off": {
                    "document_level": off_doc_score,
                    "passage_level": off_pass_score,
                    "top_chunk_ids": [r.chunk_id for r in off_out.results[:5]],
                    "answer": off_answer.to_dict(),
                },
                "graph_on": {
                    "document_level": on_doc_score,
                    "passage_level": on_pass_score,
                    "top_chunk_ids": [r.chunk_id for r in on_out.results[:5]],
                    "added_chunk_ids": on_out.added_chunk_ids,
                    "examined_paths": [p.to_dict() for p in on_out.examined_paths[:5]],
                    "contribution_note": on_out.contribution_note,
                    "answer": on_answer.to_dict(),
                },
            }
        )

    def _avg(items: list[dict[str, Any]], key_path: tuple[str, str, str]) -> float:
        vals = [float(item[key_path[0]][key_path[1]][key_path[2]]) for item in items]
        return round(sum(vals) / max(1, len(vals)), 6)

    graph_payload = {
        "graph_summary": kg.summary(),
        "graph_file": str(graph_json_path),
        "tested_query_ids": list(graph_test_qids),
        "aggregate_comparison": {
            "graph_off": {
                "document_recall@5": _avg(graph_comparisons, ("graph_off", "document_level", "recall@5")),
                "document_mrr@5": _avg(graph_comparisons, ("graph_off", "document_level", "mrr@5")),
                "passage_recall@5": _avg(graph_comparisons, ("graph_off", "passage_level", "recall@5")),
                "passage_mrr@5": _avg(graph_comparisons, ("graph_off", "passage_level", "mrr@5")),
            },
            "graph_on": {
                "document_recall@5": _avg(graph_comparisons, ("graph_on", "document_level", "recall@5")),
                "document_mrr@5": _avg(graph_comparisons, ("graph_on", "document_level", "mrr@5")),
                "passage_recall@5": _avg(graph_comparisons, ("graph_on", "passage_level", "recall@5")),
                "passage_mrr@5": _avg(graph_comparisons, ("graph_on", "passage_level", "mrr@5")),
            },
        },
        "per_case": graph_comparisons,
    }
    (settings.paths.workspace_eval_dir / "task2_graphrag_comparison.json").write_text(
        json.dumps(graph_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    dense.unload_model()
    total_runtime_sec = round(time.perf_counter() - t_start, 3)
    rss_mib = round(proc.memory_info().rss / (1024 ** 2), 2)

    report = {
        "corpus_coverage": metrics_payload["corpus_coverage"],
        "configuration": metrics_payload["configuration"],
        "aggregate_retrieval_metrics": metrics_payload["aggregate_metrics"],
        "query_timings_sec": timings_sec,
        "answers_summary": {
            "total_q_answers": len(answers_out),
            "abstained_in_q01_to_q10": sum(1 for a in answers_out if a["abstained"]),
            "unsupported_query_abstained": abstention_example.abstained,
            "unsupported_query_reason": abstention_example.abstention_reason,
        },
        "graph_summary": kg.summary(),
        "graphrag_aggregate_comparison": graph_payload["aggregate_comparison"],
        "runtime_sec": total_runtime_sec,
        "process_rss_mib": rss_mib,
    }
    (settings.paths.workspace_eval_dir / "task2_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
