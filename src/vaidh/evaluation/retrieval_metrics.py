"""Retrieval evaluation metrics (Recall@5 and MRR@5) following Assignment Page 10 rules."""

from __future__ import annotations

import json
import pathlib
from typing import Any

from vaidh.retrieval.filters import RetrievalResult


def load_jsonl(path: pathlib.Path | str) -> list[dict[str, Any]]:
    file_path = pathlib.Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"JSONL file not found: {file_path}")
    rows: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _overlap_chars(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def is_passage_match(
    result: RetrievalResult,
    ref_passage: dict[str, Any],
    min_overlap_chars: int = 100,
    min_ref_fraction: float = 0.2,
) -> bool:
    """Check whether a retrieved chunk matches a reference passage under fixed overlap rules."""
    if result.document_id != ref_passage["document_id"]:
        return False
    if "text_sha256" in ref_passage and result.text_sha256 != ref_passage["text_sha256"]:
        return False
    ref_start = int(ref_passage["offset_start"])
    ref_end = int(ref_passage["offset_end"])
    ref_len = max(1, ref_end - ref_start)
    overlap = _overlap_chars(result.offset_start, result.offset_end, ref_start, ref_end)
    threshold = min(min_overlap_chars, max(1, int(ref_len * min_ref_fraction)))
    return overlap >= threshold


def score_query_document_level(
    results: list[RetrievalResult],
    relevant_passages: list[dict[str, Any]],
    k: int = 5,
) -> dict[str, Any]:
    """Document-level Recall@k and MRR@k: deduplicates document_id before taking top k."""
    known_doc_ids = {p["document_id"] for p in relevant_passages}
    dedup_docs: list[str] = []
    for res in results:
        if res.document_id not in dedup_docs:
            dedup_docs.append(res.document_id)
        if len(dedup_docs) >= k:
            break

    hits = [doc_id for doc_id in dedup_docs if doc_id in known_doc_ids]
    recall_at_k = (len(hits) / len(known_doc_ids)) if known_doc_ids else 0.0

    mrr_at_k = 0.0
    first_hit_rank: int | None = None
    for idx, doc_id in enumerate(dedup_docs, start=1):
        if doc_id in known_doc_ids:
            mrr_at_k = 1.0 / idx
            first_hit_rank = idx
            break

    return {
        "known_relevant_doc_ids": sorted(known_doc_ids),
        "top_k_dedup_doc_ids": dedup_docs,
        "matched_doc_ids": hits,
        "first_hit_rank": first_hit_rank,
        f"recall@{k}": round(recall_at_k, 6),
        f"mrr@{k}": round(mrr_at_k, 6),
    }


def score_query_passage_level(
    results: list[RetrievalResult],
    relevant_passages: list[dict[str, Any]],
    k: int = 5,
    min_overlap_chars: int = 100,
    min_ref_fraction: float = 0.2,
) -> dict[str, Any]:
    """Passage-level Recall@k and MRR@k: counts each reference at most once within top k."""
    top_k_results = results[:k]
    matched_ref_indices: set[int] = set()
    first_hit_rank: int | None = None

    for rank_idx, res in enumerate(top_k_results, start=1):
        for ref_idx, ref_p in enumerate(relevant_passages):
            if is_passage_match(res, ref_p, min_overlap_chars=min_overlap_chars, min_ref_fraction=min_ref_fraction):
                matched_ref_indices.add(ref_idx)
                if first_hit_rank is None:
                    first_hit_rank = rank_idx

    recall_at_k = (len(matched_ref_indices) / len(relevant_passages)) if relevant_passages else 0.0
    mrr_at_k = (1.0 / first_hit_rank) if first_hit_rank is not None else 0.0

    return {
        "num_reference_passages": len(relevant_passages),
        "matched_reference_count": len(matched_ref_indices),
        "first_hit_rank": first_hit_rank,
        f"recall@{k}": round(recall_at_k, 6),
        f"mrr@{k}": round(mrr_at_k, 6),
    }


def evaluate_retrieval_method(
    method_name: str,
    queries: list[dict[str, Any]],
    results_by_qid: dict[str, list[RetrievalResult]],
    references_by_qid: dict[str, list[dict[str, Any]]],
    k: int = 5,
) -> dict[str, Any]:
    """Compute per-query and aggregate Recall@5 and MRR@5 (document and passage levels)."""
    per_query: list[dict[str, Any]] = []
    doc_recalls: list[float] = []
    doc_mrrs: list[float] = []
    pass_recalls: list[float] = []
    pass_mrrs: list[float] = []

    for q in queries:
        qid = q["query_id"]
        res_list = results_by_qid.get(qid, [])
        refs = references_by_qid.get(qid, [])

        doc_scores = score_query_document_level(res_list, refs, k=k)
        pass_scores = score_query_passage_level(res_list, refs, k=k)

        doc_recalls.append(doc_scores[f"recall@{k}"])
        doc_mrrs.append(doc_scores[f"mrr@{k}"])
        pass_recalls.append(pass_scores[f"recall@{k}"])
        pass_mrrs.append(pass_scores[f"mrr@{k}"])

        per_query.append(
            {
                "query_id": qid,
                "method": method_name,
                "document_level": doc_scores,
                "passage_level": pass_scores,
            }
        )

    n = max(1, len(per_query))
    return {
        "method": method_name,
        "num_queries": len(per_query),
        "aggregate": {
            f"document_recall@{k}": round(sum(doc_recalls) / n, 6),
            f"document_mrr@{k}": round(sum(doc_mrrs) / n, 6),
            f"passage_recall@{k}": round(sum(pass_recalls) / n, 6),
            f"passage_mrr@{k}": round(sum(pass_mrrs) / n, 6),
        },
        "per_query": per_query,
    }
