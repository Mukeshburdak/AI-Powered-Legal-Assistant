"""Hybrid retrieval combining BM25 and Dense rankings via Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from dataclasses import replace

from vaidh.config.settings import RetrievalConfig
from vaidh.retrieval.dense import DenseRetriever
from vaidh.retrieval.filters import RetrievalResult, SearchFilters
from vaidh.retrieval.sparse import BM25Retriever


class HybridRetriever:
    """Fuses BM25 and Dense retrieval results with explicit Reciprocal Rank Fusion."""

    def __init__(
        self,
        sparse_retriever: BM25Retriever,
        dense_retriever: DenseRetriever,
        config: RetrievalConfig | None = None,
    ) -> None:
        self.sparse = sparse_retriever
        self.dense = dense_retriever
        self.config = config or RetrievalConfig()

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: SearchFilters | None = None,
        candidate_pool_k: int | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve candidate pools from BM25 and Dense (post-filter) and combine with RRF."""
        if not query or not query.strip() or top_k <= 0:
            return []

        pool_k = max(top_k, candidate_pool_k or self.config.candidate_pool_k)
        sparse_hits = self.sparse.search(query=query, top_k=pool_k, filters=filters)
        dense_hits = self.dense.search(query=query, top_k=pool_k, filters=filters)

        k_rrf = self.config.rrf_k
        w_s = self.config.bm25_weight
        w_d = self.config.dense_weight

        fused: dict[str, dict[str, object]] = {}
        for hit in sparse_hits:
            entry = fused.setdefault(
                hit.chunk_id,
                {"result": hit, "rrf": 0.0, "bm25_rank": None, "bm25_score": None, "dense_rank": None, "dense_score": None},
            )
            entry["rrf"] = float(entry["rrf"]) + (w_s / (k_rrf + hit.rank))
            entry["bm25_rank"] = hit.rank
            entry["bm25_score"] = hit.score

        for hit in dense_hits:
            entry = fused.setdefault(
                hit.chunk_id,
                {"result": hit, "rrf": 0.0, "bm25_rank": None, "bm25_score": None, "dense_rank": None, "dense_score": None},
            )
            entry["rrf"] = float(entry["rrf"]) + (w_d / (k_rrf + hit.rank))
            entry["dense_rank"] = hit.rank
            entry["dense_score"] = hit.score

        ranked = sorted(
            fused.values(),
            key=lambda item: (
                -float(item["rrf"]),
                min(
                    int(item["dense_rank"]) if item["dense_rank"] is not None else 10**6,
                    int(item["bm25_rank"]) if item["bm25_rank"] is not None else 10**6,
                ),
                item["result"].chunk_id,  # type: ignore[union-attr]
            ),
        )[:top_k]

        results: list[RetrievalResult] = []
        for rank_idx, item in enumerate(ranked, start=1):
            base: RetrievalResult = item["result"]  # type: ignore[assignment]
            results.append(
                replace(
                    base,
                    score=round(float(item["rrf"]), 6),
                    method="hybrid_rrf",
                    rank=rank_idx,
                    metadata={
                        "rrf_k": k_rrf,
                        "bm25_weight": w_s,
                        "dense_weight": w_d,
                        "bm25_rank": item["bm25_rank"],
                        "bm25_score": item["bm25_score"],
                        "dense_rank": item["dense_rank"],
                        "dense_score": item["dense_score"],
                    },
                )
            )
        return results
