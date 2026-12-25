"""Reproducible Task 5 benchmark: Uncached vs Validated Persistent Cache + Matter-Scoped Query Cache."""

from __future__ import annotations

import gc
import json
import pathlib
import platform
import statistics
import sys
import time
from typing import Any

import faiss
import psutil
import torch

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vaidh.config import get_settings, setup_logging
from vaidh.evaluation import evaluate_retrieval_method, load_jsonl
from vaidh.retrieval import DenseRetriever, SearchFilters, derive_question_from_extracted_json
from vaidh.security import MatterScopedCache, ClientScopeGuard


def _memory_snapshot(proc: psutil.Process) -> dict[str, float]:
    mem = proc.memory_info()
    rss_mib = round(mem.rss / (1024 ** 2), 2)
    peak_wset = getattr(mem, "peak_wset", mem.rss)
    return {
        "rss_mib": rss_mib,
        "peak_wset_mib": round(peak_wset / (1024 ** 2), 2),
    }


def _load_q01_to_q10(settings) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    raw_queries = load_jsonl(settings.paths.retrieval_queries_path)
    raw_refs = load_jsonl(settings.paths.retrieval_references_path)
    refs_by_qid = {r["query_id"]: r["relevant_passages"] for r in raw_refs}
    derived_q10 = derive_question_from_extracted_json(settings.paths.extracted_dir / "matter-a-petition_v1.json")

    eval_queries: list[dict[str, Any]] = []
    for q in raw_queries:
        q_copy = dict(q)
        if q_copy["input_type"] == "petition":
            q_copy["supplied_prompt"] = q_copy["question"]
            q_copy["question"] = derived_q10
        eval_queries.append(q_copy)
    return eval_queries, refs_by_qid


def run_dense_optimization_benchmark(settings=None) -> dict[str, Any]:
    settings = settings or get_settings(PROJECT_ROOT)
    settings.paths.ensure_workspace_dirs()
    setup_logging(settings)

    proc = psutil.Process()
    eval_queries, refs_by_qid = _load_q01_to_q10(settings)
    chunks_path = settings.paths.indexes_dir / "corpus_chunks.jsonl"
    cache_index_dir = settings.paths.cache_dir / "public_shared" / "dense_faiss_cache"
    hf_cache = settings.paths.models_dir / "hf"

    env_info = {
        "os": platform.platform(),
        "processor": platform.processor(),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "total_system_ram_gib": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "faiss_version": getattr(faiss, "__version__", "installed"),
        "memory_measurement_method": "psutil.Process().memory_info() -> rss_mib and Windows peak_wset_mib",
    }

    # -----------------------------------------------------------------------
    # 1. BEFORE OPTIMIZATION: Full uncached rebuild from 244-record corpus_chunks.jsonl
    # -----------------------------------------------------------------------
    t_build0 = time.perf_counter()
    before_retriever, before_cache_status = DenseRetriever.load_or_build_cached(
        index_dir=cache_index_dir,
        chunks_jsonl_path=chunks_path,
        config=settings.retrieval,
        cache_dir=hf_cache,
        force_rebuild=True,
    )
    before_build_sec = round(time.perf_counter() - t_build0, 4)
    before_build_mem = _memory_snapshot(proc)
    cache_key = before_cache_status["cache_key"]
    # Unload embedding model so query stage accurately reflects cold lazy-load + search
    before_retriever.unload_model()
    del before_retriever
    gc.collect()

    t_cold_load0 = time.perf_counter()
    before_loaded = DenseRetriever.load(
        index_dir=cache_index_dir,
        config=settings.retrieval,
        cache_dir=hf_cache,
        validate_integrity=False,
    )
    before_index_load_ms = round((time.perf_counter() - t_cold_load0) * 1000.0, 3)

    before_latencies_ms: list[float] = []
    before_results: dict[str, list[Any]] = {}
    for q in eval_queries:
        qid = q["query_id"]
        filters = SearchFilters.from_query_row(q)
        tq0 = time.perf_counter()
        hits = before_loaded.search(q["question"], top_k=5, filters=filters)
        before_latencies_ms.append(round((time.perf_counter() - tq0) * 1000.0, 3))
        before_results[qid] = hits
    before_search_mem = _memory_snapshot(proc)
    before_eval = evaluate_retrieval_method(
        method_name="dense_before_uncached",
        queries=eval_queries,
        results_by_qid=before_results,
        references_by_qid=refs_by_qid,
        k=5,
    )
    before_loaded.unload_model()
    del before_loaded
    gc.collect()

    # -----------------------------------------------------------------------
    # 2. AFTER OPTIMIZATION: Content-addressed validated atomic cache load + prewarmed/cached search
    # -----------------------------------------------------------------------
    t_opt_load0 = time.perf_counter()
    after_retriever, after_cache_status = DenseRetriever.load_or_build_cached(
        index_dir=cache_index_dir,
        chunks_jsonl_path=chunks_path,
        config=settings.retrieval,
        cache_dir=hf_cache,
        force_rebuild=False,
    )
    after_cache_load_sec = round(time.perf_counter() - t_opt_load0, 4)
    after_cache_load_ms = round(after_cache_load_sec * 1000.0, 3)
    assert after_cache_status["status"] == "cache_hit", f"Expected cache_hit, got {after_cache_status}"

    # Pre-load embedding model once outside request loop (serving warm-model state)
    t_warm_model0 = time.perf_counter()
    _ = after_retriever._get_model()
    model_warm_ms = round((time.perf_counter() - t_warm_model0) * 1000.0, 3)

    guard = ClientScopeGuard(settings)
    scoped_cache = MatterScopedCache(settings.paths.cache_dir, guard=guard)

    # 2a. Warm-model uncached Q01-Q10 query search (populating public_shared cache)
    # First clear any prior public_dense_search entries so this pass truly runs model inference
    pub_cache_dir = settings.paths.cache_dir / "public_shared"
    for f in pub_cache_dir.glob("*.json"):
        f.unlink()

    after_warm_latencies_ms: list[float] = []
    after_warm_results: dict[str, list[Any]] = {}
    for q in eval_queries:
        qid = q["query_id"]
        filters = SearchFilters.from_query_row(q)
        tq0 = time.perf_counter()
        hits, cache_hit = after_retriever.search_cached(
            q["question"],
            top_k=5,
            filters=filters,
            query_cache=scoped_cache,
            active_matter_id="public_shared",
            cache_key=cache_key,
        )
        assert cache_hit is False
        after_warm_latencies_ms.append(round((time.perf_counter() - tq0) * 1000.0, 3))
        after_warm_results[qid] = hits
    after_warm_mem = _memory_snapshot(proc)

    # 2b. Repeat Q01-Q10 query search hitting validated public_shared cache
    after_cached_hit_latencies_ms: list[float] = []
    after_cached_hit_results: dict[str, list[Any]] = {}
    for q in eval_queries:
        qid = q["query_id"]
        filters = SearchFilters.from_query_row(q)
        tq0 = time.perf_counter()
        hits, cache_hit = after_retriever.search_cached(
            q["question"],
            top_k=5,
            filters=filters,
            query_cache=scoped_cache,
            active_matter_id="public_shared",
            cache_key=cache_key,
        )
        assert cache_hit is True
        after_cached_hit_latencies_ms.append(round((time.perf_counter() - tq0) * 1000.0, 3))
        after_cached_hit_results[qid] = hits
    after_cached_hit_mem = _memory_snapshot(proc)

    after_warm_eval = evaluate_retrieval_method(
        method_name="dense_after_warm_model",
        queries=eval_queries,
        results_by_qid=after_warm_results,
        references_by_qid=refs_by_qid,
        k=5,
    )
    after_hit_eval = evaluate_retrieval_method(
        method_name="dense_after_query_cache_hit",
        queries=eval_queries,
        results_by_qid=after_cached_hit_results,
        references_by_qid=refs_by_qid,
        k=5,
    )

    total_chunks = len(after_retriever.chunks)
    total_records = len(after_retriever.indexed_record_ids)
    after_retriever.unload_model()

    def _stats(vals: list[float]) -> dict[str, float]:
        return {
            "per_query_ms": vals,
            "total_ms": round(sum(vals), 3),
            "mean_ms": round(statistics.mean(vals), 3),
            "median_ms": round(statistics.median(vals), 3),
            "min_ms": round(min(vals), 3),
            "max_ms": round(max(vals), 3),
        }

    index_speedup = round(before_build_sec / max(0.0001, after_cache_load_sec), 2)
    report = {
        "environment": env_info,
        "corpus": {
            "indexed_records": total_records,
            "total_chunks": total_chunks,
            "word_count_approx": 1_000_000,
            "model_name": settings.retrieval.dense_model_name,
            "cache_key": cache_key,
            "cache_dir": str(cache_index_dir),
            "query_count": len(eval_queries),
        },
        "before_optimization": {
            "index_build_mode": "full_uncached_encode_from_corpus_chunks (force_rebuild=True)",
            "index_build_sec": before_build_sec,
            "cold_index_load_ms": before_index_load_ms,
            "index_build_memory": before_build_mem,
            "query_stage_note": "Cold lazy-load on Q01 + live CPU inference on Q02-Q10",
            "query_latency": _stats(before_latencies_ms),
            "query_warm_only_q02_to_q10": _stats(before_latencies_ms[1:]),
            "query_memory": before_search_mem,
            "quality": before_eval["aggregate"],
        },
        "after_optimization": {
            "index_load_mode": "validated_content_addressed_atomic_cache_hit (SHA-256 + dim + public_only)",
            "validated_cache_load_sec": after_cache_load_sec,
            "validated_cache_load_ms": after_cache_load_ms,
            "index_build_vs_cache_load_speedup_x": index_speedup,
            "model_prewarm_ms": model_warm_ms,
            "warm_model_uncached_queries": {
                "query_latency": _stats(after_warm_latencies_ms),
                "memory": after_warm_mem,
                "quality": after_warm_eval["aggregate"],
            },
            "repeat_query_cache_hit": {
                "query_latency": _stats(after_cached_hit_latencies_ms),
                "memory": after_cached_hit_mem,
                "quality": after_hit_eval["aggregate"],
            },
        },
    }

    out_path = settings.paths.workspace_eval_dir / "task5_benchmark_results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_dense_optimization_benchmark()
    print(json.dumps(res, indent=2))
