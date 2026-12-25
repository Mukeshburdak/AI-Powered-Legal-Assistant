"""Build and persist BM25 and Dense FAISS indexes over all 244 corpus records."""

from __future__ import annotations

import json
import pathlib
import sys
import time

import psutil

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vaidh.config import get_settings, setup_logging
from vaidh.retrieval import BM25Retriever, DenseRetriever


def main() -> int:
    settings = get_settings(PROJECT_ROOT)
    settings.paths.ensure_workspace_dirs()
    setup_logging(settings)

    chunks_path = settings.paths.indexes_dir / "corpus_chunks.jsonl"
    proc = psutil.Process()

    t0 = time.perf_counter()
    bm25 = BM25Retriever.from_chunks_jsonl(chunks_path)
    bm25_path = bm25.save(settings.paths.indexes_dir / "bm25_index.pkl")
    bm25_time = round(time.perf_counter() - t0, 3)

    t1 = time.perf_counter()
    dense = DenseRetriever.build_from_chunks_jsonl(
        chunks_jsonl_path=chunks_path,
        config=settings.retrieval,
        cache_dir=settings.paths.models_dir / "hf",
    )
    dense_paths = dense.save(settings.paths.indexes_dir)
    dense_time = round(time.perf_counter() - t1, 3)
    peak_rss_mib = round(proc.memory_info().rss / (1024 ** 2), 2)
    dense.unload_model()

    summary = {
        "chunks_count": len(bm25.chunks),
        "bm25_indexed_records": len(bm25.indexed_record_ids),
        "dense_indexed_records": len(dense.indexed_record_ids),
        "dense_model_name": dense.model_name,
        "faiss_ntotal": int(dense.index.ntotal),
        "faiss_dimension": int(dense.index.d),
        "bm25_build_sec": bm25_time,
        "dense_build_sec": dense_time,
        "process_rss_mib": peak_rss_mib,
        "bm25_index_path": str(bm25_path),
        "dense_faiss_path": str(dense_paths["faiss_index"]),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
