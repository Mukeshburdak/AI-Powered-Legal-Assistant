# Task 5 — Optimization Benchmark, Scaling & GPU Impact Report

## 1. Environment, Scope & Measurement Methodology
- **Evaluated Retrieval Configuration:** Dense FAISS Retrieval ONLY (`BAAI/bge-small-en-v1.5`, `top_k=5`, normalized cosine similarity via `IndexFlatIP`, `encode_batch_size=32`); same Task 2 `244`-record / `5,935`-chunk (~1,000,000-word) public corpus, Q01–Q10 queries/filters, and reference passages.
- **OS:** `Windows-11-10.0.26300-SP0`
- **CPU:** `AMD64 Family 23 Model 104 Stepping 1, AuthenticAMD` (`8` physical / `16` logical cores)
- **System RAM:** `15.34 GiB` | **CUDA Available:** `False` (`2.16.0+cpu`)
- **Memory Measurement Method:** `psutil.Process().memory_info() -> rss_mib and Windows peak_wset_mib`. **Important:** `rss_mib` is captured at the end of each measured stage, whereas Windows `peak_wset_mib` (`1044.98 MiB`) is the **cumulative process-lifetime peak working set** reached during the initial 5,935-chunk encoding phase and inherited by later stages in the same Python process.
- **Public Cache Key:** `5e2175c50f74bd8b...` (hashes `corpus_chunks.jsonl` SHA-256 + `model_name` + `dimension` + `normalize_embeddings` + `encode_batch_size`).

## 2. Before vs After Optimization (Dense Retrieval Only, Same Corpus, Q01–Q10 & References)

### Index Build vs Validated Cache Load (Separated from Query Latency)
| Stage | Time | Stage End RSS (MiB) | Cumulative Process Peak WSet (MiB) | What Happened |
| :--- | ---: | ---: | ---: | :--- |
| **Before:** Uncached Full Corpus Build (`force_rebuild=True`) | `922.8548 s` | `635.86` | `1044.98` | Offline CPU encoding of all 5,935 chunks + atomic FAISS build |
| **Before:** Cold Unvalidated FAISS Index Load | `0.1989 s` (`198.927 ms`) | — | — | `faiss.read_index` + JSONL load without SHA-256 checksum validation |
| **After:** Validated Content-Addressed Atomic Cache Load | `0.2466 s` (`246.6 ms`) | `600.62` | `1044.98` | Verifies SHA-256 of index+chunks+cache_key+public_only (`3742.31x` faster than offline rebuild; compares rebuild avoidance, not query latency) |

### Q01–Q10 Dense Query Search Latency & Retrieval Quality
| Mode & Sample Set | Mean (ms) | Median (ms) | Total (ms) | Stage End RSS / Cumul. Peak WSet (MiB) | Doc R@5 | Doc MRR@5 | Pass R@5 | Pass MRR@5 |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| **Before: Cold Q01–Q10 (`n=10`, Q01 includes lazy model load `441.377 ms`)** | `118.681` | `82.715` | `1186.809` | `596.42 / 1044.98` | `1.0` | `0.883333` | `0.75` | `0.558333` |
| **Before: Warm Subset Q02–Q10 only (`n=9`, non-comparable 9-query slice)** | `82.826` | `82.699` | `745.432` | `—` | `—` | `—` | `—` | `—` |
| **After: Validated Cache + Pre-Warmed Uncached Q01–Q10 (`n=10`, prewarm `282.635 ms`)** | `92.481` | `88.189` | `924.814` | `600.62 / 1044.98` | `1.0` | `0.883333` | `0.75` | `0.558333` |
| **After: Repeat Query-Result Cache Hits Q01–Q10 (`n=10`, serialized `RetrievalResult` top-k payloads in `MatterScopedCache/public_shared`)** | `17.399` | `17.413` | `173.991` | `600.62 / 1044.98` | `1.0` | `0.883333` | `0.75` | `0.558333` |

### Fair Interpretation of Speedups (No Conflation Across Operations)
- **Offline Build Avoidance vs Query Latency:** The `3742.31x` ratio compares *full offline 5,935-chunk corpus encoding* (`922.8548 s`) against *validated persistent FAISS index load* (`0.2466 s`). When comparing **disk index loading** alone, validated SHA-256 verification adds ~48 ms overhead over unvalidated `read_index` (`246.6 ms` vs `198.927 ms`).
- **Uncached Q01–Q10 Query Search (`n=10`):** Eliminating Q01's cold lazy-load (`441.377 ms`) via pre-warming (`282.635 ms` once before queries) reduces `n=10` mean query latency from `118.681 ms` to `92.481 ms` (`1.28x`), while per-query uncached median latency remains effectively unchanged (`82.715 ms` vs `88.189 ms`) because live CPU query encoding (~`86–95 ms`) runs in both modes.
- **What the Repeat Query Cache Actually Caches:** `DenseRetriever.search_cached` stores serialized top-k `RetrievalResult` JSON payloads (not raw embedding vectors) in `MatterScopedCache` under `public_shared`, keyed by `index_cache_key + model_name + query + top_k + filters`. On exact repeated `n=10` queries, this avoids query encoding + FAISS scoring and reduces mean latency from `92.481 ms` to `17.399 ms` (`5.32x` faster than warm uncached queries).
- **Quality Preservation:** Dense `Document Recall@5 = 1.0`, `Document MRR@5 = 0.883333`, `Passage Recall@5 = 0.75`, `Passage MRR@5 = 0.558333` are identical across all three `n=10` runs (and match Task 2 Dense baseline).

## 3. Scaling & GPU Impact Analysis (Measured Facts vs Estimates)
- **Measured Facts at Current Scale (244 records / 5,935 chunks / ~1M words):**
  - Full uncached corpus dense encoding (`922.8548 s`) dominates CPU cost; validated atomic cache loading cuts index preparation to `0.2466 s` with identical Dense retrieval quality (`Doc R@5 = 1.0`, `Pass R@5 = 0.75`).
  - On Q01–Q10, first-query lazy model load creates a skewed cold-start spike (reflected in Before mean `118.681 ms` vs median `82.715 ms`); keeping the model loaded after validated cache load stabilizes per-query CPU latency to `92.481 ms` mean (`88.189 ms` median), and `public_shared` query-result cache hits run at `17.399 ms` mean.
- **What Becomes Expensive as Corpus Grows Beyond 244 Docs / 1M Words (Estimates):**
  - *10x–100x Corpus (~60k–600k chunks):* Full uncached dense encoding scales roughly linearly in chunk count (`O(N)` transformer forward passes → ~tens of minutes to hours on CPU), making incremental/chunk-level delta caching necessary rather than full re-encoding.
  - *FAISS Memory & Search:* At `384`-d `float32`, raw vectors take ~`1.5 KiB/chunk` (`~8.7 MiB` for 5,935 chunks; estimated `~88 MiB` at 60k chunks, `~880 MiB` at 600k chunks). Linear `IndexFlatIP` scan stays sub-millisecond–low-millisecond up to ~10k–50k vectors but grows `O(N*d)` thereafter, motivating `IndexIVFFlat` or `HNSW` (not yet implemented).
  - *BM25 & Pickle Size:* Tokenizing and holding a large Python `BM25Okapi` index + JSONL chunk strings in RAM scales linearly with corpus words and increases cold startup RSS.
- **What a GPU Accelerates vs What It Does Not:**
  - *GPU Accelerates:* Batched dense corpus embedding (`DenseRetriever.build_from_chunks_jsonl`), cross-encoder reranking (`Task 3` `ms-marco-MiniLM-L-6-v2` over 20+ candidates), and contextual meeting-role transformer fine-tuning (`Task 4` `all-MiniLM-L6-v2`, which took `2145.985 s` on CPU).
  - *GPU Does Not Materially Accelerate:* PyMuPDF PDF parsing, regex entity/amount/date extraction, SQLite version/citation queries, BM25 inverted-index scoring, `MatterScopedCache` disk JSON lookups, or single-query `IndexFlatIP` over 5,935 vectors (where CPU–GPU transfer overhead rivals compute time).
- **Why CPU-Only Is Usable Here & Practical Next Steps (Not Yet Implemented):**
  - With compact MiniLM/BGE-small backbones (~22M–33M params), quantized `float32` 5,935-vector FAISS (`<10 MiB` vectors), and lazy model loading + atomic persistent caching, peak RSS stays well within a 4 GB free-RAM laptop budget.
  - Next scaling steps if corpus grows: (1) incremental per-document vector upsert/delete keyed by `document_id + sha256`, (2) `faiss.IndexHNSWFlat` or `IVFPQ` above ~50k chunks, and (3) optional batched GPU worker for offline index/training jobs.
