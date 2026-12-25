# Task 5 Pre-Submission Verification Report

**Verification Date:** 2026-12-25  
**Scope:** Task 5 performance report audit, live Streamlit startup & workflow smoke verification, final dataset/versioning/isolation consistency checks, and complete Task 1–5 `pytest` run.  
**Invariants Preserved:** Original dataset files untouched (`132 / 132` SHA-256 matches); Task 2 & Task 3 reports and checkpoints unaltered; no packaging or demo video started.

---

## 1. Performance Report Audit (`benchmark_task5.py`, `task5_benchmark_results.json`, `task5_performance_report.md`)

- **Same Corpus & Config Verified:** Inspected `scripts/benchmark_task5.py` and `workspace/evaluation/task5_benchmark_results.json` — before and after runs evaluate **Dense FAISS Retrieval ONLY** (`BAAI/bge-small-en-v1.5`, `top_k=5`, normalized cosine similarity via `IndexFlatIP`, `encode_batch_size=32`) over the exact Task 2 `244`-record / `5,935`-chunk (~1M-word) public corpus, `Q01–Q10` queries/filters, and reference passages (`Document R@5 = 1.0`, `MRR@5 = 0.883333`; `Passage R@5 = 0.75`, `MRR@5 = 0.558333`).
- **Clarifications Applied to `scripts/run_task5.py` & `workspace/evaluation/task5_performance_report.md`:**
  1. Explicitly labeled quality metrics as **Dense Retrieval (`BAAI/bge-small-en-v1.5`, `top_k=5`)** (separate from Task 2 Hybrid/BM25).
  2. Separated all five timings cleanly: offline full rebuild (`922.8548 s`), cold unvalidated index load (`0.1989 s` / `198.927 ms`), validated atomic cache load (`0.2466 s` / `246.6 ms`), cold Q01–Q10 (`n=10`, mean `118.681 ms`, median `82.715 ms`), warm-model uncached Q01–Q10 (`n=10`, mean `92.481 ms`, median `88.189 ms`), and repeat `public_shared` query-result cache hits (`n=10`, mean `17.399 ms`, median `17.413 ms`). Explicitly flagged `query_warm_only_q02_to_q10` as a non-comparable `n=9` slice.
  3. Clarified `rss_mib` (`635.86` rebuild → `596.42` cold search → `600.62` warm/cached search) vs Windows `peak_wset_mib` (`1044.98 MiB` cumulative process-lifetime peak working set inherited from the initial 5,935-chunk encoding step inside the same Python process).
  4. Explicitly documented what the repeat query cache caches: serialized top-k `RetrievalResult` JSON payloads stored in `MatterScopedCache` under `public_shared` keyed by `index_cache_key + model_name + query + top_k + filters` (not raw query vectors).
  5. Removed any conflation of rebuild avoidance (`3742.31x` compares offline `922.8548 s` rebuild vs `0.2466 s` validated disk load) with per-query latency (`118.681 ms` → `92.481 ms` = `1.28x` mean from eliminating Q01's cold model load; `5.32x` mean on exact repeat query-result cache hits).

---

## 2. Streamlit Startup, HTTP Health & Workflow Verification

- **Live Browser Status (Honest Reporting):** Real Google Chrome UI interaction via `chrome_devtools` MCP was **unavailable** (`Could not find DevToolsActivePort for chrome at C:\Users\acer\AppData\Local\Google\Chrome\User Data\DevToolsActivePort`). No interactive Chrome browser click-through occurred.
- **Live HTTP Server & Health Probe:** Started `.venv\Scripts\python.exe -m streamlit run app/main.py --server.headless true --server.port 8504 --server.address 127.0.0.1`:
  - `GET http://127.0.0.1:8504/_stcore/health` → **`200 ok`**
  - `GET http://127.0.0.1:8504/` → **`200`** (`2,943` bytes HTML, Streamlit root confirmed; server terminated cleanly afterward).
- **Automated `streamlit.testing.v1.AppTest` 10-Workflow Verification:**
  Executed `AppTest.from_file("app/main.py")` across workflows 1–10 with **0 uncaught exceptions**:
  - **Workflow 1:** App loaded with 7 tabs (`1. Document Ingestion & OCR` through `7. Audit & Performance`), explicit `matter-a` sidebar selector, and `Artifact Readiness`.
  - **Workflow 2 (Tab 2 Search):** Clicked `btn_search` → returned cited Grounded Answer (`Section 74 ...`) and Top-5 Passages.
  - **Workflow 3 (Tab 3 GraphRAG):** Clicked `btn_graph` → returned `"GraphRAG examined 29 path(s) and surfaced 12 additional filter-compliant source passage(s)."`
  - **Workflow 4 (Tab 4 Reranking):** Selected `Frozen Fine-Tuned (With Hard Negatives)` and clicked `btn_rerank` → loaded checkpoint from `workspace/models/reranker_with_hard_neg` cleanly and displayed Top-5 comparison.
  - **Workflow 5 (Tab 5 Client A):** Listed Client A docs; clicked `btn_matter_qa`, `btn_cmp_a`, and `btn_claims` → `C07` returned `unsupported`, `cited_document_id=None`, `"Cross-matter evidence was blocked by client isolation; no eligible Client A evidence supported the claim."`
  - **Workflow 6 & 7 (Switch to `matter-b`):** Switched `active_matter_selector` to `matter-b` → cleared `matter_state_qa`, `matter_state_cmp`, `matter_state_claims` from session state; `btn_matter_qa` returned `private_note.pdf` & `response.pdf` (`160000`, `2026-04-07`, `B-LOTUS-963`) excluding `A-CEDAR-741`; Tab 6 rendered `"Access Denied: Meeting isolation enforced: 'matter-b' cannot access meeting 'matter-a-meeting'"` and logged `ui_meeting_tab_blocked`.
  - **Workflow 8 & 9 (Switch back to `matter-a`, Minutes & Audit):** Switched back to `matter-a`; Tab 6 rendered minutes (missing assignees/deadlines preserved as `"Not stated"`); Tab 7 displayed `response_v2.pdf` active, pinned `v1` citation (`28 March 2026`, `is_superseded=True`), `v2` citation (`30 March 2026`), `security_audit.jsonl`, and `task5_benchmark_results.json`.
  - **Workflow 10 (Tab 7 Failure Simulation):** Clicked `btn_fail_sim` → returned `3` scenarios (`FS01`, `FS02`, `FS03`), `all_recovered=True`.
- **Not Verified in UI:** Tab 1 (`1. Document Ingestion & OCR`) uploaded-PDF button click (`btn_ingest`) was not clicked inside `AppTest` (ingestion/OCR is verified in `tests/test_task1.py`), and visual CSS layout in a real Chrome viewport was not inspected due to the unavailable `DevToolsActivePort`.

---

## 3. Errors Found & Fixes Made During Pre-Submission Verification

1. **Slow Eager ML Imports in `app/main.py` (`32.73 s` → `3.375 s`):** Top-level imports of `easyocr`, `torch`, `transformers`, and `sklearn` slowed Streamlit page startup to `32.73 s`. Moved heavy module imports inside cached loaders/button callbacks in `app/main.py`, cutting import time to `3.375 s` and initial `AppTest.run()` to `6.39 s`.
2. **Tab 4 Q10 Question Display (`app/main.py`):** Updated Tab 4 to display the petition-derived Q10 question stored in `task3_fixed_candidate_pools.jsonl` rather than the raw prompt string in `retrieval_queries.jsonl`.
3. **Streamlit Deprecation & Arrow Serialization Warnings (`app/main.py`):** Replaced `use_container_width=True` with `width="stretch"` and cast mixed `int`/`str` comparison values (`petition_value`, `response_v2_value`, `v1_value`, `v2_value`) to `str` for clean PyArrow rendering.

---

## 4. Final Consistency & Dataset Integrity Checks

- **Active Version (`document_versions.sqlite`):** `matter-a-response` → `v2` (`response_v2.pdf`, `30 March 2026`, `is_active=1`).
- **Pinned `v1` Citation (`cit-matter-a-response-v1-payment`):** Resolves to `v1` (`'It states that INR 480,000 was paid on\n28 March 2026.'`, `is_superseded=True`).
- **C07 Sanitization (`task4_claim_predictions.jsonl`):** `verdict="unsupported"`, `cited_document_id=None`, `offset_start=None`, `"Cross-matter evidence was blocked by client isolation; no eligible Client A evidence supported the claim."`
- **Client B Leak Scan across Client A Artifacts & Caches:** Checked `task4_claim_predictions.jsonl`, `task4_client_a_comparison.json`, `client_a_meeting_minutes.json`, `task4_report.json`, `task5_versioning_results.json`, and `workspace/cache/matter-a/` → `[]` (**0 leaks**); blocked cross-matter events recorded cleanly in `workspace/logs/security_audit.jsonl` (6 structured entries verified after latest test run).
- **Original Assignment Dataset Integrity:** Checked all **132** files in `Applied_AI_Student_Pack/file_manifest.json` → **0 SHA-256 checksum mismatches**.

---

## 5. Complete Test Suite Result

Ran `.venv\Scripts\python.exe -m pytest -v tests` after all final code edits:
- **Result:** **`35 passed, 0 failed, 0 skipped`** in `199.74s` (`0:03:19`).
  *(Note: An earlier chained sandbox run hit a transient Windows `_swigfaiss` DLL initialization error under `faulthandler`; standalone `python -c "import faiss"` confirmed `FAISS OK: 1.16.1`, and the subsequent full `pytest -v tests` run passed all `35 / 35` tests cleanly.)*

---

## 6. Remaining Limitations
- Chrome DevTools UI click-through could not run on this session because Chrome remote debugging (`DevToolsActivePort`) was unavailable; live verification relies on HTTP `/_stcore/health` + `/` probes and headless `streamlit.testing.v1.AppTest`.
- Tab 1 `btn_ingest` OCR upload flow and visual styling require manual spot-checking in Chrome when recording the 3–4 minute demo video.
- Isolation guarantees apply within `vaidh` services, caches, SQLite `VersionManager`, and Streamlit session state rather than OS-level filesystem permissions.
