# Vaidh – AI-Powered Legal Assistant

**IIT Kanpur Exploration Lab – Applied AI Developer Assignment**

Vaidh is a local, open-source, CPU-executable AI legal assistant built to help lawyers:
1. Extract, OCR, version, deduplicate, and inspect PDFs and statutory/case corpora with exact source links.
2. Search the 244-record (1,000,000-word) legal library via Sparse (BM25), Dense (FAISS), Hybrid, and GraphRAG (NetworkX) retrieval, with cited short answers.
3. Train and ablate a passage relevance reranker on checked case-family-isolated training pairs (`>= 60` pairs) and evaluate on `Recall@5` and `MRR@5`.
4. Dynamically compare conflicting client payment claims, verify citations (`supported` / `unsupported` / `needs_review`), fine-tune a 12-role contextual legal-meeting classifier, and generate source-linked meeting minutes.
5. Enforce strict client isolation (`matter-a` vs `matter-b`), document version lineage (`v1` vs `v2`), failure diagnostics, and latency/RAM benchmarking.

---

## Repository Layout

- `Applied_AI_Student_Pack/` — Official read-only assignment dataset and instructions (never modified or overwritten).
- `app/` — Streamlit frontend (`app/main.py`, to be implemented).
- `src/vaidh/` — Modular Python package covering all core components:
  - `config/` — Paths, schema definitions, runtime configuration.
  - `ingestion/` — Native PDF extraction, OCR, NER, chunking, versioning, duplicate detection.
  - `retrieval/` — BM25 index, FAISS dense index, metadata filtering, Hybrid fusion.
  - `graph/` — Source-backed NetworkX knowledge graph (10–15 public records).
  - `reranker/` — Task 3 dataset management, training, ablation, and scoring.
  - `verification/` — Dynamic payment field comparison and claim verification.
  - `meetings/` — Task 4 contextual 12-role span classifier and minutes generator.
  - `security/` — Client isolation guard and client/version-scoped cache keys.
  - `evaluation/` — Metric calculators (CER, NER P/R/F1, Recall@5, MRR@5, Macro-F1, accuracy/FAR, latency/RAM).
- `scripts/` — Reproducible CLI scripts (including `scripts/check_environment.py`).
- `tests/` — Automated unit and scenario verification tests.
- `docs/ARCHITECTURE.md` — Complete system architecture and design decisions.
- `workspace/` — Generated runtime artifacts (`annotations/`, `indexes/`, `models/`, `logs/`, `cache/`).

---

## Environment Setup (Windows PowerShell, Python 3.12 CPU-Only)

> **Important:** Use **Python 3.12** (NOT Python 3.15 pre-release) so PyTorch, FAISS, PyMuPDF, Transformers, and EasyOCR install cleanly from prebuilt CPU wheels on Windows.

### 1. Create the Virtual Environment

```powershell
C:\Users\acer\AppData\Local\Programs\Python\Python312\python.exe -m venv .venv
```

### 2. Activate the Virtual Environment (Windows PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
```

Confirm you are using Python 3.12 inside `.venv`:

```powershell
python --version
# Expected: Python 3.12.x
```

### 3. Install Dependencies (CPU-Only, No CUDA)

Install CPU-only `torch` and `torchvision` **first** so downstream libraries (`sentence-transformers`, `transformers`, `easyocr`) do not download large CUDA wheels:

```powershell
python -m pip install --upgrade pip
python -m pip install "torch>=2.2.0,<3.0.0" torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

### 4. Install spaCy English Model

```powershell
python -m spacy download en_core_web_sm
```

### 5. Verify the Installation

Run the environment verification script (uses lazy loading so large OCR/Transformer weights are not downloaded unnecessarily):

```powershell
python scripts/check_environment.py
```

Optional: to also test initializing `EasyOCR` in CPU mode (downloads English detection/recognition weights to `~/.EasyOCR/model/`):

```powershell
python scripts/check_environment.py --init-easyocr
```

---

## Troubleshooting

- **PowerShell blocks `Activate.ps1` (`running scripts is disabled on this system`):**
  Run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once in PowerShell, or invoke `.venv\Scripts\python.exe` directly without activating.
- **Wrong Python version (`Python 3.15.0` picked up):**
  System `PATH` may point to Python 3.15. Always create `.venv` with the full Python 3.12 path above and verify `python -c "import sys; print(sys.executable)"` points inside `.venv`.
- **Accidental CUDA PyTorch download / large disk usage:**
  Verify `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` prints a `+cpu` version and `False`. If CUDA wheels were installed, run `pip uninstall -y torch torchvision` and reinstall with `--index-url https://download.pytorch.org/whl/cpu`.
- **Low Available RAM (~4 GB free):**
  Close unused browser tabs/applications before training or running dense indexing. Models (`EasyOCR`, embeddings, reranker, meeting classifier) are loaded lazily on demand rather than all at startup.
- **`en_core_web_sm` download fails behind a proxy or network hiccup:**
  Retry `python -m spacy download en_core_web_sm`, or install directly via pip from the spaCy wheel URL matching your installed `spacy` version.

---

## Task 1 & Task 2 Commands (Windows PowerShell)

All commands assume `.venv` is activated (or run `.venv\Scripts\python.exe` directly):

### Run Task 1 Document Processing Pipeline
```powershell
python scripts/run_task1.py
```

### Build / Rebuild Retrieval Indexes (BM25 + Dense FAISS over all 244 records)
```powershell
python scripts/build_indexes.py
```

### Run Task 2 Evaluation & GraphRAG Comparisons (Q01–Q10, Answers, GraphRAG OFF/ON)
```powershell
python scripts/run_task2.py
```

### Run Automated Tests (Tasks 1, 2, 3 & 4)
```powershell
python -m pytest -v tests
```

### Task 3: Relevance Dataset, Reranker Ablation, Training, and Fixed-Pool Evaluation
```powershell
# Build & validate the 80 checked relevance pairs + train/validation manifests
python scripts/run_task3.py --dataset-only

# Run full Task 3 pipeline: validation ablation (with vs without hard negatives),
# freeze both final checkpoints, generate <=20-candidate Hybrid pools, and score Q01-Q10
python scripts/run_task3.py

# Run Task 3 verification tests only
python -m pytest -v tests/test_task3.py
```

### Task 4: Client Comparison, Claim Verification, Meeting Role Classifier & Minutes
```powershell
# Run full Task 4 pipeline: Client A dynamic comparison, C01-C09 verification,
# 12-role meeting classifier training (dev-selected), public_eval comparison, and Client A minutes
python scripts/run_task4.py

# Re-run Task 4 evaluation and minutes generation reusing saved meeting checkpoints
python scripts/run_task4.py --skip-training

### Run Task 4 & Integrity Audit Verification
All private client matter documents live under `Applied_AI_Student_Pack/data/matters/matter-a/` and `Applied_AI_Student_Pack/data/matters/matter-b/` (`data/matters/matter-a/` and `data/matters/matter-b/` relative to `Applied_AI_Student_Pack/`).

```powershell
# Run Task 4 verification and isolation tests only
python -m pytest -v tests/test_task4.py
```

- **Security Audit Log:** Blocked cross-matter requests (e.g., `C07`) are recorded in `workspace/logs/security_audit.jsonl` without exposing foreign document IDs, offsets, or text in Client A outputs (`workspace/evaluation/task4_claim_predictions.jsonl` and `workspace/evaluation/task4_report.json`).
- **Task 2 vs Task 3 Hybrid `document_recall@5` Reconciliation Note (`0.85` vs `1.00`):** Original `task2_report.json` (`0.85`) and `task3_report.json` (`1.00`) are preserved unmodified. In Task 2, `hybrid.search(top_k=5)` passed 5 chunks into `score_query_document_level`, yielding `Q02=0.0` and `Q10=0.5` (`doc_R@5=0.85`, `doc_MRR@5=0.833333`). In Task 3, passing the full 20-chunk `hybrid_baseline` pool allowed `score_query_document_level` (which deduplicates `document_id` before taking the top 5 unique documents) to include `Q02` chunk #7 (`sc-7e4e483983b04ca5`) and `Q10` chunk #9 (`sc-efbf193a24e75f12`), raising `doc_R@5` to `1.00` (`doc_MRR@5=0.858333`). Evaluating Task 3 predictions strictly on top-5 chunks reproduces `0.85` for `hybrid_baseline` and `0.95` for all rerankers (`doc_MRR@5=0.90` pretrained, `0.95` fine-tuned); `passage_recall@5` (`0.60`) and `passage_mrr@5` (`0.60`) are identical under both reports because `score_query_passage_level` slices `results[:5]`. See `workspace/evaluation/task4_final_audit.md` for full details.

---

## Task 5: Production Readiness, Isolation, Optimization, Failure Recovery & Streamlit App

### Launch the Streamlit Application
```powershell
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

### Run Task 5 Benchmark, Verification Suite & All Tests
```powershell
# Reproducible dense cache & Q01-Q10 before/after latency/RAM benchmark
.\.venv\Scripts\python.exe scripts/benchmark_task5.py

# Full Task 5 verification (isolation, v2 activation, benchmark, failure simulation & reports)
.\.venv\Scripts\python.exe scripts/run_task5.py

# Full pytest regression suite (Tasks 1-5)
.\.venv\Scripts\python.exe -m pytest -v tests
```

### Where Artifacts Live
- **Supplied Assignment Dataset Placement:** Extract/place the official assignment pack at `Applied_AI_Student_Pack/data/` (containing `clean_corpus/`, `raw_pdfs/`, `matters/`, `meetings/`, `evaluation/`, `references/`, `required_inputs.json`, `document_manifest.json`).
- **Evaluation Reports & Submission Docs:** `workspace/evaluation/` (`task1_report.json` through `task5_final_report.md`, `pre_submission_verification.md`, `task5_benchmark_results.json`) and `docs/` (`final_technical_report.md`, `handwritten_answers_reference.md`, `demo_video_script.md`, `submission_checklist.md`).
- **Logs:** `workspace/logs/security_audit.jsonl`, `workspace/logs/failure_recovery.jsonl`, `workspace/logs/vaidh.log`
- **Model Checkpoints & Caches:** Included frozen checkpoints under `workspace/models/` (`reranker_with_hard_neg/`, `reranker_without_hard_neg/`, `meeting_classifier_initial/`, `meeting_classifier_finetuned/`); prebuilt retrieval/SQLite indexes under `workspace/indexes/` (`bm25_index.pkl`, `dense_faiss.index`, `document_versions.sqlite`); validated dense cache under `workspace/cache/public_shared/dense_faiss_cache/`.

### Model Reproduction, Preparation Time & Resetting the Demo
- **Hardware & Timing Notes (CPU-only, ~4 GB free RAM):** Base Hugging Face weights (`BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`, `sentence-transformers/all-MiniLM-L6-v2`) and EasyOCR weights download lazily on first uncached run (~`700 MiB` total). Observed preparation durations on 8C/16T CPU: Task 1 OCR + chunking `~2 min`, Task 2 index build `~15.4 min` (`922.85 s` uncached dense encode vs `0.2466 s` validated cache load), Task 3 ablation + frozen training `~6.1 min`, Task 4 meeting classifier fine-tuning `~35.8 min`.
- **Reproduce Checkpoints & Evaluations:** Run `python scripts/run_task1.py`, `python scripts/build_indexes.py`, `python scripts/run_task2.py`, `python scripts/run_task3.py`, `python scripts/run_task4.py`, and `python scripts/run_task5.py`.
- **Reset Demo State:** Remove client query caches under `workspace/cache/matter-a/` and `workspace/cache/matter-b/`, then run `python scripts/run_task5.py --skip-benchmark` to restore `response_v2.pdf` as active, regenerate sanitized `C07`, and clear/re-record baseline security & failure logs.
- **Reused Libraries, AI Assistance & Limitations:** Built on `pymupdf`, `easyocr`, `spacy` (`en_core_web_sm`), `rank-bm25`, `faiss-cpu`, `networkx`, `torch` (`+cpu`), `transformers`, `sentence-transformers`, `scikit-learn`, `psutil`, and `streamlit`, with AI coding assistance for implementation, refactoring, and verification. Known limitations include degraded Hindi OCR (`0.1006` raw CER on `controlled-ocr-hi`), heuristic template bounds in claim verification and meeting action parsing, application-layer (non-OS) client isolation, and Chrome remote-debugging unavailability during automated browser smoke checks (`AppTest` + HTTP health verified). See `workspace/evaluation/task5_performance_report.md` and `docs/final_technical_report.md`.

---

## Production Phase 1: Multi-User FastAPI Backend & PostgreSQL Architecture

Vaidh now includes an isolated multi-user backend layer alongside the preserved IITK demo Streamlit workspace (`app/main.py` and Tasks 1–5 pipelines remain intact):

1. **Configure Environment Variables**
   Copy `.env.example` to `.env` (never commit `.env` or real secrets) and configure `VAIDH_DATABASE_URL`, `VAIDH_SESSION_SECRET`, and `VAIDH_ENV`:
   - PostgreSQL example: `postgresql+psycopg://<user>:<password>@<host>:5432/vaidh`
   - Local development SQLite fallback: `sqlite+pysqlite:///workspace/vaidh_dev.sqlite3`
   - Demo isolation flag: `VAIDH_DEMO_MODE=false` in production (set `true` only when explicitly demonstrating the IITK demo workspace).

2. **Run Database Migrations (Alembic)**
   ```powershell
   .\.venv\Scripts\python.exe -m alembic upgrade head
   ```
   Offline PostgreSQL DDL inspection:
   ```powershell
   .\.venv\Scripts\python.exe -m alembic upgrade head --sql
   ```

3. **Start the Multi-User FastAPI Service (Single-Worker Deployment Constraint)**
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn --factory vaidh.api.app:create_app --host 127.0.0.1 --port 8000 --workers 1
   ```
   Health check: `GET http://127.0.0.1:8000/healthz`

   **Supported Production Deployment Constraints (Phase 1.1):**
   - **Single Uvicorn Worker Only (`--workers 1`):** Authentication rate limiting (`SlidingWindowRateLimiter`) is process-local in memory. Running multiple workers (`--workers > 1`) or horizontally scaled containers is **not supported** until Redis or API-gateway throttling is added.
   - **HTTPS Reverse Proxy Required:** Terminate TLS at an upstream reverse proxy (Nginx/Envoy/ALB), keep `VAIDH_ENV=production` and `VAIDH_COOKIE_SECURE=true`, and set explicit `VAIDH_CORS_ORIGINS` (wildcards `*` are rejected).
   - **Trusted Proxy Header Handling:** Configure `VAIDH_TRUSTED_PROXIES` with exact upstream proxy IPs/CIDRs (default empty ignores `X-Forwarded-For`). The edge reverse proxy must overwrite/strip client-supplied `X-Forwarded-For` headers (or reliably append the peer address) before forwarding.
   - **No Direct Public Ingress to Uvicorn:** Bind Uvicorn to `127.0.0.1:8000` (or firewall-restricted internal interface) so attackers cannot bypass the reverse proxy.

4. **Run All Tests (Tasks 1–5 + Phase 1 Auth/Authz/Isolation)**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v tests
   ```

---

## Project Status

- **Stage 1–7 (Done):** Complete implementation and verification of Tasks 1–5, privacy/integrity audits, Streamlit demo app (`app/main.py`), passing regression tests, 2-page technical report, handwritten Q&A reference, demo recording script, and submission Code ZIP.
- **Production Phase 1 (Done):** Multi-user FastAPI backend (`src/vaidh/api/`), SQLAlchemy 2.0 PostgreSQL/SQLite schema (`src/vaidh/db/`), Alembic migrations (`alembic/`), Argon2id password hashing (`src/vaidh/security/passwords.py`), HMAC-SHA256 session tokens (`src/vaidh/security/sessions.py`), backend-enforced `(user_id, organization_id, matter_id)` authorization (`src/vaidh/security/authz.py`), dynamic `MatterScopedCache` scopes, and `.env.example`.
- **Remaining Candidate Actions:** Record the 3–4 minute demo video (`docs/demo_video_script.md`), handwrite and scan the 10 answers (`docs/handwritten_answers_reference.md`) into one PDF, and upload the three links via the official Google Form before **25 December 2026, 11:00 AM IST**.
