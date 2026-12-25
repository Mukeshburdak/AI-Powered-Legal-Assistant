# Vaidh – System Architecture Documentation

## 1. Design Principles

1. **Zero Fabrication & Source Grounding:** Every displayed figure, legal statement, graph edge, claim decision, and meeting minute item links back to its exact `document_id`, `version_id`, page number, or Unicode character offset `[offset_start, offset_end]`. Missing fields (e.g., petition receipt date, unassigned actions, missing deadlines) remain explicitly marked as missing/not stated.
2. **Read-Only Official Data:** `Applied_AI_Student_Pack/` is strictly read-only. All chunks, indexes, models, annotations, caches, and logs live under `workspace/`.
3. **CPU-First Local Execution:** Designed for a 16-core AMD64 Windows machine with 15.34 GB RAM (~4 GB available headroom) and no CUDA GPU. All models are compact (`bge-small-en-v1.5` / `MiniLM`, `distilbert-base-uncased`) and executed locally without paid APIs.
4. **Strict Split & Client Isolation:** Evaluation splits (`public_eval`) and test sets (`Q01–Q10`, `C01–C09`) never leak into training. Client A (`matter-a`, `client_a_meeting.txt`) and Client B (`matter-b`) are strictly isolated across retrieval, verification, meetings, and caches.

---

## 2. High-Level Component Architecture

```mermaid
flowchart TB
    UI["Streamlit Frontend (app/main.py)"]
    SEC["Client Isolation & Cache Guard (vaidh.security)"]

    subgraph Ingestion ["Task 1: Document Processing"]
        PDF["Native PDF & Page Renderer (PyMuPDF / pdfplumber)"]
        OCR["English + Hindi OCR (EasyOCR)"]
        VER["Versioning & SHA-256 Deduplication"]
        NER["Hybrid NER (Rules + spaCy)"]
        CHK["Offset-Preserving Corpus Chunker"]
    end

    subgraph Search ["Task 2 & 3: Search, Graph & Reranking"]
        BM25["Sparse Index (BM25Okapi)"]
        DENSE["Dense Index (FAISS + MiniLM/BGE)"]
        HYB["Hybrid Fusion + Metadata Filter"]
        KG["Knowledge Graph (NetworkX, 10-15 records)"]
        RNK["Trained Passage Reranker (Task 3)"]
        ANS["Extractive Cited Answer Generator"]
    end

    subgraph Evidence ["Task 4: Evidence & Meetings"]
        CMP["Dynamic Payment Comparison"]
        CLM["Claim Verification Checker"]
        CLS["Contextual 12-Role Classifier (Task 4)"]
        MIN["Structured Minutes Generator"]
    end

    EVAL["Metrics, Latency & RAM Logger (vaidh.evaluation)"]

    UI --> SEC
    SEC --> Ingestion
    SEC --> Search
    SEC --> Evidence
    Ingestion --> Search
    Ingestion --> Evidence
    Search --> EVAL
    Evidence --> EVAL
    Ingestion --> EVAL
```

---

## 3. Component Breakdown

### 3.1 Document Processing (`vaidh.ingestion`)
- **PDF Extraction & OCR:**
  - Uses `PyMuPDF` (`fitz`) for native selectable text extraction and high-DPI page rendering, with `pdfplumber` available as an alternative extractor for layout verification.
  - Uses `EasyOCR` (`['en', 'hi']`, `gpu=False`) for image-only pages (`controlled_ocr_en_scan.pdf`, `controlled_ocr_hi_scan.pdf`) and corrupted native extractions, avoiding external Tesseract/Poppler OS binary dependencies.
  - Processes **only** the exact pages specified in `data/required_inputs.json` (1-indexed PDF viewer page numbers: EN Contract Act p.31, HI Contract Act p.2, controlled scans p.1, and all 5 one-page client PDFs).
- **Entity Extraction (NER):**
  - Combines deterministic legal patterns (amounts like `INR 80,000`, `Rs. 25,000/-`, dates, statute sections, case citations) with `spaCy` (`en_core_web_sm`) for person/organisation extraction, storing exact span offsets and source document/page references.
- **Document Versioning & Duplicate Detection:**
  - Computes SHA-256 hashes over raw file bytes. Identical uploads (e.g., `statute_contract_source_hi_duplicate.pdf`) are linked as aliases to the canonical `document_id` without duplicating records.
  - Maintains an explicit version registry (`document_id`, `version_id`, `is_active`, `superseded_by`). Switching Client A's active reply from `response_v1.pdf` (28 March 2026) to `response_v2.pdf` (30 March 2026) updates current comparisons while keeping `v1` accessible for historical citations with a "superseded by v2" banner.
- **Corpus Chunking:**
  - Splits all 244 records (1,000,000 words) from `data/clean_corpus/documents.jsonl` without altering supplied text, recording exact zero-based Unicode character `[offset_start, offset_end]` per chunk and preserving statutory `page_map` links.

### 3.2 Retrieval & Knowledge Graph (`vaidh.retrieval`, `vaidh.graph`)
- **BM25 Retrieval:** `rank_bm25.BM25Okapi` over legal-aware tokenized chunks covering all 244 records / 1M words.
- **Dense Vector Retrieval:** Compact 384-dim sentence embeddings (`BAAI/bge-small-en-v1.5` or `all-MiniLM-L6-v2`) indexed in `faiss-cpu` (`IndexFlatIP` on L2-normalized vectors) covering all 244 records.
- **Hybrid Search & Metadata Filtering:** Combines Sparse + Dense rankings (e.g., Reciprocal Rank Fusion) while applying query filters (`court`, `decision_date_to`, `document_type`). Null filters impose no restriction, ensuring records with missing court/date metadata (e.g., `statute-contract-extract` for Q09) are not wrongly excluded.
- **Knowledge Graph (GraphRAG):** `NetworkX` directed multigraph built over 10–15 public corpus records (judgments + statutory extract), covering three selected public cases including Q09. Every edge stores exact supporting passage offsets (`document_id`, `offset_start`, `offset_end`, `supporting_text`) and respects query filters and client isolation.
- **Cited Answer Generation:** Produces 3–5 sentence source-linked answers from top passages (including limiting/opposing passages), supporting both typed queries and Client A's petition-derived query (Q10), and explicitly stating when evidence is insufficient.

### 3.3 Passage Reranker (`vaidh.reranker`) — *Trained Component #1*
- **Dataset:** At least 60 verified `(question_id, question, passage, document_id, offsets, label, reason)` rows created strictly from `train` case families in `splits.jsonl` (>= 10 questions across >= 5 families, including hard negatives). Complete case families (>= 3 questions across >= 2 families) are held out for validation prior to training. Public evaluation cases (`Q01–Q10`) and their quoted passages are strictly excluded.
- **Model & Ablation:** Compact CPU-trainable reranker (e.g., fine-tuned compact cross-encoder vs. feature/loss ablation), selected by validation `MRR@5` (never public scores), then frozen before evaluating on the exact same `<= 20` Hybrid candidate pool per query (`Q01–Q10`) using `Recall@5` and `MRR@5`.

### 3.4 Evidence Comparison & Claim Verification (`vaidh.verification`)
- **Dynamic Comparison:** Parses Client A's selected documents at runtime (never reading `review_example.json` to populate UI) to extract `payment_status`, `amount_paid`, and `payment_date`, flagging disagreements and preserving `"missing"` for the petition's unstated receipt date.
- **Claim Verification:** Evaluates `C01–C09` (or live user claims) against cited evidence using semantic/NLI + structured field/date/attribution checks (`supported`, `unsupported`, `needs_review`), enforcing `matter_id` permissions before inspecting evidence (blocking cross-client `C07` without exposing Client B text).

### 3.5 Meeting Understanding & Minutes (`vaidh.meetings`) — *Trained Component #2*
- **Contextual Span Classifier:** Fine-tunes one compact pretrained transformer (e.g., `distilbert-base-uncased`) on the 80 `train` meetings (3,893 spans) to classify each supplied semantic span into the 12 roles from `label_schema.json`, loading full transcript context from `source_file` (preceding/following turn context).
- **Fair Baseline Comparison:** Compares the initial model (same architecture, context window, and an initialised 12-label head) vs. the fine-tuned model on the exact same 10 `public_eval` meetings (337 spans) using 12-class macro-F1 and per-class P/R/F1.
- **Minutes Generation:** Extracts structured Client A minutes (statements, decisions, required documents, actions, risks, dates) from predicted roles of `client_a_meeting.txt`, preserving `"not stated"` for missing assignees/deadlines, tracking later revisions/cancellations, and keeping tentative suggestions separate from active tasks.

### 3.6 Client Isolation, Reliability & Evaluation (`vaidh.security`, `vaidh.evaluation`)
- **Client Isolation:** Every query, transcript, generated minute, and cache lookup is scoped by `active_matter_id` (`matter-a` or `matter-b`) + `public_corpus`. Cache keys hash `(matter_id, active_doc_versions, query_or_input)` so switching clients or updating `response_v1` -> `response_v2` never serves stale or cross-client data.
- **Failure Handling:** Structured error objects trace the exact failing stage (e.g., corrupted PDF, missing model checkpoint) without fabricating results.
- **Evaluation & Telemetry:** Tracks CER, NER P/R/F1, Recall@5, MRR@5, claim accuracy & false acceptance rate, 12-class macro-F1, latency (`perf_counter`, mean/median ms), and peak/delta RAM (`psutil`, MiB).
