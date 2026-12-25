# Task 4 Final Integrity and Privacy Audit

**Audit Date:** 2026-12-24  
**Scope:** Task 4 privacy/isolation, dataset path consistency, offset/field grounding, metric verification, and Task 2 vs Task 3 Hybrid `document_recall@5` reconciliation.  
**Invariants Preserved:** No original dataset files were renamed or moved; no Task 1–3 reports or checkpoints were overwritten or retrained; Task 5 has not started.

---

## 1. C07 Cross-Matter Isolation & Reporting Fix

- **Finding Before Fix:** `C07` (`"Matter A's bank payment was INR 160,000 on 7 April 2026."`) was correctly blocked (`verdict: "unsupported"`, `evidence_from_correct_matter: false`), but `workspace/evaluation/task4_claim_predictions.jsonl` previously exposed `cited_document_id: "matter-b-note"`, `cited_version_id: "v1"`, offsets `[295, 391]`, and `'matter-b'` in `explanation`.
- **Remediation Implemented:**
  - `src/vaidh/security/isolation.py` (`ClientScopeGuard.record_security_audit`, `reset_security_audit_log`): records every blocked cross-matter attempt in `workspace/logs/security_audit.jsonl` (`event_type: "cross_matter_access_blocked"`, `outcome: "blocked"`, `active_matter_id: "matter-a"`, `requested_document_id: "matter-b-note"`, `requested_version_id: "v1"`, `resource_matter_id: "matter-b"`, `claim_id: "C07"`), **without** storing any Client B passage text.
  - `src/vaidh/verification/claim_checker.py` (`ClaimVerifier.verify_claim`): returns a sanitized prediction for Client A: `cited_document_id: null`, `cited_version_id: null`, `offset_start: null`, `offset_end: null`, `supporting_evidence: null`, `contradicting_evidence: null`, and `explanation: "Cross-matter evidence was blocked by client isolation; no eligible Client A evidence supported the claim."`
  - `scripts/run_task4.py`: regenerated `task4_claim_predictions.jsonl`, `task4_claim_metrics.json`, and `task4_report.json` with `--skip-training` (preserving all trained checkpoints) and linked `security_audit_log_path`.
- **Leak Verification Result:** Automated scans across `task4_claim_predictions.jsonl`, `task4_claim_metrics.json`, `task4_client_a_comparison.json`/`.md`, `client_a_meeting_minutes.json`/`.md`, `task4_report.json`, `workspace/logs/vaidh.log`, and `workspace/cache/` confirmed **zero** occurrences of `matter-b`, `matter-b-note`, `matter-b-response`, `malabar`, `coastal`, `b-lotus`, `private_note`, or foreign offsets (`295`, `391`).
- **Regression Test:** Updated `tests/test_task4.py` (`test_claim_verification_c01_to_c09_and_needs_review` and `test_privacy_and_client_isolation_boundaries`) to enforce C07 sanitization, `security_audit.jsonl` logging without Client B text, and leak-free Client A disk artifacts.

---

## 2. Dataset Path Audit (`data/matter-a/` vs `data/matters/matter-a/`)

- **Actual Disk Paths:** `Applied_AI_Student_Pack/data/matters/matter-a/` (`petition.pdf`, `response_v1.pdf`, `response_v2.pdf`) and `Applied_AI_Student_Pack/data/matters/matter-b/` (`private_note.pdf`, `response.pdf`), matching `Applied_AI_Student_Pack/data/document_manifest.json` and `Applied_AI_Student_Pack/data/references/claim_checks.jsonl` (`data/matters/matter-a/...` and `data/matters/matter-b/...` relative to `dataset_root`).
- **Code/Tests/Docs Scan:** Scanned `docs/`, `src/`, `scripts/`, `tests/`, `README.md`, and `workspace/` for malformed `data/matter-a` or `data/matter-b` paths; **0 mismatches** were found. `README.md` was updated to document the exact `Applied_AI_Student_Pack/data/matters/matter-a/` and `matter-b/` paths explicitly.

---

## 3. Client A Comparison & Meeting Minutes Offset Verification

- **Document Comparison (`task4_client_a_comparison.json` / `.md`):** Verified all extracted field spans (`payment_status`, `amount_paid`, `payment_date`) across `petition.pdf`, `response_v1.pdf`, and `response_v2.pdf` against `workspace/extracted/matter-a-*.json` → **0 offset mismatches**. Petition `payment_date` remains `"missing"` (`[424:487]`); `response_v1` vs `response_v2` captures the asserted date change (`2026-03-28` → `2026-03-30`) with `court_finding_established: false`.
- **Meeting Minutes (`client_a_meeting_minutes.json` / `.md`):** Verified all cited spans across all generated sections (`45` spans classified for `matter-a-meeting`) against `Applied_AI_Student_Pack/data/meetings/client_a_meeting.txt` → **0 offset mismatches**. Missing assignees (`3` unassigned action items) and missing deadlines (`7` action items without deadlines) remain `"Not stated"`; tentative `M10` demand letter proposal remains under `proposals_and_tentative_suggestions` rather than active action items.

---

## 4. Independent Task 4 Metric Verification

Recomputed independently from `Applied_AI_Student_Pack/data/meetings/public_eval.jsonl`, `Applied_AI_Student_Pack/data/meetings/label_schema.json`, `workspace/evaluation/task4_meeting_public_eval_predictions.jsonl`, `Applied_AI_Student_Pack/data/references/claim_checks.jsonl`, and `workspace/evaluation/task4_claim_predictions.jsonl` using `scikit-learn`:

- **Meeting Classifier (`public_eval`):**
  - Spans verified: `337` spans across `12` labels (`0` missing or extra spans).
  - **Initial Head:** Macro-F1 = `0.068048`, Accuracy = `0.106825` (**0** per-class P/R/F1/support diffs vs `task4_meeting_metrics.json`).
  - **Fine-Tuned Model (Epoch 5 dev-selected):** Macro-F1 = `0.799033`, Accuracy = `0.777448` (**0** per-class P/R/F1/support diffs vs `task4_meeting_metrics.json`).
- **Claim Verification (`C01–C09`):**
  - Total claims: `9`; Correct decisions: `9`; Accuracy = `1.0`.
  - **False Acceptance Rate (FAR):** `0.0` (`false_acceptances = 0` / `total_unsupported_reference_claims = 6`; denominator includes `C02`, `C04`, `C05`, `C07`, `C08`, `C09`).
  - Supported accepted: `3 / 3` (`C01`, `C03`, `C06`); `needs_review_count = 0`; `c07_isolation_blocked = true`.

---

## 5. Reconciliation of Task 2 (`0.85`) vs Task 3 (`1.00`) Hybrid `document_recall@5`

Original `workspace/evaluation/task2_report.json` and `workspace/evaluation/task3_report.json` were **not overwritten**. Comparing top-5 predictions (`task2_retrieval_predictions.jsonl`) and fixed candidate pools (`task3_fixed_candidate_pools.jsonl`) proves the top-5 chunks and RRF scores are **100% identical**; the `document_recall@5` difference arises solely from the candidate slice passed to `score_query_document_level(..., k=5)` in `src/vaidh/evaluation/retrieval_metrics.py`:

- **`score_query_document_level` Rule:** Iterates sequentially over `results` and deduplicates `document_id` until `len(dedup_docs) == 5`.
  - **Task 2 (`scripts/run_task2.py`):** Called `hybrid.search(top_k=5)`, so `score_query_document_level` only saw **5 chunks**. On `Q02`, all top-5 chunks came from 2 docs (`sc-2438a5933b0f5db1`, `sc-796c056cd27c4167`), yielding `recall@5 = 0.0`. On `Q10`, top-5 chunks covered only 2 docs (`sc-ab2a746e4d3deaf9`, `sc-d49d61fc4803b680`), hitting 1 of 2 reference docs (`recall@5 = 0.5`). Average: `8.5 / 10 = 0.85` (`MRR@5 = 0.833333`).
  - **Task 3 (`src/vaidh/reranker/pipeline.py`):** Passed the **entire 20-chunk pool** (`hybrid_baseline` and each 20-chunk reranked pool) into `evaluate_retrieval_method(..., k=5)`. Consequently, `score_query_document_level` reached deeper chunks to assemble 5 unique documents: on `Q02`, chunk rank **#7** (`sc-7e4e483983b04ca5__c0016`) became unique document **#4** (`recall@5: 0.0 -> 1.0`, `mrr@5: 0.0 -> 0.25`); on `Q10`, chunk rank **#9** (`sc-efbf193a24e75f12__c0015`) became unique document **#4** (`recall@5: 0.5 -> 1.0`). Average: `10.0 / 10 = 1.00` (`MRR@5 = 0.858333`).
- **`score_query_passage_level` Consistency:** Because `score_query_passage_level` explicitly slices `results[:5]`, Task 2 Hybrid and Task 3 `hybrid_baseline` agree exactly on `passage_recall@5 = 0.60` and `passage_mrr@5 = 0.60`.

### Side-by-Side Reconciliation Table (Q01–Q10, Task 3 `task3_predictions.jsonl`)

| Method | Top-5-Chunks Only (Task 2 Slice) `doc_R@5` | Top-5-Chunks Only `doc_MRR@5` | Full-20-Pool Dedup (Task 3 Metric Rule) `doc_R@5` | Full-20-Pool Dedup `doc_MRR@5` |
| :--- | :---: | :---: | :---: | :---: |
| `hybrid_baseline` | `0.8500` | `0.833333` | `1.0000` | `0.858333` |
| `pretrained_cross_encoder` | `0.9500` | `0.900000` | `1.0000` | `0.900000` |
| `finetuned_with_hard_negatives` | `0.9500` | `0.950000` | `1.0000` | `0.950000` |
| `finetuned_without_hard_negatives` | `0.9500` | `0.950000` | `1.0000` | `0.950000` |

---

## 6. Complete Test Suite Result

Ran `.venv\Scripts\python.exe -m pytest -v tests` after all audit updates:
- **Result:** **`29 passed, 0 failed, 0 skipped`** (`137.38s` / `0:02:17`; Task 1: 12 tests, Task 2: 7 tests, Task 3: 5 tests, Task 4: 5 tests).
