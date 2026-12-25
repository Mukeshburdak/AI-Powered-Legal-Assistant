# Final Submission Checklist — Vaidh (IITK Applied AI Internship)

**Deadline:** `25 December 2026, 11:00 AM IST`

## Automated & Code Package Deliverables (Prepared)
- [x] **Exact 10 Page-12 Questions Transcribed & Answered:** `docs/handwritten_answers_reference.md` (verbatim questions from `Applied_AI_Assignment.pdf` p. 12, concise 3–4 line grounded answers citing actual functions/files/artifacts).
- [x] **Concise Technical Report (<= 2 Pages):** `docs/final_technical_report.md` (`1,013` words; verified `2` rendered A4 pages via PyMuPDF `Story`).
- [x] **Timed 3–4 Minute Demo Recording Plan:** `docs/demo_video_script.md` (`0:00 – 3:45` sequence covering all 7 tabs, Client A→B switch, C07 isolation, v1/v2 citations, failure recovery, and honest performance/limitation notes).
- [x] **Checked Relevance Pairs (`>= 60`):** `workspace/annotations/task3_relevance_pairs.jsonl` (`80` pairs, `20` questions, `10` train-split case families, `0` validation leakage).
- [x] **Frozen Model Checkpoints & Reproduction Steps:**
  - `workspace/models/reranker_with_hard_neg/` & `workspace/models/reranker_without_hard_neg/`
  - `workspace/models/meeting_classifier_initial/` & `workspace/models/meeting_classifier_finetuned/`
  - Reproduction commands & expected timings documented in `README.md`.
- [x] **Reports, Predictions & Audit Logs:** `workspace/evaluation/` (`task1_report.json` .. `task5_final_report.md`, `task4_final_audit.md`, `pre_submission_verification.md`) and `workspace/logs/` (`security_audit.jsonl`, `failure_recovery.jsonl`, `vaidh.log`).
- [x] **Clean Code Submission ZIP Built & Verified:** `submission/Vaidh_IITK_Applied_AI_Submission.zip` (excludes `.venv/`, `__pycache__/`, `.pytest_cache/`, `hf/`, `easyocr/`, `ablation_val_*`, temp files; preserves and verifies all `132/132` original dataset SHA-256 checksums inside archive).
- [x] **Pre-Packaging Consistency & Full Pytest Verification:** Active reply `response_v2.pdf`, `v1` citation preserved, `C07` sanitized, `0` Client B leaks, `35 / 35` `pytest` passing.

## Remaining Manual Actions Before Submitting Form
1. **Handwrite & Scan Page-12 Answers (`One Scanned PDF`):** Handwrite the 10 numbered answers using `docs/handwritten_answers_reference.md` on paper (`2–4` lines each) and scan all 10 into a single PDF.
2. **Record the 3–4 Minute Demo Video:** Launch `.\.venv\Scripts\python.exe -m streamlit run app/main.py` and record the live app walkthrough following `docs/demo_video_script.md`.
3. **Upload & Verify Public Sharing Links:** Upload the Code ZIP (`submission/Vaidh_IITK_Applied_AI_Submission.zip`), Demo Video, and Scanned Handwritten PDF to Google Drive (or file host) and test all three links in an incognito/private browser window (`Anyone with the link can view`).
4. **Submit Official Form Before 11:00 AM IST:** Submit the three verified links and matching application name/email via the `Applied AI Developer – Assignment Submission Form` and save the confirmation receipt.
