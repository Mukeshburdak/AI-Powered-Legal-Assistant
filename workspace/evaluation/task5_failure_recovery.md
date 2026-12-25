# Task 5 — Controlled Failure Simulation & Recovery Report

- **Scenarios Tested:** `3` | **All Recovered:** `True`
- **Audit Log:** `C:\Mukesh Burdak Academic\IITK\workspace\logs\failure_recovery.jsonl`
- **Safety Guarantee:** All simulated corruptions ran inside a temporary OS temp directory; zero original dataset files or Task 1–4 artifacts were altered.

## FS01: `corrupt_cache_artifact`
- **Timestamp (UTC):** `2026-12-24T18:58:05.420370+00:00`
- **Affected Operation:** `DenseRetriever.load / load_or_build_cached`
- **Disposable Fixture:** `C:\Users\acer\AppData\Local\Temp\vaidh_failure_sim_2dn6l1p2\dense_cache_corrupt\dense_faiss.index`
- **Detected Error:** `ValueError: FAISS index checksum mismatch (corrupt or incomplete cache).`
- **Recovery Action:** load_or_build_cached detected rebuilt (ValueError: FAISS index checksum mismatch (corrupt or incomplete cache).) and atomically rebuilt a clean validated FAISS cache.
- **Recovered:** `True`
- **Post-Recovery Verification:** Post-recovery search returned 2 hits (top chunk: sc-012e230ed552c956__c0002).

## FS02: `malformed_temporary_pdf`
- **Timestamp (UTC):** `2026-12-24T18:58:05.474049+00:00`
- **Affected Operation:** `PDFExtractor.extract_pages`
- **Disposable Fixture:** `C:\Users\acer\AppData\Local\Temp\vaidh_failure_sim_2dn6l1p2\malformed_test.pdf`
- **Detected Error:** `FileDataError: Failed to open file 'C:\\Users\\acer\\AppData\\Local\\Temp\\vaidh_failure_sim_2dn6l1p2\\malformed_test.pdf' as type pdf.`
- **Recovery Action:** Returned structured extraction exception without crashing; valid pipeline resumed.
- **Recovered:** `True`
- **Post-Recovery Verification:** Valid temp PDF extracted 1014 chars via native_pdf.

## FS03: `unavailable_preferred_model`
- **Timestamp (UTC):** `2026-12-24T18:58:06.136516+00:00`
- **Affected Operation:** `DenseRetriever._get_model`
- **Disposable Fixture:** `C:\Users\acer\AppData\Local\Temp\vaidh_failure_sim_2dn6l1p2\empty_hf`
- **Detected Error:** `ValueError: Path C:\Users\acer\AppData\Local\Temp\vaidh_failure_sim_2dn6l1p2\unavailable-vaidh-fallback-404 not found`
- **Recovery Action:** Raised explicit model-load diagnostic instead of returning empty/fabricated vectors; fallback to valid local cache succeeded.
- **Recovered:** `True`
- **Post-Recovery Verification:** Valid cached dense model returned chunk sc-02cb57b113ddae02__c0000.
