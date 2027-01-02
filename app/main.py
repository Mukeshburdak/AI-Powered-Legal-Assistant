"""Vaidh – AI-Powered Legal Assistant Streamlit Demo Application."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

import streamlit as st

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vaidh.config import get_settings, setup_logging
from vaidh.ingestion.version_manager import VersionManager
from vaidh.security import ClientScopeGuard, MatterScopedCache
from vaidh.verification.matter_search import MatterScopedService

st.set_page_config(page_title="Vaidh – AI Legal Assistant", layout="wide")


@st.cache_resource
def _load_settings():
    settings = get_settings(PROJECT_ROOT)
    settings.paths.ensure_workspace_dirs()
    setup_logging(settings)
    return settings


@st.cache_resource
def _load_bm25(index_path_str: str):
    from vaidh.retrieval import BM25Retriever

    return BM25Retriever.load(index_path_str)


@st.cache_resource
def _load_dense_public(cache_dir_str: str, chunks_path_str: str, hf_dir_str: str):
    from vaidh.retrieval import DenseRetriever

    settings = _load_settings()
    return DenseRetriever.load_or_build_cached(
        index_dir=cache_dir_str,
        chunks_jsonl_path=chunks_path_str,
        config=settings.retrieval,
        cache_dir=pathlib.Path(hf_dir_str),
        force_rebuild=False,
    )


def _reset_matter_session_state() -> None:
    for key in list(st.session_state.keys()):
        if key.startswith("matter_state_"):
            del st.session_state[key]


_TERMINAL_JOB_STATES = frozenset({"completed", "dead_letter", "canceled"})


def _call_backend_json(
    method: str,
    url: str,
    *,
    bearer_token: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, Any]]:
    parsed_url = urllib.parse.urlparse(url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        return 400, {"detail": "Backend API URL must use http or https."}
    body_bytes = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {bearer_token.strip()}",
    }
    if body_bytes is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url=url, data=body_bytes, headers=headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return int(resp.status), (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"detail": raw[:300] or f"HTTP {err.code}"}
        return int(err.code), parsed


def _submit_async_processing_job(
    api_base_url: str,
    bearer_token: str,
    *,
    matter_id: str,
    document_id: str,
    version_id: str,
    language: str = "en",
    force_ocr: bool = False,
) -> tuple[int, dict[str, Any]]:
    base = api_base_url.rstrip("/")
    url = f"{base}/api/v1/matters/{matter_id}/documents/{document_id}/versions/{version_id}/process"
    return _call_backend_json(
        "POST",
        url,
        bearer_token=bearer_token,
        payload={"language": language, "force_ocr": bool(force_ocr)},
    )


def _fetch_async_processing_job(
    api_base_url: str,
    bearer_token: str,
    *,
    matter_id: str,
    job_id: str,
) -> tuple[int, dict[str, Any]]:
    base = api_base_url.rstrip("/")
    url = f"{base}/api/v1/matters/{matter_id}/processing-jobs/{job_id}"
    return _call_backend_json("GET", url, bearer_token=bearer_token)


def _retry_async_processing_job(
    api_base_url: str,
    bearer_token: str,
    *,
    matter_id: str,
    job_id: str,
) -> tuple[int, dict[str, Any]]:
    base = api_base_url.rstrip("/")
    url = f"{base}/api/v1/matters/{matter_id}/processing-jobs/{job_id}/retry"
    return _call_backend_json("POST", url, bearer_token=bearer_token, payload={})


def _poll_job_status_bounded(
    api_base_url: str,
    bearer_token: str,
    *,
    matter_id: str,
    job_id: str,
    max_polls: int = 5,
    interval_seconds: float = 2.0,
) -> tuple[int, dict[str, Any], int]:
    """Poll job status up to a strict finite bound, stopping early on terminal or error states."""
    bounded_polls = max(1, min(10, int(max_polls)))
    delay = max(0.2, min(10.0, float(interval_seconds)))
    last_code = 0
    last_body: dict[str, Any] = {}
    polls_done = 0
    for idx in range(bounded_polls):
        polls_done += 1
        last_code, last_body = _fetch_async_processing_job(
            api_base_url,
            bearer_token,
            matter_id=matter_id,
            job_id=job_id,
        )
        if last_code != 200 or last_body.get("status") in _TERMINAL_JOB_STATES:
            break
        if idx + 1 < bounded_polls:
            time.sleep(delay)
    return last_code, last_body, polls_done


def _render_job_status_summary(job: dict[str, Any]) -> None:
    job_status = str(job.get("status", "unknown"))
    label_map = {
        "queued": "Queued — waiting for background worker",
        "running": "Running — background worker holds processing lease",
        "completed": "Completed — chunks and entities persisted",
        "dead_letter": "Dead-Lettered — exhausted retries or permanent error",
        "canceled": "Failed / Canceled — target document unavailable or inactive",
    }
    readable = label_map.get(job_status, f"Status: {job_status}")
    st.markdown(f"**Job ID:** `{job.get('job_id', '-')}` | **State:** `{job_status}` ({readable})")
    st.write(
        f"Attempts: `{job.get('attempt_count', 0)} / {job.get('max_attempts', 0)}` | "
        f"Queued: `{job.get('queued_at', '-')}` | Started: `{job.get('started_at', '-')}`"
    )
    if job_status == "queued" and job.get("next_eligible_retry_at"):
        st.info(f"Next eligible run / retry time: `{job['next_eligible_retry_at']}`")
    if job_status == "completed":
        st.success(f"Completed at `{job.get('completed_at', '-')}`.")
    elif job_status in {"dead_letter", "canceled"}:
        st.error(
            f"Error `{job.get('last_error_code', 'unknown')}`: {job.get('last_error') or 'Processing failed.'}"
        )


def _render_async_processing_panel() -> None:
    with st.expander("Asynchronous Backend Processing Queue (FastAPI + Worker)"):
        st.caption(
            "Submits processing requests to FastAPI (`202 Accepted`) and polls PostgreSQL job state without running OCR inside Streamlit."
        )
        default_api = os.environ.get("VAIDH_API_URL", "http://127.0.0.1:8000")
        c1, c2 = st.columns(2)
        api_base_url = c1.text_input("FastAPI Base URL", value=default_api, key="async_api_url")
        bearer_token = c2.text_input("Bearer Access Token", value="", type="password", key="async_api_token")

        c3, c4, c5 = st.columns(3)
        matter_id = c3.text_input("Matter ID", value="", key="async_matter_id")
        doc_id = c4.text_input("Document ID", value="", key="async_doc_id")
        ver_id = c5.text_input("Version ID", value="", key="async_ver_id")

        c6, c7 = st.columns(2)
        lang_opt = c6.selectbox("Language", options=["en", "hi"], index=0, key="async_lang")
        force_ocr = c7.checkbox("Force OCR", value=False, key="async_force_ocr")

        b1, b2, b3, b4 = st.columns(4)
        submit_clicked = b1.button("Queue Processing Job", key="btn_async_submit")
        refresh_clicked = b2.button("Refresh Status", key="btn_async_refresh")
        poll_clicked = b3.button("Bounded Poll (max 5x2s)", key="btn_async_poll")
        retry_clicked = b4.button("Retry Dead-Letter Job", key="btn_async_retry")

        active_job: dict[str, Any] | None = st.session_state.get("async_proc_job")
        if submit_clicked:
            if not bearer_token.strip() or not matter_id.strip() or not doc_id.strip() or not ver_id.strip():
                st.warning("Provide Bearer token, Matter ID, Document ID, and Version ID.")
            else:
                try:
                    code, body = _submit_async_processing_job(
                        api_base_url,
                        bearer_token,
                        matter_id=matter_id.strip(),
                        document_id=doc_id.strip(),
                        version_id=ver_id.strip(),
                        language=lang_opt,
                        force_ocr=force_ocr,
                    )
                    if code == 202:
                        st.session_state["async_proc_job"] = body
                        active_job = body
                    else:
                        st.error(f"Dispatch failed ({code}): {body.get('detail', body)}")
                except Exception as exc:
                    st.error(f"Backend request error: {type(exc).__name__}")

        if refresh_clicked and active_job and active_job.get("job_id"):
            if not bearer_token.strip():
                st.warning("Provide Bearer token to refresh job status.")
            else:
                try:
                    code, body = _fetch_async_processing_job(
                        api_base_url,
                        bearer_token,
                        matter_id=(matter_id.strip() or str(active_job.get("matter_id", ""))),
                        job_id=str(active_job["job_id"]),
                    )
                    if code == 200:
                        st.session_state["async_proc_job"] = body
                        active_job = body
                    else:
                        st.error(f"Status refresh failed ({code}): {body.get('detail', body)}")
                except Exception as exc:
                    st.error(f"Status check error: {type(exc).__name__}")

        if poll_clicked and active_job and active_job.get("job_id"):
            if not bearer_token.strip():
                st.warning("Provide Bearer token to poll job status.")
            else:
                try:
                    with st.spinner("Polling job status (bounded to 5 checks at 2s)..."):
                        code, body, polls_done = _poll_job_status_bounded(
                            api_base_url,
                            bearer_token,
                            matter_id=(matter_id.strip() or str(active_job.get("matter_id", ""))),
                            job_id=str(active_job["job_id"]),
                            max_polls=5,
                            interval_seconds=2.0,
                        )
                    if code == 200:
                        st.session_state["async_proc_job"] = body
                        active_job = body
                        st.caption(f"Completed bounded poll after {polls_done} check(s).")
                    else:
                        st.error(f"Polling stopped ({code}): {body.get('detail', body)}")
                except Exception as exc:
                    st.error(f"Polling error: {type(exc).__name__}")

        if retry_clicked and active_job and active_job.get("job_id"):
            if not bearer_token.strip():
                st.warning("Provide Bearer token to retry a dead-letter job.")
            else:
                try:
                    code, body = _retry_async_processing_job(
                        api_base_url,
                        bearer_token,
                        matter_id=(matter_id.strip() or str(active_job.get("matter_id", ""))),
                        job_id=str(active_job["job_id"]),
                    )
                    if code == 202:
                        st.session_state["async_proc_job"] = body
                        active_job = body
                    else:
                        st.error(f"Manual retry failed ({code}): {body.get('detail', body)}")
                except Exception as exc:
                    st.error(f"Retry request error: {type(exc).__name__}")

        if active_job:
            _render_job_status_summary(active_job)


def _render_missing_notice(label: str, path: pathlib.Path, command: str) -> None:
    st.warning(f"{label} not found at `{path}`. Run `{command}` inside `.venv` to generate it.")


def main() -> None:
    settings = _load_settings()
    guard = ClientScopeGuard(settings)
    svc = MatterScopedService(settings)

    st.title("Vaidh – AI-Powered Legal Assistant")
    st.caption(
        "Local CPU-executable legal analysis over the 244-record public library, OCR/NER ingestion, "
        "GraphRAG, frozen rerankers, strict client matter isolation, and contextual meeting minutes."
    )

    # Sidebar: Explicit active matter scope + environment readiness
    with st.sidebar:
        st.header("Client Matter Scope")
        active_matter = st.selectbox(
            "Active Client Matter",
            options=["matter-a", "matter-b"],
            index=0,
            key="active_matter_selector",
        )
        prev_matter = st.session_state.get("_prev_active_matter")
        if prev_matter is not None and prev_matter != active_matter:
            _reset_matter_session_state()
        st.session_state["_prev_active_matter"] = active_matter
        st.info(f"Scoped to `{active_matter}` + `public_shared`. Cross-client data is blocked.")

        st.divider()
        st.header("Artifact Readiness")
        bm25_path = settings.paths.indexes_dir / "bm25_index.pkl"
        dense_cache_dir = settings.paths.cache_dir / "public_shared" / "dense_faiss_cache"
        dense_legacy_dir = settings.paths.indexes_dir
        graph_path = settings.paths.graph_dir / "legal_knowledge_graph.json"
        ft_reranker_dir = settings.paths.models_dir / "reranker_with_hard_neg"
        ft_meeting_dir = settings.paths.models_dir / "meeting_classifier_finetuned"

        st.write(f"- BM25 Index: {'Ready' if bm25_path.exists() else 'Missing'}")
        st.write(
            f"- Dense FAISS: {'Ready' if ((dense_cache_dir / 'dense_meta.json').exists() or (dense_legacy_dir / 'dense_meta.json').exists()) else 'Missing'}"
        )
        st.write(f"- GraphRAG JSON: {'Ready' if graph_path.exists() else 'Missing'}")
        st.write(f"- Frozen Reranker: {'Ready' if (ft_reranker_dir / 'config.json').exists() else 'Missing'}")
        st.write(f"- Meeting Classifier: {'Ready' if (ft_meeting_dir / 'config.json').exists() else 'Missing'}")

    tabs = st.tabs(
        [
            "1. Document Ingestion & OCR",
            "2. Legal Search",
            "3. GraphRAG",
            "4. Reranking",
            "5. Client Matter Workspace",
            "6. Meeting Minutes",
            "7. Audit & Performance",
        ]
    )

    # -----------------------------------------------------------------------
    # Tab 1: Document Ingestion & OCR
    # -----------------------------------------------------------------------
    with tabs[0]:
        st.subheader("PDF Extraction, English/Hindi OCR, Deduplication & Legal NER")
        st.caption("OCR runs on CPU via lazy-loaded EasyOCR only when native PDF text is missing or corrupted.")

        source_mode = st.radio(
            "Select Document Source",
            options=["Supplied PDF Sample (Matter-Scoped)", "Upload Temporary PDF"],
            horizontal=True,
        )

        selected_pdf_path: pathlib.Path | None = None
        selected_pages = [1]
        selected_lang = "en"
        tmp_upload_obj: tempfile.TemporaryDirectory[str] | None = None

        if source_mode == "Supplied PDF Sample (Matter-Scoped)":
            sample_options: dict[str, tuple[pathlib.Path, list[int], str]] = {
                "Public: statute-contract_source_en.pdf (p.18)": (
                    settings.paths.raw_pdfs_dir / "statute-contract_source_en.pdf",
                    [18],
                    "en",
                ),
                "Public: statute_contract_source_hi.pdf (p.22, Hindi OCR)": (
                    settings.paths.raw_pdfs_dir / "statute_contract_source_hi.pdf",
                    [22],
                    "hi",
                ),
                "Public: controlled_ocr_en_scan.pdf (p.1, English OCR)": (
                    settings.paths.raw_pdfs_dir / "controlled_ocr_en_scan.pdf",
                    [1],
                    "en",
                ),
                "Public: controlled_ocr_hi_scan.pdf (p.1, Hindi OCR)": (
                    settings.paths.raw_pdfs_dir / "controlled_ocr_hi_scan.pdf",
                    [1],
                    "hi",
                ),
            }
            if active_matter == "matter-a":
                sample_options.update(
                    {
                        "Client A: petition.pdf (p.1)": (settings.paths.client_a_dir / "petition.pdf", [1], "en"),
                        "Client A: response_v1.pdf (p.1)": (settings.paths.client_a_dir / "response_v1.pdf", [1], "en"),
                        "Client A: response_v2.pdf (p.1)": (settings.paths.client_a_dir / "response_v2.pdf", [1], "en"),
                    }
                )
            else:
                sample_options.update(
                    {
                        "Client B: private_note.pdf (p.1)": (settings.paths.client_b_dir / "private_note.pdf", [1], "en"),
                        "Client B: response.pdf (p.1)": (settings.paths.client_b_dir / "response.pdf", [1], "en"),
                    }
                )

            choice = st.selectbox("Document", list(sample_options.keys()))
            selected_pdf_path, selected_pages, selected_lang = sample_options[choice]
        else:
            uploaded = st.file_uploader("Upload PDF", type=["pdf"])
            page_num = st.number_input("Page Number", min_value=1, value=1, step=1)
            selected_lang = st.selectbox("OCR Language Hint", options=["en", "hi"], index=0)
            if uploaded is not None:
                tmp_upload_obj = tempfile.TemporaryDirectory(prefix=f"vaidh_ui_{active_matter}_")
                tmp_pdf = pathlib.Path(tmp_upload_obj.name) / uploaded.name
                tmp_pdf.write_bytes(uploaded.getvalue())
                selected_pdf_path = tmp_pdf
                selected_pages = [int(page_num)]

        if st.button("Extract Text & Entities", key="btn_ingest"):
            if selected_pdf_path is None or not selected_pdf_path.exists():
                st.error("Please select a valid PDF or upload a PDF file first.")
            else:
                try:
                    from vaidh.ingestion import EasyOCREngine, LegalEntityExtractor, PDFExtractor

                    ocr_engine = EasyOCREngine(
                        config=settings.ocr,
                        render_dpi=settings.pdf.render_dpi,
                        model_dir=settings.paths.models_dir / settings.ocr.model_storage_subdir,
                    )
                    extractor = PDFExtractor(pdf_config=settings.pdf, ocr_engine=ocr_engine)
                    ner = LegalEntityExtractor()
                    doc_res = extractor.extract_pages(
                        selected_pdf_path,
                        page_numbers=selected_pages,
                        language=selected_lang,
                    )
                    doc_sha = hashlib.sha256(selected_pdf_path.read_bytes()).hexdigest()
                    entities = []
                    for p in doc_res.pages:
                        entities.extend(
                            ner.extract(
                                text=p.text,
                                document_id=doc_res.document_id,
                                page_number=p.page_number,
                                language=selected_lang,
                            )
                        )
                    st.success(
                        f"Extracted {len(doc_res.pages)} page(s) from `{doc_res.filename}` "
                        f"(SHA-256: `{doc_sha[:12]}...`, matter scope: `{active_matter}`)."
                    )
                    for p in doc_res.pages:
                        st.markdown(
                            f"**Page {p.page_number}** | Method: `{p.extraction_method}` | "
                            f"OCR Time: `{p.ocr_time_sec} s`"
                        )
                        st.text_area(f"Extracted Text (p.{p.page_number})", p.text, height=200)
                    st.markdown(f"**Extracted Entities ({len(entities)})**")
                    st.dataframe([e.to_dict() for e in entities], width="stretch")
                    st.info(
                        "OCR Limitation Note: Scanned English/Hindi pages can introduce character substitutions "
                        "(Task 1 measured CER: English 0.0082, Hindi controlled 0.0445); verify INR amounts and negations against the source page."
                    )
                except Exception as exc:
                    st.error(f"PDF extraction failed safely: {type(exc).__name__}: {exc}")
                finally:
                    if tmp_upload_obj is not None:
                        tmp_upload_obj.cleanup()

        _render_async_processing_panel()

        dup_path = settings.paths.indexes_dir / "duplicate_registry.json"
        if dup_path.exists():
            with st.expander("Task 1 SHA-256 Duplicate Detection Registry"):
                dup_data = json.loads(dup_path.read_text(encoding="utf-8"))
                st.json(dup_data.get("duplicates", dup_data))

    # -----------------------------------------------------------------------
    # Tab 2: Legal Search
    # -----------------------------------------------------------------------
    with tabs[1]:
        st.subheader("Public Legal Corpus Search (244 Records / 5,935 Chunks)")
        if not bm25_path.exists():
            _render_missing_notice("BM25 index", bm25_path, "python scripts/build_indexes.py")
        else:
            query_text = st.text_input(
                "Legal Search Query",
                value="What limit does Section 74 place on compensation for a contractual penalty?",
            )
            c1, c2, c3, c4 = st.columns(4)
            method_choice = c1.selectbox("Method", options=["Hybrid (RRF)", "Sparse (BM25)", "Dense (FAISS)"])
            court_filter = c2.selectbox("Court Filter", options=["(None)", "Supreme Court", "Parliament / Statute"])
            doc_type_filter = c3.selectbox("Document Type", options=["(None)", "judgment", "statute"])
            date_to_filter = c4.text_input("Decision Date <= (YYYY-MM-DD)", value="")
            use_pub_cache = st.checkbox("Use validated public dense cache & query cache", value=True)

            if st.button("Search Public Corpus", key="btn_search"):
                from vaidh.retrieval import DenseRetriever, EvidenceAnswerGenerator, HybridRetriever, SearchFilters

                filters = SearchFilters(
                    court=None if court_filter == "(None)" else court_filter,
                    decision_date_to=date_to_filter.strip() or None,
                    document_type=None if doc_type_filter == "(None)" else doc_type_filter,
                )
                bm25 = _load_bm25(str(bm25_path))
                dense_target_dir = (
                    dense_cache_dir if (dense_cache_dir / "dense_meta.json").exists() else dense_legacy_dir
                )
                chunks_src = settings.paths.indexes_dir / "corpus_chunks.jsonl"

                if method_choice == "Sparse (BM25)":
                    hits = bm25.search(query_text, top_k=5, filters=filters)
                    label = "bm25"
                else:
                    if not (dense_target_dir / "dense_meta.json").exists():
                        _render_missing_notice("Dense FAISS cache", dense_target_dir, "python scripts/benchmark_task5.py")
                        hits = []
                        label = "unavailable"
                    else:
                        if dense_target_dir == dense_cache_dir and use_pub_cache:
                            dense, cache_status = _load_dense_public(
                                str(dense_cache_dir),
                                str(chunks_src),
                                str(settings.paths.models_dir / "hf"),
                            )
                            cache_key = cache_status["cache_key"]
                        else:
                            dense = DenseRetriever.load(
                                dense_target_dir,
                                config=settings.retrieval,
                                cache_dir=settings.paths.models_dir / "hf",
                            )
                            cache_key = "direct_load"

                        if method_choice == "Dense (FAISS)":
                            q_cache = MatterScopedCache(settings.paths.cache_dir, guard=guard) if use_pub_cache else None
                            hits, was_hit = dense.search_cached(
                                query_text,
                                top_k=5,
                                filters=filters,
                                query_cache=q_cache,
                                active_matter_id="public_shared",
                                cache_key=cache_key,
                            )
                            label = "dense"
                            st.caption(f"Dense public query cache hit: `{was_hit}`")
                        else:
                            hybrid = HybridRetriever(bm25, dense, config=settings.retrieval)
                            hits = hybrid.search(query_text, top_k=5, filters=filters)
                            label = "hybrid_rrf"

                if hits:
                    ans = EvidenceAnswerGenerator().generate(query_text, hits, method_label=label)
                    st.markdown("### Grounded Answer")
                    if ans.abstained:
                        st.warning(f"Abstained: {ans.abstention_reason}")
                    else:
                        st.success(ans.answer_text)
                        for s in ans.statements:
                            st.markdown(
                                f"- `[{s.role}]` {s.sentence} *(Source: `{s.document_id}` `{s.chunk_id}`, "
                                f"offsets {s.offset_start}..{s.offset_end})*"
                            )
                    st.markdown("### Top-5 Retrieved Passages")
                    for h in hits:
                        with st.expander(f"#{h.rank} | {h.document_id} ({h.chunk_id}) | score={h.score}"):
                            st.write(
                                f"**Title:** {h.title} | **Court:** {h.court} | "
                                f"**Date:** {h.decision_date} | **Offsets:** {h.offset_start}..{h.offset_end}"
                            )
                            st.write(h.text)
                elif label != "unavailable":
                    st.warning("No matching passages found under the selected filters.")

    # -----------------------------------------------------------------------
    # Tab 3: GraphRAG
    # -----------------------------------------------------------------------
    with tabs[2]:
        st.subheader("Source-Backed Legal Knowledge Graph (GraphRAG)")
        if not graph_path.exists() or not bm25_path.exists():
            _render_missing_notice("Knowledge graph / BM25 index", graph_path, "python scripts/run_task2.py")
        else:
            graph_q = st.text_input(
                "GraphRAG Query",
                value="Section 74 reasonable compensation penalty Indian Contract Act liquidated damages",
                key="graph_query_input",
            )
            enable_graph = st.checkbox("Enable GraphRAG Expansion", value=True)
            if st.button("Run GraphRAG Search", key="btn_graph"):
                from vaidh.graph import GraphRAGRetriever, LegalKnowledgeGraph
                from vaidh.retrieval import DenseRetriever, HybridRetriever

                kg = LegalKnowledgeGraph.load(graph_path)
                bm25 = _load_bm25(str(bm25_path))
                dense_target_dir = (
                    dense_cache_dir if (dense_cache_dir / "dense_meta.json").exists() else dense_legacy_dir
                )
                dense = DenseRetriever.load(
                    dense_target_dir,
                    config=settings.retrieval,
                    cache_dir=settings.paths.models_dir / "hf",
                )
                hybrid = HybridRetriever(bm25, dense, config=settings.retrieval)
                grag = GraphRAGRetriever(knowledge_graph=kg, chunks=bm25.chunks)
                out = grag.search(graph_q, base_retriever=hybrid, top_k=5, enable_graph=enable_graph)

                st.write(f"**Graph Summary:** {kg.summary()}")
                if out.contribution_note:
                    st.info(out.contribution_note)
                if out.examined_paths:
                    st.markdown("### Examined Source-Backed Graph Paths")
                    st.dataframe([p.to_dict() for p in out.examined_paths], width="stretch")
                st.markdown("### Ranked Passages")
                for r in out.results:
                    st.markdown(f"- **#{r.rank}** `{r.document_id}` (`{r.chunk_id}`, score={r.score}): {r.text[:280]}...")

    # -----------------------------------------------------------------------
    # Tab 4: Reranking
    # -----------------------------------------------------------------------
    with tabs[3]:
        st.subheader("Task 3 Passage Reranking Comparison (Frozen Cross-Encoders)")
        pools_path = settings.paths.workspace_eval_dir / "task3_fixed_candidate_pools.jsonl"
        t3_metrics_path = settings.paths.workspace_eval_dir / "task3_metrics.json"

        if not pools_path.exists():
            _render_missing_notice("Task 3 fixed candidate pools", pools_path, "python scripts/run_task3.py")
        else:
            from vaidh.evaluation import load_jsonl

            pools_rows: dict[str, list[dict[str, Any]]] = {}
            derived_questions: dict[str, str] = {}
            for row in load_jsonl(pools_path):
                qid = row["query_id"]
                pools_rows.setdefault(qid, []).append(row)
                if "question" in row and qid not in derived_questions:
                    derived_questions[qid] = row["question"]
            raw_queries = {q["query_id"]: derived_questions.get(q["query_id"], q["question"]) for q in load_jsonl(settings.paths.retrieval_queries_path)}
            qid_sel = st.selectbox("Select Evaluation Query", options=sorted(pools_rows.keys()))
            st.write(f"**Query ({qid_sel}):** {raw_queries.get(qid_sel, '')}")

            available_models: dict[str, pathlib.Path | str] = {
                "Pretrained Cross-Encoder (ms-marco-MiniLM-L-6-v2)": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            }
            if (ft_reranker_dir / "config.json").exists():
                available_models["Frozen Fine-Tuned (With Hard Negatives)"] = ft_reranker_dir
            if (settings.paths.models_dir / "reranker_without_hard_neg" / "config.json").exists():
                available_models["Frozen Fine-Tuned (Without Hard Negatives)"] = (
                    settings.paths.models_dir / "reranker_without_hard_neg"
                )

            chosen_reranker = st.selectbox("Reranker Model", options=list(available_models.keys()))
            if st.button("Compare Hybrid Baseline vs Selected Reranker", key="btn_rerank"):
                from vaidh.reranker import CrossEncoderReranker, load_fixed_hybrid_pools

                pool = load_fixed_hybrid_pools(pools_path)[qid_sel]
                reranker = CrossEncoderReranker(
                    available_models[chosen_reranker],
                    method_label=chosen_reranker,
                    cache_dir=settings.paths.models_dir / "hf",
                )
                reranked = reranker.rerank(raw_queries.get(qid_sel, ""), pool, top_k=5)
                reranker.unload()

                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown("**Hybrid Baseline Top-5**")
                    for h in pool[:5]:
                        st.markdown(f"- #{h.rank} `{h.document_id}` (`{h.chunk_id}`, RRF={h.score})")
                with col_b:
                    st.markdown(f"**{chosen_reranker} Top-5**")
                    for h in reranked:
                        st.markdown(f"- #{h.rank} `{h.document_id}` (`{h.chunk_id}`, score={h.score})")

            if t3_metrics_path.exists():
                with st.expander("Task 3 Aggregate Public Eval Metrics (Q01–Q10)"):
                    st.json(json.loads(t3_metrics_path.read_text(encoding="utf-8"))["aggregate_metrics"])

    # -----------------------------------------------------------------------
    # Tab 5: Client Matter Workspace
    # -----------------------------------------------------------------------
    with tabs[4]:
        st.subheader(f"Client Matter Workspace — Active Matter: `{active_matter}`")
        client_docs = svc.list_client_documents(active_matter)
        st.markdown(f"**Visible Private Documents for `{active_matter}` ({len(client_docs)}):**")
        for d in client_docs:
            st.markdown(
                f"- `{d['document_id']}` | `{d['filename']}` | version=`{d['version_id']}` | source=`{d['source_file']}`"
            )

        st.divider()
        st.markdown("### Matter-Scoped Invoice / Payment QA")
        default_inv_q = "What amount and payment date do documents state for INV-2026-017?"
        inv_query = st.text_input("Client Document Question", value=default_inv_q, key="inv_q_input")
        reply_ver_override = None
        if active_matter == "matter-a":
            reply_ver_override = st.selectbox(
                "Client A Reply Version to Inspect",
                options=["v2", "v1"],
                index=0,
                help="Active Client A reply is v2 (response_v2.pdf, 30 March 2026). Switching allows inspecting v1 (28 March 2026) without altering history.",
            )
        if st.button("Run Matter-Scoped QA", key="btn_matter_qa"):
            qa_res = svc.answer_invoice_question(
                active_matter_id=active_matter,
                query=inv_query,
                preferred_response_version=reply_ver_override,
                use_cache=True,
            )
            st.session_state["matter_state_qa"] = qa_res
        if "matter_state_qa" in st.session_state:
            qa = st.session_state["matter_state_qa"]
            st.success(qa["answer_text"])
            st.caption(f"{qa['scope_note']} | Cache Hit: `{qa['cache_hit']}` | Active Versions: `{qa['active_versions']}`")
            st.json(qa["findings"])

        st.divider()
        if active_matter == "matter-a":
            st.markdown("### Client A Document Comparison & C01–C09 Claim Checks")
            if st.button("Run Dynamic Client A Comparison", key="btn_cmp_a"):
                st.session_state["matter_state_cmp"] = svc.get_client_comparison("matter-a")
            if "matter_state_cmp" in st.session_state:
                cmp = st.session_state["matter_state_cmp"]
                st.markdown("**Petition vs Corrected Reply (v2)**")
                st.dataframe(
                    [
                        {
                            "field": r["field"],
                            "petition_value": str(r["petition"]["value"]),
                            "response_v2_value": str(r["response"]["value"]),
                            "status": r["comparison_status"],
                        }
                        for r in cmp["petition_vs_response_v2"]
                    ],
                    width="stretch",
                )
                st.markdown("**Reply Revision Diff (v1 vs v2)**")
                st.dataframe(
                    [
                        {
                            "field": d["field"],
                            "v1_value": str(d["v1_value"]),
                            "v2_value": str(d["v2_value"]),
                            "changed": d["changed"],
                            "truth_note": d["truth_note"],
                        }
                        for d in cmp["response_v1_vs_v2_diff"]
                    ],
                    width="stretch",
                )

            if st.button("Run C01–C09 Claim Verification", key="btn_claims"):
                from vaidh.verification import evaluate_claim_checks

                st.session_state["matter_state_claims"] = evaluate_claim_checks(settings)
            if "matter_state_claims" in st.session_state:
                ce = st.session_state["matter_state_claims"]
                st.write(ce["metrics"])
                st.dataframe(ce["predictions"], width="stretch")
        else:
            st.info(
                "Client A comparisons, C01–C09 claim checks, and Client A meeting minutes belong to `matter-a` "
                "and are strictly blocked while `matter-b` is active."
            )

        st.divider()
        if st.button("Test Cross-Matter Isolation Guard (Deliberate Violation Probe)", key="btn_iso_probe"):
            other_doc = "matter-b-note" if active_matter == "matter-a" else "matter-a-petition"
            decision = guard.check_document_access(active_matter, other_doc, allow_public=False)
            guard.record_security_audit(event_type="ui_cross_matter_probe_blocked", decision=decision)
            st.error(f"BLOCKED & LOGGED: `{decision.reason}` (No foreign document text exposed.)")

    # -----------------------------------------------------------------------
    # Tab 6: Meeting Minutes
    # -----------------------------------------------------------------------
    with tabs[5]:
        st.subheader("Contextual 12-Role Legal Meeting Minutes")
        if active_matter != "matter-a":
            decision = guard.check_meeting_access(active_matter, "matter-a-meeting")
            guard.record_security_audit(event_type="ui_meeting_tab_blocked", decision=decision)
            st.error(
                f"Access Denied: `{decision.reason}` "
                "Client A's `public_eval` meeting transcript and minutes are strictly private to `matter-a`."
            )
        else:
            try:
                minutes_data = svc.get_meeting_minutes("matter-a")
                st.caption(
                    f"Meeting ID: `{minutes_data['meeting_id']}` | Date: `{minutes_data['meeting_date']}` | "
                    f"Spans Classified: `{minutes_data['total_spans_classified']}`"
                )
                m = minutes_data["minutes"]
                st.markdown("### Decisions Made")
                for d in m["decisions"]:
                    c = d["citation"]
                    st.markdown(f"- **{c['turn_id']} ({c['speaker']}):** {d['decision']} *[{c['span_id']}, {c['offset_start']}..{c['offset_end']}]*")

                st.markdown("### Proposals & Tentative Suggestions (Not Committed Actions)")
                for p in m["proposals_and_tentative_suggestions"]:
                    c = p["citation"]
                    note = f" — *{p['later_context']}*" if p.get("later_context") else ""
                    st.markdown(f"- **{c['turn_id']} ({c['speaker']}):** {p['proposal']} (`{p['status']}`){note} *[{c['span_id']}]*")

                st.markdown("### Action Items (Preserving 'Not stated' Assignees & Deadlines)")
                st.dataframe(
                    [
                        {
                            "turn_span": f"{a['citation']['turn_id']}/{a['citation']['span_id']}",
                            "action": a["action"],
                            "assignee": a["assignee"],
                            "deadline": a["deadline"],
                            "offsets": f"{a['citation']['offset_start']}..{a['citation']['offset_end']}",
                        }
                        for a in m["action_items"]
                    ],
                    width="stretch",
                )

                st.markdown("### Revisions & Rejected Proposals")
                for r in m["revisions_and_cancellations"]:
                    st.markdown(f"- **{r['citation']['turn_id']}:** {r['summary']} *[{r['citation']['span_id']}]*")
            except FileNotFoundError as exc:
                st.warning(str(exc))

            t4_m_path = settings.paths.workspace_eval_dir / "task4_meeting_metrics.json"
            if t4_m_path.exists():
                with st.expander("Task 4 Initial vs Fine-Tuned 12-Class Macro-F1 Metrics"):
                    t4m = json.loads(t4_m_path.read_text(encoding="utf-8"))
                    st.json(
                        {
                            "splits": t4m["splits"],
                            "initial_macro_f1": t4m["public_eval_comparison"]["initial_model"]["macro_f1"],
                            "finetuned_macro_f1": t4m["public_eval_comparison"]["finetuned_model"]["macro_f1"],
                        }
                    )

    # -----------------------------------------------------------------------
    # Tab 7: Audit & Performance
    # -----------------------------------------------------------------------
    with tabs[6]:
        st.subheader("Versioning Lineage, Security Audit, Optimization & Failure Recovery")

        st.markdown("### 1. Matter-Scoped Version History & Pinned Citations")
        vm = VersionManager(settings.paths.indexes_dir / "document_versions.sqlite")
        matter_versions = vm.list_matter_documents(active_matter)
        st.dataframe(
            [
                {
                    "document_id": v.document_id,
                    "version_id": v.version_id,
                    "filename": v.filename,
                    "is_active": v.is_active,
                    "sha256_prefix": v.sha256[:12],
                }
                for v in matter_versions
            ],
            width="stretch",
        )
        if active_matter == "matter-a":
            col_v1, col_v2 = st.columns(2)
            with col_v1:
                try:
                    c1 = vm.resolve_citation("cit-matter-a-response-v1-payment", active_matter_id="matter-a", guard=guard)
                    st.info(
                        f"**Pinned v1 Citation (`cit-matter-a-response-v1-payment`):**\n\n"
                        f"Text: `{c1.cited_text}`\n\n"
                        f"Superseded: `{c1.is_superseded}` | Notice: `{c1.superseded_notice}`"
                    )
                except KeyError as exc:
                    st.warning(str(exc))
            with col_v2:
                try:
                    c2 = vm.resolve_citation("cit-matter-a-response-v2-payment", active_matter_id="matter-a", guard=guard)
                    st.success(
                        f"**Active v2 Citation (`cit-matter-a-response-v2-payment`):**\n\n"
                        f"Text: `{c2.cited_text}`\n\n"
                        f"Active Version: `{c2.active_version_id}` | Superseded: `{c2.is_superseded}`"
                    )
                except KeyError as exc:
                    st.warning(str(exc))

        st.markdown("### 2. Security Audit Log (`workspace/logs/security_audit.jsonl`)")
        sec_log = settings.paths.logs_dir / "security_audit.jsonl"
        if sec_log.exists():
            audit_rows = [json.loads(l) for l in sec_log.read_text(encoding="utf-8").splitlines() if l.strip()]
            st.dataframe(audit_rows[-20:], width="stretch")
        else:
            st.info("No security audit events recorded yet.")

        st.markdown("### 3. Optimization Benchmark (Before vs After)")
        bench_path = settings.paths.workspace_eval_dir / "task5_benchmark_results.json"
        if bench_path.exists():
            st.json(json.loads(bench_path.read_text(encoding="utf-8")))
        else:
            _render_missing_notice("Task 5 benchmark JSON", bench_path, "python scripts/benchmark_task5.py")

        st.markdown("### 4. Controlled Failure Simulation & Recovery")
        if st.button("Run Controlled Failure & Recovery Simulation (Temp Fixtures Only)", key="btn_fail_sim"):
            from vaidh.verification import run_controlled_failure_simulations

            with st.spinner("Running safe temporary failure simulations..."):
                st.session_state["fail_sim_res"] = run_controlled_failure_simulations(settings)
        fail_log = settings.paths.logs_dir / "failure_recovery.jsonl"
        if "fail_sim_res" in st.session_state:
            st.json(st.session_state["fail_sim_res"])
        elif fail_log.exists():
            st.dataframe(
                [json.loads(l) for l in fail_log.read_text(encoding="utf-8").splitlines() if l.strip()],
                width="stretch",
            )
        else:
            _render_missing_notice("Failure recovery log", fail_log, "python scripts/run_task5.py")


if __name__ == "__main__":
    main()
