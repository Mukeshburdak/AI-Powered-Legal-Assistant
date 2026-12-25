"""Controlled failure simulation and recovery tests using disposable temporary fixtures."""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from vaidh.config.settings import VaidhSettings
from vaidh.ingestion.pdf_extractor import PDFExtractor
from vaidh.retrieval.dense import DenseRetriever


@dataclass(frozen=True)
class FailureSimulationRecord:
    """Structured diagnostic and recovery record for a simulated failure."""

    scenario_id: str
    failure_type: str
    timestamp_utc: str
    affected_operation: str
    temp_fixture_path: str
    detected_error: str
    recovery_action: str
    recovered: bool
    post_recovery_verification: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_controlled_failure_simulations(settings: VaidhSettings) -> dict[str, Any]:
    """Run safe failure-and-recovery simulations strictly inside a disposable temp directory."""
    records: list[FailureSimulationRecord] = []

    with tempfile.TemporaryDirectory(prefix="vaidh_failure_sim_") as tmp_dir_str:
        tmp_dir = pathlib.Path(tmp_dir_str)

        # 1. Corrupt FAISS cache artifact -> automatic checksum verification + safe rebuild/load
        cache_tmp = tmp_dir / "dense_cache_corrupt"
        cache_tmp.mkdir(parents=True, exist_ok=True)
        subset_chunks_path = tmp_dir / "sample_chunks.jsonl"
        sample_lines = []
        with (settings.paths.indexes_dir / "corpus_chunks.jsonl").open("r", encoding="utf-8") as handle:
            for idx, line in enumerate(handle):
                if idx >= 12:
                    break
                if line.strip():
                    sample_lines.append(line)
        subset_chunks_path.write_text("".join(sample_lines), encoding="utf-8")

        # Build a tiny valid index in temp dir first, then deliberately corrupt dense_faiss.index
        tiny_retriever = DenseRetriever.build_from_chunks_jsonl(
            subset_chunks_path,
            config=settings.retrieval,
            cache_dir=settings.paths.models_dir / "hf",
        )
        tiny_paths = tiny_retriever.save(cache_tmp, chunks_source_path=subset_chunks_path)
        tiny_paths["faiss_index"].write_bytes(b"CORRUPTED_FAISS_BYTES_DO_NOT_USE")

        corrupt_error = ""
        try:
            DenseRetriever.load(
                cache_tmp,
                config=settings.retrieval,
                cache_dir=settings.paths.models_dir / "hf",
                validate_integrity=True,
                chunks_source_path=subset_chunks_path,
            )
        except Exception as exc:
            corrupt_error = f"{type(exc).__name__}: {exc}"

        rebuilt, cache_status = DenseRetriever.load_or_build_cached(
            index_dir=cache_tmp,
            chunks_jsonl_path=subset_chunks_path,
            config=settings.retrieval,
            cache_dir=settings.paths.models_dir / "hf",
            force_rebuild=False,
        )
        post_hits = rebuilt.search("Section 74 contract penalty", top_k=2)
        rebuilt.unload_model()

        records.append(
            FailureSimulationRecord(
                scenario_id="FS01",
                failure_type="corrupt_cache_artifact",
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                affected_operation="DenseRetriever.load / load_or_build_cached",
                temp_fixture_path=str(tiny_paths["faiss_index"]),
                detected_error=corrupt_error,
                recovery_action=(
                    f"load_or_build_cached detected {cache_status['status']} ({cache_status.get('reason', '')}) "
                    "and atomically rebuilt a clean validated FAISS cache."
                ),
                recovered=bool(post_hits) and cache_status["status"] == "rebuilt",
                post_recovery_verification=(
                    f"Post-recovery search returned {len(post_hits)} hits (top chunk: {post_hits[0].chunk_id})."
                    if post_hits
                    else "No post-recovery hits."
                ),
            )
        )

        # 2. Malformed temporary PDF -> predictable error instead of crash, followed by valid recovery
        bad_pdf = tmp_dir / "malformed_test.pdf"
        bad_pdf.write_bytes(b"%PDF-1.4\n%%MALFORMED_BINARY_NO_XREF_EOF")
        extractor = PDFExtractor(pdf_config=settings.pdf, ocr_engine=None)
        pdf_error = ""
        try:
            extractor.extract_pages(bad_pdf, page_numbers=[1])
        except Exception as exc:
            pdf_error = f"{type(exc).__name__}: {exc}"

        # Verify extraction still works on a copied valid Client A PDF in temp dir
        valid_copy = tmp_dir / "valid_copy.pdf"
        shutil.copy2(settings.paths.client_a_dir / "petition.pdf", valid_copy)
        ok_doc = extractor.extract_pages(valid_copy, page_numbers=[1], document_id="tmp-check")

        records.append(
            FailureSimulationRecord(
                scenario_id="FS02",
                failure_type="malformed_temporary_pdf",
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                affected_operation="PDFExtractor.extract_pages",
                temp_fixture_path=str(bad_pdf),
                detected_error=pdf_error,
                recovery_action="Returned structured extraction exception without crashing; valid pipeline resumed.",
                recovered=len(ok_doc.pages) == 1 and len(ok_doc.pages[0].text) > 100,
                post_recovery_verification=(
                    f"Valid temp PDF extracted {len(ok_doc.pages[0].text)} chars via {ok_doc.pages[0].extraction_method}."
                ),
            )
        )

        # 3. Unavailable preferred dense model -> structured error/fallback check
        from vaidh.config.settings import RetrievalConfig

        bad_cfg = RetrievalConfig(
            dense_model_name=str(tmp_dir / "unavailable-vaidh-model-404"),
            dense_fallback_model_name=str(tmp_dir / "unavailable-vaidh-fallback-404"),
        )
        missing_model_err = ""
        prev_offline = os.environ.get("HF_HUB_OFFLINE")
        os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            tmp_ret = DenseRetriever.build_from_chunks_jsonl(
                subset_chunks_path,
                config=bad_cfg,
                cache_dir=tmp_dir / "empty_hf",
            )
            tmp_ret.unload_model()
        except Exception as exc:
            missing_model_err = f"{type(exc).__name__}: {str(exc)[:240]}"
        finally:
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline

        # Confirm valid cached model still succeeds
        good_ret, _ = DenseRetriever.load_or_build_cached(
            index_dir=cache_tmp,
            chunks_jsonl_path=subset_chunks_path,
            config=settings.retrieval,
            cache_dir=settings.paths.models_dir / "hf",
        )
        good_hits = good_ret.search("contract breach damages", top_k=1)
        good_ret.unload_model()

        records.append(
            FailureSimulationRecord(
                scenario_id="FS03",
                failure_type="unavailable_preferred_model",
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                affected_operation="DenseRetriever._get_model",
                temp_fixture_path=str(tmp_dir / "empty_hf"),
                detected_error=missing_model_err,
                recovery_action="Raised explicit model-load diagnostic instead of returning empty/fabricated vectors; fallback to valid local cache succeeded.",
                recovered=bool(missing_model_err) and bool(good_hits),
                post_recovery_verification=f"Valid cached dense model returned chunk {good_hits[0].chunk_id}." if good_hits else "Failed.",
            )
        )

    settings.paths.logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = settings.paths.logs_dir / "failure_recovery.jsonl"
    with log_path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")

    return {
        "total_scenarios": len(records),
        "all_recovered": all(r.recovered for r in records),
        "log_path": str(log_path),
        "records": [r.to_dict() for r in records],
    }
