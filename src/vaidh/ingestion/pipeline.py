"""End-to-end Task 1 Document Processing Pipeline orchestration."""

from __future__ import annotations

import json
import logging
import pathlib
from typing import Any

from vaidh.config.settings import VaidhSettings, get_settings, setup_logging
from vaidh.evaluation.ocr_metrics import evaluate_ocr_predictions
from vaidh.ingestion.chunker import CorpusChunker
from vaidh.ingestion.deduplication import DuplicateRegistry
from vaidh.ingestion.entity_extractor import LegalEntityExtractor
from vaidh.ingestion.ocr_engine import EasyOCREngine
from vaidh.ingestion.pdf_extractor import PDFExtractor
from vaidh.ingestion.version_manager import VersionManager

logger = logging.getLogger("vaidh.ingestion.pipeline")


class Task1Pipeline:
    """Orchestrates Task 1 ingestion, OCR, NER, dedup, versioning, chunking, and reporting."""

    def __init__(self, settings: VaidhSettings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.paths.ensure_workspace_dirs()
        setup_logging(self.settings)

        self.ocr_engine = EasyOCREngine(
            config=self.settings.ocr,
            render_dpi=self.settings.pdf.render_dpi,
            model_dir=self.settings.paths.models_dir / self.settings.ocr.model_storage_subdir,
        )
        self.pdf_extractor = PDFExtractor(
            pdf_config=self.settings.pdf,
            ocr_engine=self.ocr_engine,
            relative_to=self.settings.paths.dataset_root,
        )
        self.entity_extractor = LegalEntityExtractor()
        self.dedup_registry = DuplicateRegistry(
            registry_path=self.settings.paths.indexes_dir / "duplicate_registry.json",
            relative_to=self.settings.paths.dataset_root,
        )
        self.version_manager = VersionManager(
            db_path=self.settings.paths.indexes_dir / "document_versions.sqlite",
        )
        self.chunker = CorpusChunker(config=self.settings.chunking)

    def _load_required_inputs(self) -> dict[str, Any]:
        return json.loads(self.settings.paths.required_inputs_path.read_text(encoding="utf-8"))

    def _load_manifest_by_path(self) -> dict[str, dict[str, Any]]:
        raw = json.loads(self.settings.paths.document_manifest_path.read_text(encoding="utf-8"))
        by_path: dict[str, dict[str, Any]] = {}
        for section in ("public_raw_documents", "private_matter_documents"):
            for entry in raw.get(section, []):
                by_path[entry["path"]] = {**entry, "section": section}
        return by_path

    def run(self, chunk_corpus: bool = True) -> dict[str, Any]:
        """Execute full Task 1 pipeline on supplied assignment inputs and save artifacts."""
        paths = self.settings.paths
        req = self._load_required_inputs()
        manifest_by_path = self._load_manifest_by_path()

        processed_docs: list[dict[str, Any]] = []
        ocr_predictions: dict[str, str] = {}
        ocr_timings: list[dict[str, Any]] = []
        entity_summary_by_label: dict[str, int] = {}
        total_entities = 0
        extracted_pages_count = 0
        failed_cases: list[dict[str, Any]] = []

        # 1. Process exact required public PDF pages + all 5 one-page client PDFs
        targets: list[dict[str, Any]] = []
        for sample in req["pdf_processing_samples"]:
            m = manifest_by_path.get(sample["path"], {})
            targets.append(
                {
                    "path": sample["path"],
                    "pages": sample["pages"],
                    "language": sample["language"],
                    "document_id": m.get("document_id", pathlib.Path(sample["path"]).stem),
                    "version_id": m.get("version_id", "v1"),
                    "matter_id": "public_shared",
                    "doc_category": "public_statute_or_scan",
                    "is_active": True,
                    "revision_of": None,
                }
            )

        for matter_key, client_paths in (("matter-a", req["client_files"]["client_a"]), ("matter-b", req["client_files"]["client_b"])):
            for rel_path in client_paths:
                m = manifest_by_path.get(rel_path, {})
                targets.append(
                    {
                        "path": rel_path,
                        "pages": [1],
                        "language": m.get("language", "en"),
                        "document_id": m["document_id"],
                        "version_id": m["version_id"],
                        "matter_id": m["matter_id"],
                        "doc_category": "client_private_document",
                        "is_active": bool(m.get("active_at_start", True)),
                        "revision_of": m.get("revision_of"),
                    }
                )

        # Register duplicate pair check first (never extracts duplicate pages again)
        dup_cfg = req["duplicate_check"]
        dup_orig_res = self.dedup_registry.register_file(
            paths.dataset_root / dup_cfg["original"],
            document_id=manifest_by_path[dup_cfg["original"]]["document_id"],
        )
        dup_alias_res = self.dedup_registry.register_file(
            paths.dataset_root / dup_cfg["alias"],
            document_id=manifest_by_path[dup_cfg["alias"]]["document_id"],
        )

        # Process each required target
        for target in targets:
            rel_path = target["path"]
            abs_path = paths.dataset_root / rel_path
            try:
                dup_res = self.dedup_registry.register_file(abs_path, document_id=target["document_id"])
                extracted_doc = self.pdf_extractor.extract_pages(
                    pdf_path=abs_path,
                    page_numbers=target["pages"],
                    language=target["language"],
                    document_id=target["document_id"],
                )

                doc_entities: list[dict[str, Any]] = []
                for page in extracted_doc.pages:
                    extracted_pages_count += 1
                    if page.extraction_method == "ocr":
                        ocr_predictions[target["document_id"]] = page.text
                        ocr_timings.append(
                            {
                                "document_id": target["document_id"],
                                "source_file": rel_path,
                                "page_number": page.page_number,
                                "language": page.language,
                                "ocr_time_sec": page.ocr_time_sec,
                                "char_count": page.char_count,
                                "box_count": len(page.ocr_boxes),
                            }
                        )
                        ocr_out = paths.ocr_dir / f"{target['document_id']}_p{page.page_number}.json"
                        ocr_out.write_text(json.dumps(page.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

                    mentions = self.entity_extractor.extract(
                        text=page.text,
                        document_id=target["document_id"],
                        version_id=target["version_id"],
                        page_number=page.page_number,
                        language=page.language,
                    )
                    for m in mentions:
                        entity_summary_by_label[m.label] = entity_summary_by_label.get(m.label, 0) + 1
                        total_entities += 1
                        doc_entities.append(m.to_dict())

                # Save extracted document JSON
                safe_name = f"{target['document_id']}_{target['version_id']}"
                extracted_out = paths.extracted_dir / f"{safe_name}.json"
                extracted_out.write_text(
                    json.dumps(
                        {
                            "document_category": target["doc_category"],
                            "matter_id": target["matter_id"],
                            "version_id": target["version_id"],
                            "sha256": dup_res.sha256,
                            **extracted_doc.to_dict(),
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )

                # Save entity mentions JSON
                entities_out = paths.entities_dir / f"{safe_name}_entities.json"
                entities_out.write_text(json.dumps(doc_entities, indent=2, ensure_ascii=False), encoding="utf-8")

                # Register document version in SQLite VersionManager
                joined_text = "\n".join(p.text for p in extracted_doc.pages)
                self.version_manager.register_version(
                    document_id=target["document_id"],
                    matter_id=target["matter_id"],
                    version_id=target["version_id"],
                    filename=abs_path.name,
                    source_file=rel_path,
                    sha256=dup_res.sha256,
                    text=joined_text,
                    is_active=target["is_active"],
                    revision_of=target["revision_of"],
                    metadata={
                        "doc_category": target["doc_category"],
                        "language": target["language"],
                        "processed_pages": target["pages"],
                        "extraction_methods": [p.extraction_method for p in extracted_doc.pages],
                    },
                )

                processed_docs.append(
                    {
                        "document_id": target["document_id"],
                        "version_id": target["version_id"],
                        "matter_id": target["matter_id"],
                        "source_file": rel_path,
                        "pages": target["pages"],
                        "extraction_methods": [p.extraction_method for p in extracted_doc.pages],
                        "entity_count": len(doc_entities),
                    }
                )
            except Exception as exc:  # pragma: no cover - diagnostic error capture
                logger.exception("Task 1 failed on %s", rel_path)
                failed_cases.append({"source_file": rel_path, "error": repr(exc)})

        # Free OCR / spaCy models after extraction phase to keep RAM clean
        self.ocr_engine.unload()
        self.entity_extractor.unload()

        # 2. Evaluate controlled OCR against ground truth
        ocr_eval_report = evaluate_ocr_predictions(
            predictions_by_doc_id={
                "controlled-ocr-en": ocr_predictions.get("controlled-ocr-en", ""),
                "controlled-ocr-hi": ocr_predictions.get("controlled-ocr-hi", ""),
            },
            ground_truth_path=paths.ocr_ground_truth_path,
            output_json_path=paths.metrics_dir / "ocr_evaluation.json",
        )

        # 3. Verify Client A v1/v2 version switching & citation persistence
        version_test = self._verify_version_lineage()

        # 4. Chunk all 244 canonical corpus records
        if chunk_corpus:
            chunk_result = self.chunker.chunk_corpus(
                documents_path=paths.clean_corpus_path,
                splits_path=paths.splits_path,
                output_jsonl_path=paths.indexes_dir / "corpus_chunks.jsonl",
            )
            chunk_summary = chunk_result["summary"]
        else:
            chunk_summary = {"skipped": True}

        # 5. Assemble and persist Task 1 report
        report: dict[str, Any] = {
            "processed_documents_count": len(processed_docs),
            "processed_documents": processed_docs,
            "extracted_pages_count": extracted_pages_count,
            "ocr_execution_times": ocr_timings,
            "ocr_cer": ocr_eval_report["aggregate"],
            "ocr_document_metrics": [
                {
                    "document_id": d["document_id"],
                    "language": d["language"],
                    "raw_cer": d["raw_cer"],
                    "normalized_cer": d["normalized_cer"],
                    "critical_token_checks": d["critical_token_checks"],
                }
                for d in ocr_eval_report["documents"]
            ],
            "entity_counts": {
                "total": total_entities,
                "by_label": entity_summary_by_label,
            },
            "duplicate_detection": {
                "intentional_pair_detected": dup_alias_res.is_duplicate,
                "sha256": dup_orig_res.sha256,
                "byte_size": dup_orig_res.byte_size,
                "aliases": [a.source_file for a in dup_alias_res.all_aliases],
            },
            "version_management_test": version_test,
            "corpus_chunking": chunk_summary,
            "failed_processing_cases": failed_cases,
        }

        report_path = paths.metrics_dir / "task1_report.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Saved Task 1 report to %s", report_path)
        return report

    def _verify_version_lineage(self) -> dict[str, Any]:
        """Verify v1 citation persists when switching active version to v2 (and reset to v1)."""
        doc_id = "matter-a-response"
        v1 = self.version_manager.get_version(doc_id, "v1")
        v2 = self.version_manager.get_version(doc_id, "v2")
        if v1 is None or v2 is None:
            return {"ok": False, "error": "Missing v1 or v2 in VersionManager"}

        # Ensure v1 starts active, register citation pointing to 28 March 2026 sentence
        self.version_manager.set_active_version(doc_id, "v1")
        cit_before = self.version_manager.register_citation(
            citation_id="cit-matter-a-response-v1-payment",
            document_id=doc_id,
            version_id="v1",
            page=1,
            offset_start=307,
            offset_end=360,
        )

        # Switch active version to v2 (30 March 2026)
        active_v2 = self.version_manager.set_active_version(doc_id, "v2")
        cit_after = self.version_manager.resolve_citation("cit-matter-a-response-v1-payment")

        # Restore v1 as active_at_start so demo starts cleanly with v1
        self.version_manager.set_active_version(doc_id, "v1")

        return {
            "ok": (
                "28 March 2026" in cit_before.cited_text
                and "28 March 2026" in cit_after.cited_text
                and cit_after.is_superseded is True
                and cit_after.active_version_id == "v2"
                and "30 March 2026" in active_v2.text
            ),
            "v1_active_before": cit_before.active_version_id,
            "v1_cited_text_after_switch": cit_after.cited_text,
            "is_superseded_after_switch": cit_after.is_superseded,
            "superseded_notice": cit_after.superseded_notice,
            "v2_text_contains_30_march": "30 March 2026" in v2.text,
            "restored_active_at_start": "v1",
        }
