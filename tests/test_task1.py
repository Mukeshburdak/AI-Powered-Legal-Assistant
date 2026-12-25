"""Comprehensive pytest suite for Stage 3 / Task 1 Document Processing Engine."""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vaidh.config import ChunkConfig, get_settings
from vaidh.evaluation import compute_cer, compute_edit_counts, evaluate_ocr_predictions
from vaidh.ingestion import (
    CorpusChunker,
    DuplicateRegistry,
    EasyOCREngine,
    LegalEntityExtractor,
    PDFExtractor,
    VersionManager,
    chunk_document_text,
    compute_sha256,
    detect_text_corruption,
)


@pytest.fixture(scope="module")
def settings():
    return get_settings(PROJECT_ROOT)


@pytest.fixture(scope="module")
def ocr_engine(settings):
    engine = EasyOCREngine(
        config=settings.ocr,
        render_dpi=settings.pdf.render_dpi,
        model_dir=settings.paths.models_dir / settings.ocr.model_storage_subdir,
    )
    yield engine
    engine.unload()


@pytest.fixture(scope="module")
def pdf_extractor(settings, ocr_engine):
    return PDFExtractor(
        pdf_config=settings.pdf,
        ocr_engine=ocr_engine,
        relative_to=settings.paths.dataset_root,
    )


@pytest.fixture(scope="module")
def entity_extractor():
    extractor = LegalEntityExtractor()
    yield extractor
    extractor.unload()


# ---------------------------------------------------------------------------
# 1. Native PDF Extraction
# ---------------------------------------------------------------------------
def test_native_pdf_extraction_english_statute_and_clients(settings, pdf_extractor):
    en_statute = settings.paths.raw_pdfs_dir / "statute-contract_source_en.pdf"
    doc_en = pdf_extractor.extract_pages(en_statute, page_numbers=[31], language="en", document_id="statute-contract-en")
    assert doc_en.processed_pages == [31]
    assert len(doc_en.pages) == 1
    p31 = doc_en.pages[0]
    assert p31.page_number == 31
    assert p31.filename == "statute-contract_source_en.pdf"
    assert p31.extraction_method == "native_pdf"
    assert p31.native_quality_ok is True
    assert "reasonable compensation" in p31.text

    # Client A & B 1-page native PDFs
    client_pdfs = [
        (settings.paths.client_a_dir / "petition.pdf", "INR 80,000"),
        (settings.paths.client_a_dir / "response_v1.pdf", "28 March 2026"),
        (settings.paths.client_a_dir / "response_v2.pdf", "30 March 2026"),
        (settings.paths.client_b_dir / "private_note.pdf", "Malabar Trading"),
        (settings.paths.client_b_dir / "response.pdf", "Coastal Devices"),
    ]
    for path, expected_phrase in client_pdfs:
        res = pdf_extractor.extract_pages(path, page_numbers=[1], language="en")
        assert res.pages[0].extraction_method == "native_pdf"
        assert res.pages[0].page_number == 1
        assert expected_phrase in res.pages[0].text


# ---------------------------------------------------------------------------
# 2. English & Hindi OCR + Corruption Fallback
# ---------------------------------------------------------------------------
def test_english_ocr_controlled_scan(settings, pdf_extractor):
    scan_en = settings.paths.raw_pdfs_dir / "controlled_ocr_en_scan.pdf"
    doc = pdf_extractor.extract_pages(scan_en, page_numbers=[1], language="en", document_id="controlled-ocr-en")
    page = doc.pages[0]
    assert page.extraction_method == "ocr"
    assert page.native_char_count == 0
    assert page.ocr_time_sec is not None and page.ocr_time_sec > 0
    assert len(page.ocr_boxes) > 0
    assert "80,000" in page.text
    assert "NOT" in page.text.upper()


def test_hindi_ocr_controlled_scan_and_corrupted_statute_fallback(settings, pdf_extractor):
    scan_hi = settings.paths.raw_pdfs_dir / "controlled_ocr_hi_scan.pdf"
    doc_scan = pdf_extractor.extract_pages(scan_hi, page_numbers=[1], language="hi", document_id="controlled-ocr-hi")
    p_scan = doc_scan.pages[0]
    assert p_scan.extraction_method == "ocr"
    assert p_scan.ocr_time_sec is not None and p_scan.ocr_time_sec > 0
    assert "नहीं" in p_scan.text
    assert "80,000" in p_scan.text or "८०,०००" in p_scan.text

    # Corrupted native Hindi statute page 2 must automatically switch to OCR
    statute_hi = settings.paths.raw_pdfs_dir / "statute_contract_source_hi.pdf"
    doc_statute = pdf_extractor.extract_pages(statute_hi, page_numbers=[2], language="hi", document_id="statute-hi")
    p2 = doc_statute.pages[0]
    assert p2.native_quality_ok is False
    assert p2.extraction_method == "ocr"
    assert p2.page_number == 2
    assert any("corrupted_devanagari_encoding" in r for r in p2.corruption_reasons)
    assert "संविदा" in p2.text


def test_detect_text_corruption_clean_vs_garbled():
    ok_clean, reasons_clean = detect_text_corruption(
        "यह केवल मूल्यांकन के लिए बनाया गया पृष्ठ है। चालान का पूरा भुगतान नहीं हुआ है।",
        language="hi",
    )
    assert ok_clean is True and reasons_clean == []

    ok_bad, reasons_bad = detect_text_corruption(
        "विकल् प अन् य िून् य प्रितणिीय िहीं अध् याय",
        language="hi",
    )
    assert ok_bad is False
    assert len(reasons_bad) == 1


# ---------------------------------------------------------------------------
# 3. OCR Evaluation Metrics
# ---------------------------------------------------------------------------
def test_ocr_metrics_calculation_and_ground_truth(settings, pdf_extractor, tmp_path):
    cer, counts = compute_cer("INR 80,000 not paid", "INR 80,000 not paid", normalization="raw")
    assert cer == 0.0 and counts.total_edits == 0

    counts_edit = compute_edit_counts("abcde", "abxdfg")
    assert counts_edit.substitutions >= 1
    assert counts_edit.insertions >= 1
    assert counts_edit.total_edits == 3  # c->x, e->f, +g

    en_doc = pdf_extractor.extract_pages(
        settings.paths.raw_pdfs_dir / "controlled_ocr_en_scan.pdf", [1], language="en", document_id="controlled-ocr-en"
    )
    hi_doc = pdf_extractor.extract_pages(
        settings.paths.raw_pdfs_dir / "controlled_ocr_hi_scan.pdf", [1], language="hi", document_id="controlled-ocr-hi"
    )
    out_json = tmp_path / "ocr_eval.json"
    eval_res = evaluate_ocr_predictions(
        predictions_by_doc_id={
            "controlled-ocr-en": en_doc.pages[0].text,
            "controlled-ocr-hi": hi_doc.pages[0].text,
        },
        ground_truth_path=settings.paths.ocr_ground_truth_path,
        output_json_path=out_json,
    )
    assert eval_res["sample_size"] == 2
    assert out_json.exists()
    assert 0.0 <= eval_res["aggregate"]["macro_normalized_cer"] < 0.25


# ---------------------------------------------------------------------------
# 4. Legal Entity Extraction (Amounts, Dates, Legal Refs, Person/Org, Offsets)
# ---------------------------------------------------------------------------
def test_entity_extraction_amounts_dates_refs_and_spacy_priority(settings, pdf_extractor, entity_extractor):
    pet_doc = pdf_extractor.extract_pages(settings.paths.client_a_dir / "petition.pdf", [1], language="en", document_id="matter-a-petition")
    pet_text = pet_doc.pages[0].text
    entities = entity_extractor.extract(pet_text, document_id="matter-a-petition", version_id="v1", page_number=1, language="en")

    # Every extracted entity must match exact source slice
    for ent in entities:
        assert pet_text[ent.start_char:ent.end_char] == ent.text

    amounts = [e for e in entities if e.label == "AMOUNT"]
    dates = [e for e in entities if e.label == "DATE"]
    orgs = [e for e in entities if e.label == "ORGANIZATION"]

    assert any("480,000" in e.text and e.extraction_method == "regex_rule" for e in amounts)
    assert any("80,000" in e.text and e.extraction_method == "regex_rule" for e in amounts)
    # Generic spaCy ORG must NOT override AMOUNT
    assert not any("INR" in e.text for e in orgs)
    assert any("12 February 2026" in e.text for e in dates)
    assert any("15 March 2026" in e.text for e in dates)
    assert any("Aster Components" in e.text or "Horizon Assemblies" in e.text for e in orgs)


def test_entity_extraction_legal_ref_person_and_hindi(entity_extractor):
    sample_en = (
        "Arjun Mehta cited Section 74 of the Indian Contract Act, 1872 "
        "regarding Rs. 25,000/- on 13.10.2020 and 2026-03-28."
    )
    ents_en = entity_extractor.extract(sample_en, document_id="sample-en", page_number=1, language="en")
    for e in ents_en:
        assert sample_en[e.start_char:e.end_char] == e.text

    assert any(e.label == "LEGAL_REFERENCE" and "Section 74" in e.text for e in ents_en)
    assert any(e.label == "AMOUNT" and "Rs. 25,000/-" in e.text for e in ents_en)
    assert any(e.label == "DATE" and e.text == "13.10.2020" for e in ents_en)
    assert any(e.label == "DATE" and e.text == "2026-03-28" for e in ents_en)
    assert any(e.label == "PERSON" and "Arjun Mehta" in e.text for e in ents_en)

    sample_hi = "धारा 74 के अनुसार कुल चालान राशि 4,80,000 रुपये है और प्राप्त राशि 80,000 रुपये है।"
    ents_hi = entity_extractor.extract(sample_hi, document_id="sample-hi", page_number=1, language="hi")
    for e in ents_hi:
        assert sample_hi[e.start_char:e.end_char] == e.text
    assert any(e.label == "LEGAL_REFERENCE" and "धारा 74" in e.text for e in ents_hi)
    assert any(e.label == "AMOUNT" and "4,80,000 रुपये" in e.text for e in ents_hi)
    assert any(e.label == "AMOUNT" and "80,000 रुपये" in e.text for e in ents_hi)


# ---------------------------------------------------------------------------
# 5. Duplicate Detection
# ---------------------------------------------------------------------------
def test_duplicate_detection_hindi_contract_pair(settings, tmp_path):
    orig = settings.paths.raw_pdfs_dir / "statute_contract_source_hi.pdf"
    dup = settings.paths.raw_pdfs_dir / "statute_contract_source_hi_duplicate.pdf"

    reg = DuplicateRegistry(registry_path=tmp_path / "dup.json", relative_to=settings.paths.dataset_root)
    r1 = reg.register_file(orig, document_id="statute-contract-source-hi")
    r2 = reg.register_file(dup, document_id="statute-contract-source-hi")

    assert r1.is_duplicate is False
    assert r2.is_duplicate is True
    assert r1.sha256 == r2.sha256
    assert {a.filename for a in r2.all_aliases} == {
        "statute_contract_source_hi.pdf",
        "statute_contract_source_hi_duplicate.pdf",
    }
    # Both original files remain intact on disk
    assert orig.exists() and dup.exists()


# ---------------------------------------------------------------------------
# 6. Version Management & Citation Persistence
# ---------------------------------------------------------------------------
def test_version_switching_and_citation_persistence(settings, pdf_extractor, tmp_path):
    v1_path = settings.paths.client_a_dir / "response_v1.pdf"
    v2_path = settings.paths.client_a_dir / "response_v2.pdf"
    v1_text = pdf_extractor.extract_pages(v1_path, [1], language="en", document_id="matter-a-response").pages[0].text
    v2_text = pdf_extractor.extract_pages(v2_path, [1], language="en", document_id="matter-a-response").pages[0].text

    vm = VersionManager(db_path=tmp_path / "versions.sqlite")
    vm.register_version(
        document_id="matter-a-response",
        matter_id="matter-a",
        version_id="v1",
        filename="response_v1.pdf",
        source_file="data/matters/matter-a/response_v1.pdf",
        sha256=compute_sha256(v1_path),
        text=v1_text,
        is_active=True,
    )
    vm.register_version(
        document_id="matter-a-response",
        matter_id="matter-a",
        version_id="v2",
        filename="response_v2.pdf",
        source_file="data/matters/matter-a/response_v2.pdf",
        sha256=compute_sha256(v2_path),
        text=v2_text,
        is_active=False,
        revision_of="v1",
    )

    # Register citation matching C03 in v1 (28 March 2026)
    cit_v1 = vm.register_citation("c03-test", "matter-a-response", "v1", page=1, offset_start=307, offset_end=360)
    assert "28 March 2026" in cit_v1.cited_text
    assert cit_v1.is_superseded is False

    # Switch active version to v2 (30 March 2026)
    active = vm.set_active_version("matter-a-response", "v2")
    assert active.version_id == "v2"
    assert "30 March 2026" in active.text

    # Old citation must still open v1's 28 March 2026 passage AND indicate v2 exists
    cit_after = vm.resolve_citation("c03-test")
    assert cit_after.cited_version_id == "v1"
    assert "28 March 2026" in cit_after.cited_text
    assert cit_after.is_superseded is True
    assert cit_after.active_version_id == "v2"
    assert "v2" in (cit_after.superseded_notice or "")

    # Original v1 stored text was never mutated
    v1_stored = vm.get_version("matter-a-response", "v1")
    assert v1_stored is not None and "28 March 2026" in v1_stored.text


# ---------------------------------------------------------------------------
# 7. Unicode Offsets & Full 244-Record Chunk Reconstruction
# ---------------------------------------------------------------------------
def test_unicode_offset_and_overlapping_chunking():
    # Multi-byte Unicode Devanagari + ligature text
    unicode_text = "धारा 74 — संविदा भंग। " * 30 + "The certiﬁcate was disputed. " * 25
    doc = {
        "document_id": "unicode-test",
        "case_family_id": "fam-test",
        "document_type": "judgment",
        "title": "Unicode Test",
        "court": None,
        "decision_date": None,
        "language": "hi",
        "text": unicode_text,
        "text_sha256": "dummy",
        "page_map": [],
    }
    chunks = chunk_document_text(doc, split="train", config=ChunkConfig(chunk_size=300, chunk_overlap=60, boundary_snap_window=40, min_chunk_chars=30))
    assert len(chunks) >= 3
    for c in chunks:
        assert unicode_text[c.offset_start:c.offset_end] == c.text
    # Overlapping check: chunk 1 starts before chunk 0 ends
    assert chunks[1].offset_start < chunks[0].offset_end


def test_full_244_corpus_chunk_reconstruction(settings, tmp_path):
    chunker = CorpusChunker(config=settings.chunking)
    out_path = tmp_path / "chunks.jsonl"
    res = chunker.chunk_corpus(
        documents_path=settings.paths.clean_corpus_path,
        splits_path=settings.paths.splits_path,
        output_jsonl_path=out_path,
    )
    summary = res["summary"]
    assert summary["records_processed"] == 244
    assert summary["total_source_words"] == 1_000_000
    assert summary["offset_reconstruction_mismatches"] == 0
    assert summary["total_chunks"] > 244
    assert out_path.exists()

    # Check statute page_map linkage preserved
    statute_chunks = [c for c in res["chunks"] if c.document_id == "statute-contract-extract"]
    assert len(statute_chunks) > 0
    assert any(31 in c.page_numbers for c in statute_chunks)


# ---------------------------------------------------------------------------
# 8. Error Handling
# ---------------------------------------------------------------------------
def test_error_handling_cases(settings, pdf_extractor, ocr_engine, tmp_path):
    # Missing PDF
    with pytest.raises(FileNotFoundError):
        pdf_extractor.extract_pages(tmp_path / "nonexistent.pdf", [1])

    # Out-of-bounds page number
    with pytest.raises(ValueError):
        pdf_extractor.extract_pages(settings.paths.client_a_dir / "petition.pdf", [99])

    # Corrupt/unreadable PDF bytes
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"not a valid pdf header at all")
    with pytest.raises(RuntimeError):
        pdf_extractor.extract_pages(bad_pdf, [1])

    # Empty OCR image handled gracefully
    empty_res = ocr_engine.ocr_image(np.zeros((0, 0, 3), dtype=np.uint8), language="en", source_file="empty.png")
    assert empty_res.is_empty is True
    assert empty_res.text == ""

    # Unsupported CER normalization rule
    with pytest.raises(ValueError):
        compute_cer("abc", "abc", normalization="invalid_mode")
