"""Document ingestion, PDF extraction, OCR, NER, chunking, and versioning (lazy exports)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vaidh.ingestion.chunker import CorpusChunker, TextChunk, chunk_document_text
    from vaidh.ingestion.deduplication import DuplicateCheckResult, DuplicateRegistry, compute_sha256
    from vaidh.ingestion.entity_extractor import EntityMention, LegalEntityExtractor
    from vaidh.ingestion.ocr_engine import EasyOCREngine, OCRBox, OCRPageResult
    from vaidh.ingestion.pdf_extractor import ExtractedDocument, ExtractedPage, PDFExtractor, detect_text_corruption
    from vaidh.ingestion.pipeline import Task1Pipeline
    from vaidh.ingestion.version_manager import CitationResolution, DocumentVersionRecord, VersionManager

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CitationResolution": ("vaidh.ingestion.version_manager", "CitationResolution"),
    "CorpusChunker": ("vaidh.ingestion.chunker", "CorpusChunker"),
    "DocumentVersionRecord": ("vaidh.ingestion.version_manager", "DocumentVersionRecord"),
    "DuplicateCheckResult": ("vaidh.ingestion.deduplication", "DuplicateCheckResult"),
    "DuplicateRegistry": ("vaidh.ingestion.deduplication", "DuplicateRegistry"),
    "EasyOCREngine": ("vaidh.ingestion.ocr_engine", "EasyOCREngine"),
    "EntityMention": ("vaidh.ingestion.entity_extractor", "EntityMention"),
    "ExtractedDocument": ("vaidh.ingestion.pdf_extractor", "ExtractedDocument"),
    "ExtractedPage": ("vaidh.ingestion.pdf_extractor", "ExtractedPage"),
    "LegalEntityExtractor": ("vaidh.ingestion.entity_extractor", "LegalEntityExtractor"),
    "OCRBox": ("vaidh.ingestion.ocr_engine", "OCRBox"),
    "OCRPageResult": ("vaidh.ingestion.ocr_engine", "OCRPageResult"),
    "PDFExtractor": ("vaidh.ingestion.pdf_extractor", "PDFExtractor"),
    "Task1Pipeline": ("vaidh.ingestion.pipeline", "Task1Pipeline"),
    "TextChunk": ("vaidh.ingestion.chunker", "TextChunk"),
    "VersionManager": ("vaidh.ingestion.version_manager", "VersionManager"),
    "chunk_document_text": ("vaidh.ingestion.chunker", "chunk_document_text"),
    "compute_sha256": ("vaidh.ingestion.deduplication", "compute_sha256"),
    "detect_text_corruption": ("vaidh.ingestion.pdf_extractor", "detect_text_corruption"),
}

__all__ = [
    "CitationResolution",
    "CorpusChunker",
    "DocumentVersionRecord",
    "DuplicateCheckResult",
    "DuplicateRegistry",
    "EasyOCREngine",
    "EntityMention",
    "ExtractedDocument",
    "ExtractedPage",
    "LegalEntityExtractor",
    "OCRBox",
    "OCRPageResult",
    "PDFExtractor",
    "Task1Pipeline",
    "TextChunk",
    "VersionManager",
    "chunk_document_text",
    "compute_sha256",
    "detect_text_corruption",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
