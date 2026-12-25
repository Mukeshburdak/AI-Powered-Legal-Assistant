"""Document ingestion, PDF extraction, OCR, NER, chunking, and versioning."""

from vaidh.ingestion.chunker import CorpusChunker, TextChunk, chunk_document_text
from vaidh.ingestion.deduplication import DuplicateCheckResult, DuplicateRegistry, compute_sha256
from vaidh.ingestion.entity_extractor import EntityMention, LegalEntityExtractor
from vaidh.ingestion.ocr_engine import EasyOCREngine, OCRBox, OCRPageResult
from vaidh.ingestion.pdf_extractor import ExtractedDocument, ExtractedPage, PDFExtractor, detect_text_corruption
from vaidh.ingestion.pipeline import Task1Pipeline
from vaidh.ingestion.version_manager import CitationResolution, DocumentVersionRecord, VersionManager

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
