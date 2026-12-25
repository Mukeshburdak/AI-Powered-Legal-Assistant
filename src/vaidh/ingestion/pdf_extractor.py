"""PDF text extraction with PyMuPDF, corruption detection, and OCR fallback."""

from __future__ import annotations

import logging
import pathlib
import re
from dataclasses import asdict, dataclass, field
from typing import Any

import pymupdf

from vaidh.config.settings import PDFConfig

logger = logging.getLogger("vaidh.ingestion.pdf_extractor")

DEVANAGARI_VIRAMA_SPACE_RE = re.compile(r"\u094d\s+")
DEVANAGARI_SPACE_MATRA_RE = re.compile(r"\s[\u093e-\u094c\u0902\u0903]")
CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


@dataclass
class ExtractedPage:
    """Extraction result for a single 1-indexed PDF page."""

    document_id: str
    source_file: str
    filename: str
    page_number: int
    language: str
    text: str
    char_count: int
    extraction_method: str
    native_char_count: int
    native_quality_ok: bool
    corruption_reasons: list[str] = field(default_factory=list)
    ocr_time_sec: float | None = None
    ocr_boxes: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExtractedDocument:
    """Structured extraction output for selected PDF pages."""

    document_id: str
    source_file: str
    filename: str
    language: str
    total_pdf_pages: int
    processed_pages: list[int]
    pages: list[ExtractedPage]

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "source_file": self.source_file,
            "filename": self.filename,
            "language": self.language,
            "total_pdf_pages": self.total_pdf_pages,
            "processed_pages": self.processed_pages,
            "pages": [p.to_dict() for p in self.pages],
        }


def detect_text_corruption(
    text: str,
    language: str = "en",
    min_native_chars: int = 25,
) -> tuple[bool, list[str]]:
    """Assess whether native PDF extracted text is missing or corrupted.

    Returns (is_ok, list_of_reasons).
    """
    reasons: list[str] = []
    stripped = text.strip()
    if len(stripped) < min_native_chars:
        reasons.append(f"insufficient_native_text (chars={len(stripped)} < {min_native_chars})")

    if "\ufffd" in text or len(CONTROL_CHAR_RE.findall(text)) > 3:
        reasons.append("replacement_or_control_characters")

    if language == "hi" and stripped:
        virama_breaks = len(DEVANAGARI_VIRAMA_SPACE_RE.findall(text))
        matra_breaks = len(DEVANAGARI_SPACE_MATRA_RE.findall(text))
        if virama_breaks >= 3 or matra_breaks >= 3:
            reasons.append(
                f"corrupted_devanagari_encoding (virama_space={virama_breaks}, space_matra={matra_breaks})"
            )

    return (len(reasons) == 0), reasons


class PDFExtractor:
    """Primary PyMuPDF PDF extractor with quality gating and lazy OCR fallback."""

    def __init__(
        self,
        pdf_config: PDFConfig | None = None,
        ocr_engine: Any = None,
        relative_to: pathlib.Path | None = None,
    ) -> None:
        self.config = pdf_config or PDFConfig()
        self.ocr_engine = ocr_engine
        self.relative_to = relative_to

    def _display_path(self, pdf_path: pathlib.Path) -> str:
        if self.relative_to is not None:
            try:
                return pdf_path.resolve().relative_to(self.relative_to.resolve()).as_posix()
            except ValueError:
                pass
        return pdf_path.as_posix()

    def extract_pages(
        self,
        pdf_path: pathlib.Path | str,
        page_numbers: list[int],
        language: str = "en",
        document_id: str | None = None,
        force_ocr: bool = False,
        allow_ocr_fallback: bool = True,
    ) -> ExtractedDocument:
        """Extract exact 1-indexed pages from a PDF using native text or OCR fallback."""
        path = pathlib.Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {path}")
        if not page_numbers:
            raise ValueError("page_numbers must contain at least one 1-indexed page number.")

        doc_id = document_id or path.stem
        source_file = self._display_path(path)
        extracted_pages: list[ExtractedPage] = []

        try:
            with pymupdf.open(path) as doc:
                total_pages = len(doc)
                for page_num in page_numbers:
                    if page_num < 1 or page_num > total_pages:
                        raise ValueError(
                            f"Requested page {page_num} out of bounds for '{path.name}' (1..{total_pages})."
                        )

                    page = doc[page_num - 1]
                    native_text = page.get_text("text")
                    native_len = len(native_text)
                    quality_ok, reasons = detect_text_corruption(
                        native_text,
                        language=language,
                        min_native_chars=self.config.min_native_chars,
                    )

                    use_ocr = force_ocr or (self.config.detect_corrupted_text and not quality_ok)
                    if use_ocr and allow_ocr_fallback:
                        if self.ocr_engine is None:
                            raise RuntimeError(
                                f"OCR fallback required for '{path.name}' page {page_num} "
                                f"(reasons={reasons}), but no OCR engine is configured."
                            )
                        logger.info(
                            "Switching to OCR for %s p.%d (lang=%s, reasons=%s)",
                            path.name,
                            page_num,
                            language,
                            reasons if not force_ocr else ["forced_ocr"],
                        )
                        ocr_res = self.ocr_engine.ocr_pdf_page(
                            pdf_path=path,
                            page_number=page_num,
                            language=language,
                            source_file=source_file,
                        )
                        extracted_pages.append(
                            ExtractedPage(
                                document_id=doc_id,
                                source_file=source_file,
                                filename=path.name,
                                page_number=page_num,
                                language=language,
                                text=ocr_res.text,
                                char_count=len(ocr_res.text),
                                extraction_method="ocr",
                                native_char_count=native_len,
                                native_quality_ok=quality_ok,
                                corruption_reasons=reasons if not force_ocr else ["forced_ocr"],
                                ocr_time_sec=ocr_res.processing_time_sec,
                                ocr_boxes=[b.to_dict() for b in ocr_res.boxes],
                            )
                        )
                    else:
                        extracted_pages.append(
                            ExtractedPage(
                                document_id=doc_id,
                                source_file=source_file,
                                filename=path.name,
                                page_number=page_num,
                                language=language,
                                text=native_text,
                                char_count=native_len,
                                extraction_method="native_pdf",
                                native_char_count=native_len,
                                native_quality_ok=quality_ok,
                                corruption_reasons=reasons,
                            )
                        )
        except (FileNotFoundError, ValueError, RuntimeError):
            raise
        except Exception as exc:
            raise RuntimeError(f"Failed to read PDF '{path}': {exc}") from exc

        return ExtractedDocument(
            document_id=doc_id,
            source_file=source_file,
            filename=path.name,
            language=language,
            total_pdf_pages=total_pages,
            processed_pages=list(page_numbers),
            pages=extracted_pages,
        )
