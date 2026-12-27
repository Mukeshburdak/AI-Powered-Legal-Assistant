"""Streamed structural PDF validation and filename sanitization for Phase 2A.3 uploads."""

from __future__ import annotations

import hashlib
import ntpath
import os
import pathlib
import posixpath
import re
import tempfile
from dataclasses import dataclass
from typing import BinaryIO
from urllib.parse import quote

import pymupdf

DEFAULT_MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MiB
DEFAULT_MAX_PDF_PAGES = 200
STREAM_CHUNK_BYTES = 65536

_PDF_HEADER_SCAN_BYTES = 1024
_PDF_EOF_SCAN_BYTES = 4096
_PDF_MAGIC_RE = re.compile(rb"%PDF-[12]\.\d")
_ALLOWED_PDF_MIME_TYPES = frozenset({"application/pdf", "application/x-pdf"})
_CONTROL_AND_DANGEROUS_RE = re.compile(r'[\x00-\x1f\x7f"\\/:*?<>|;]+')
# Only treat genuinely unrecoverable structural corruption warnings as fatal; benign warnings (e.g. font/BOM notices) are allowed when pages parse cleanly
_UNRECOVERABLE_MUPDF_WARN_RE = re.compile(
    r"(?:cannot find startxref|broken xref|repairing pdf document|no objects found|cannot recognize version marker)",
    re.IGNORECASE,
)


def _has_valid_pdf_header_window(window: bytes) -> bool:
    """Validate %PDF-1.x / %PDF-2.x appears within the first 1024 bytes without binary polyglot prefixes."""
    match = _PDF_MAGIC_RE.search(window[:_PDF_HEADER_SCAN_BYTES])
    if match is None:
        return False
    prefix = window[: match.start()]
    if prefix.startswith(b"\xef\xbb\xbf"):
        prefix = prefix[3:]
    # Allow only whitespace/NUL or harmless leading % comment lines before %PDF-
    cleaned = prefix.strip(b" \t\r\n\x00")
    if not cleaned:
        return True
    return all(line.lstrip(b" \t\x00").startswith(b"%") for line in cleaned.splitlines() if line.strip(b" \t\x00"))


class PDFValidationError(ValueError):
    """Raised when an uploaded file is empty, malformed, encrypted, or not a valid PDF."""


class PDFSizeLimitError(ValueError):
    """Raised when a streamed upload exceeds the maximum allowed byte size."""


class PDFPageLimitError(PDFValidationError):
    """Raised when a validated PDF exceeds the maximum allowed page count."""


@dataclass
class ValidatedPDFStaging:
    """Validated temporary staging PDF on disk ready for atomic ObjectStorageBackend ingestion."""

    staging_path: pathlib.Path
    sanitized_filename: str
    content_type: str
    sha256: str
    byte_size: int
    page_count: int

    def cleanup(self) -> None:
        try:
            self.staging_path.unlink(missing_ok=True)
        except OSError:
            pass


def sanitize_upload_filename(raw_filename: str | None) -> str:
    """Extract safe basename, strip path traversal & control chars, and require .pdf extension."""
    if not isinstance(raw_filename, str) or not raw_filename.strip():
        raise PDFValidationError("Uploaded filename must not be empty.")
    if "\x00" in raw_filename:
        raise PDFValidationError("Uploaded filename contains invalid null bytes.")

    # Normalize across both Windows and POSIX separators regardless of host OS
    base = ntpath.basename(posixpath.basename(raw_filename.strip()))
    base = _CONTROL_AND_DANGEROUS_RE.sub("_", base).strip(" .")
    while ".." in base:
        base = base.replace("..", ".")
    base = base.strip(" .")

    if not base or not base.lower().endswith(".pdf"):
        raise PDFValidationError("Only files with a valid .pdf extension are permitted.")

    stem = base[:-4].strip(" ._")
    if not stem:
        raise PDFValidationError("Uploaded PDF filename stem must not be empty.")
    if len(stem) > 150:
        stem = stem[:150].rstrip(" ._") or "document"
    return f"{stem}.pdf"


def build_content_disposition(filename: str) -> str:
    """Construct header-injection-safe Content-Disposition attachment header."""
    safe = sanitize_upload_filename(filename)
    ascii_only = re.sub(r"[^A-Za-z0-9._-]", "_", safe)
    if not ascii_only.lower().endswith(".pdf"):
        ascii_only = f"{ascii_only}.pdf"
    utf8_encoded = quote(safe, safe="")
    return f'attachment; filename="{ascii_only}"; filename*=UTF-8\'\'{utf8_encoded}'


def validate_declared_mime_type(content_type: str | None) -> str:
    """Require an explicit PDF MIME type."""
    raw = (content_type or "").split(";", 1)[0].strip().lower()
    if raw not in _ALLOWED_PDF_MIME_TYPES:
        raise PDFValidationError("Unsupported MIME type; only 'application/pdf' is accepted.")
    return "application/pdf"


def _inspect_pdf_structure(staging_path: pathlib.Path, *, byte_size: int, max_pages: int) -> int:
    if byte_size < 8:
        raise PDFValidationError("Uploaded file is empty or too small to be a valid PDF.")

    # Verify trailing %%EOF marker in tail allowing trailing whitespace/NUL padding without loading whole file
    tail_size = min(byte_size, _PDF_EOF_SCAN_BYTES)
    with staging_path.open("rb") as handle:
        handle.seek(byte_size - tail_size, os.SEEK_SET)
        tail = handle.read(tail_size)
    eof_idx = tail.rfind(b"%%EOF")
    if eof_idx == -1:
        raise PDFValidationError("Uploaded PDF appears truncated (missing EOF marker).")
    trailing_after_eof = tail[eof_idx + 5 :]
    if trailing_after_eof.strip(b" \t\r\n\x00"):
        raise PDFValidationError("Uploaded PDF contains trailing non-whitespace data after EOF.")

    pymupdf.TOOLS.mupdf_warnings(reset=True)
    try:
        with pymupdf.open(str(staging_path), filetype="pdf") as doc:
            if not doc.is_pdf:
                raise PDFValidationError("Uploaded file is not a valid PDF document.")
            if doc.is_encrypted or doc.needs_pass:
                raise PDFValidationError("Encrypted or password-protected PDF documents are not supported.")

            page_count = int(len(doc))
            if page_count < 1:
                raise PDFValidationError("Uploaded PDF contains zero pages.")
            if page_count > max_pages:
                raise PDFPageLimitError(
                    f"PDF page count ({page_count}) exceeds maximum allowed limit ({max_pages})."
                )

            # Lightweight structural decode check on boundary pages without rasterizing images
            _ = doc[0].rect
            _ = doc[0].get_text()
            if page_count > 1:
                _ = doc[page_count - 1].rect
                _ = doc[page_count - 1].get_text()
    except PDFValidationError:
        raise
    except Exception as exc:
        raise PDFValidationError("Uploaded file is not a valid readable PDF document.") from exc
    finally:
        warnings_text = pymupdf.TOOLS.mupdf_warnings(reset=True)

    if warnings_text and _UNRECOVERABLE_MUPDF_WARN_RE.search(warnings_text):
        raise PDFValidationError("Uploaded PDF failed structural integrity verification.")

    return page_count


def validate_and_stage_pdf(
    file_stream: BinaryIO,
    *,
    original_filename: str | None,
    declared_content_type: str | None,
    max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    max_pages: int = DEFAULT_MAX_PDF_PAGES,
    chunk_size: int = STREAM_CHUNK_BYTES,
) -> ValidatedPDFStaging:
    """Stream upload to temporary staging file, enforce limits, hash SHA-256, and verify PDF structure."""
    sanitized_name = sanitize_upload_filename(original_filename)
    mime_type = validate_declared_mime_type(declared_content_type)

    fd, raw_tmp = tempfile.mkstemp(prefix="vaidh_pdf_", suffix=".tmp")
    staging_path = pathlib.Path(raw_tmp)
    hasher = hashlib.sha256()
    total_bytes = 0
    header_window = bytearray()
    header_checked = False

    try:
        with os.fdopen(fd, "wb") as staging_handle:
            while True:
                chunk = file_stream.read(chunk_size)
                if not chunk:
                    break
                if not isinstance(chunk, (bytes, bytearray, memoryview)):
                    raise PDFValidationError("Invalid binary upload stream.")
                chunk_bytes = bytes(chunk)

                total_bytes += len(chunk_bytes)
                if total_bytes > max_bytes:
                    raise PDFSizeLimitError(
                        f"Uploaded file exceeds maximum allowed size ({max_bytes} bytes)."
                    )

                if not header_checked:
                    needed = _PDF_HEADER_SCAN_BYTES - len(header_window)
                    if needed > 0:
                        header_window.extend(chunk_bytes[:needed])
                    if len(header_window) >= _PDF_HEADER_SCAN_BYTES:
                        if not _has_valid_pdf_header_window(bytes(header_window)):
                            raise PDFValidationError("Invalid PDF signature; file header '%PDF-' not found in header window.")
                        header_checked = True

                staging_handle.write(chunk_bytes)
                hasher.update(chunk_bytes)

        if total_bytes == 0:
            raise PDFValidationError("Uploaded PDF file is empty.")
        if not header_checked and not _has_valid_pdf_header_window(bytes(header_window)):
            raise PDFValidationError("Invalid PDF signature; file header '%PDF-' not found in header window.")

        page_count = _inspect_pdf_structure(staging_path, byte_size=total_bytes, max_pages=max_pages)
        return ValidatedPDFStaging(
            staging_path=staging_path,
            sanitized_filename=sanitized_name,
            content_type=mime_type,
            sha256=hasher.hexdigest(),
            byte_size=total_bytes,
            page_count=page_count,
        )
    except Exception:
        try:
            staging_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
