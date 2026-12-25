"""Lazy-loaded CPU-only EasyOCR engine for English and Hindi PDF pages."""

from __future__ import annotations

import gc
import logging
import pathlib
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pymupdf
from PIL import Image

from vaidh.config.settings import OCRConfig

logger = logging.getLogger("vaidh.ingestion.ocr_engine")


@dataclass
class OCRBox:
    """Single OCR text detection with bounding box and confidence."""

    bbox: list[list[float]]
    text: str
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OCRPageResult:
    """Structured OCR output for one rendered PDF page."""

    source_file: str
    page_number: int
    language: str
    text: str
    boxes: list[OCRBox] = field(default_factory=list)
    processing_time_sec: float = 0.0
    render_dpi: int = 200
    image_size: tuple[int, int] = (0, 0)
    is_empty: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_file": self.source_file,
            "page_number": self.page_number,
            "language": self.language,
            "text": self.text,
            "boxes": [b.to_dict() for b in self.boxes],
            "processing_time_sec": self.processing_time_sec,
            "render_dpi": self.render_dpi,
            "image_size": list(self.image_size),
            "is_empty": self.is_empty,
        }


def _sort_and_join_boxes(raw_results: list[Any]) -> tuple[str, list[OCRBox]]:
    """Sort EasyOCR detections top-to-bottom, left-to-right, and group into lines."""
    if not raw_results:
        return "", []

    items: list[tuple[float, float, float, OCRBox]] = []
    for bbox, text, conf in raw_results:
        cleaned = unicodedata.normalize("NFC", str(text)).strip()
        if not cleaned:
            continue
        xs = [float(pt[0]) for pt in bbox]
        ys = [float(pt[1]) for pt in bbox]
        top_y = min(ys)
        bottom_y = max(ys)
        left_x = min(xs)
        height = max(1.0, bottom_y - top_y)
        box_obj = OCRBox(
            bbox=[[round(float(pt[0]), 2), round(float(pt[1]), 2)] for pt in bbox],
            text=cleaned,
            confidence=round(float(conf), 4),
        )
        items.append((top_y, left_x, height, box_obj))

    if not items:
        return "", []

    items.sort(key=lambda item: (item[0], item[1]))
    lines: list[list[tuple[float, float, float, OCRBox]]] = []
    for item in items:
        top_y, _, height, _ = item
        if not lines:
            lines.append([item])
            continue
        prev_line = lines[-1]
        avg_top = sum(x[0] for x in prev_line) / len(prev_line)
        avg_h = sum(x[2] for x in prev_line) / len(prev_line)
        if abs(top_y - avg_top) <= 0.6 * max(height, avg_h):
            prev_line.append(item)
        else:
            lines.append([item])

    ordered_boxes: list[OCRBox] = []
    line_strings: list[str] = []
    for line in lines:
        line.sort(key=lambda x: x[1])
        ordered_boxes.extend(x[3] for x in line)
        line_strings.append(" ".join(x[3].text for x in line))

    return "\n".join(line_strings), ordered_boxes


class EasyOCREngine:
    """Lazy CPU EasyOCR wrapper loading only the requested language model."""

    def __init__(
        self,
        config: OCRConfig | None = None,
        render_dpi: int = 200,
        model_dir: pathlib.Path | None = None,
    ) -> None:
        self.config = config or OCRConfig()
        self.render_dpi = render_dpi
        self.model_dir = model_dir
        self._readers: dict[str, Any] = {}

    def _get_reader(self, language: str) -> Any:
        if language not in self.config.languages:
            raise ValueError(f"Unsupported OCR language '{language}'; allowed: {self.config.languages}")

        if language in self._readers:
            return self._readers[language]

        # Evict cached reader if limited to 1 language model in RAM (~4 GB headroom)
        if len(self._readers) >= self.config.max_cached_readers:
            self.unload()

        import easyocr

        kwargs: dict[str, Any] = {"gpu": False, "verbose": False}
        if self.model_dir is not None:
            self.model_dir.mkdir(parents=True, exist_ok=True)
            kwargs["model_storage_directory"] = str(self.model_dir)
            kwargs["user_network_directory"] = str(self.model_dir)

        logger.info("Lazy-initializing EasyOCR CPU reader for language=['%s'] (model_dir=%s)", language, self.model_dir)
        reader = easyocr.Reader([language], **kwargs)
        self._readers[language] = reader
        return reader

    def unload(self, language: str | None = None) -> None:
        """Unload cached EasyOCR reader(s) and reclaim RAM."""
        if language is None:
            self._readers.clear()
        else:
            self._readers.pop(language, None)
        gc.collect()

    def render_pdf_page(
        self,
        pdf_path: pathlib.Path | str,
        page_number: int,
        dpi: int | None = None,
    ) -> np.ndarray:
        """Render a single 1-indexed PDF page to an RGB numpy array."""
        path = pathlib.Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {path}")

        target_dpi = dpi or self.render_dpi
        with pymupdf.open(path) as doc:
            if page_number < 1 or page_number > len(doc):
                raise ValueError(f"Page {page_number} out of range for '{path.name}' (1..{len(doc)})")
            page = doc[page_number - 1]
            pix = page.get_pixmap(dpi=target_dpi, alpha=False)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            return np.asarray(img)

    def ocr_image(
        self,
        image: np.ndarray,
        language: str = "en",
        source_file: str = "",
        page_number: int = 1,
        render_dpi: int | None = None,
    ) -> OCRPageResult:
        """Run CPU EasyOCR on an RGB numpy image array."""
        t0 = time.perf_counter()
        if image is None or image.size == 0:
            return OCRPageResult(
                source_file=source_file,
                page_number=page_number,
                language=language,
                text="",
                boxes=[],
                processing_time_sec=round(time.perf_counter() - t0, 4),
                render_dpi=render_dpi or self.render_dpi,
                image_size=(0, 0),
                is_empty=True,
            )

        reader = self._get_reader(language)
        raw_results = reader.readtext(image, detail=1, paragraph=False)
        joined_text, boxes = _sort_and_join_boxes(raw_results)
        elapsed = round(time.perf_counter() - t0, 4)

        if self.config.unload_after_page:
            self.unload(language)

        return OCRPageResult(
            source_file=source_file,
            page_number=page_number,
            language=language,
            text=joined_text,
            boxes=boxes,
            processing_time_sec=elapsed,
            render_dpi=render_dpi or self.render_dpi,
            image_size=(int(image.shape[1]), int(image.shape[0])),
            is_empty=(len(joined_text.strip()) == 0),
        )

    def ocr_pdf_page(
        self,
        pdf_path: pathlib.Path | str,
        page_number: int,
        language: str = "en",
        source_file: str | None = None,
        dpi: int | None = None,
    ) -> OCRPageResult:
        """Render and OCR a single 1-indexed PDF page."""
        path = pathlib.Path(pdf_path)
        used_dpi = dpi or self.render_dpi
        t0 = time.perf_counter()
        image = self.render_pdf_page(path, page_number=page_number, dpi=used_dpi)
        result = self.ocr_image(
            image=image,
            language=language,
            source_file=source_file or path.as_posix(),
            page_number=page_number,
            render_dpi=used_dpi,
        )
        # Include rendering time in total OCR page processing time
        result.processing_time_sec = round(time.perf_counter() - t0, 4)
        return result
