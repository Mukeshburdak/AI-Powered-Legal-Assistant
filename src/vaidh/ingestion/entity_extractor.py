"""Hybrid legal Named Entity Recognition (deterministic rules + lazy spaCy)."""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass
from typing import Any

logger = logging.getLogger("vaidh.ingestion.entity_extractor")

# Ordered deterministic patterns (higher priority than generic spaCy ORG/PERSON).
AMOUNT_PATTERNS: tuple[re.Pattern[str], ...] = (
    # INR 480,000 / Rs. 25,000/- / ₹ 8 lakh / ₹8,00,000
    re.compile(
        r"(?i)(?:INR|Rs\.?|₹)\s*\d[\d,]*(?:\.\d+)?(?:\s*(?:lakh|lakhs|crore|crores|thousand))?(?:/-|\b)"
    ),
    # Hindi currency suffix: 4,80,000 रुपये / ४,८०,००० रुपये / 80,000 रु.
    re.compile(r"[\d\u0966-\u096f][\d\u0966-\u096f,]*(?:\.\d+)?\s*(?:रुपये|रुपया|रु\.?)"),
)

DATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # 28 March 2026 / 14th October, 1993
    re.compile(
        r"\b\d{1,2}(?:st|nd|rd|th)?\s+"
        r"(?:January|February|March|April|May|June|July|August|September|October|November|December|"
        r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?,?\s+\d{4}\b"
    ),
    # ISO YYYY-MM-DD
    re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b"),
    # DD.MM.YYYY or DD/MM/YYYY or D-M-YYYY
    re.compile(r"\b\d{1,2}[./-]\d{1,2}[./-](?:19|20)\d{2}\b"),
)

LEGAL_REF_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Section 74 of the Indian Contract Act, 1872 / Sections 73 and 74 / s. 74 / Art. 226
    re.compile(
        r"\b(?:Sections?|Secs?\.?|s\.|Articles?|Arts?\.?|Sub-sections?|Clauses?|cl\.|Rules?|Order)\s*"
        r"\d+[A-Za-z]?(?:\(\d+\))?(?:\([a-z]+\))?"
        r"(?:\s*(?:and|,|&)\s*\d+[A-Za-z]?(?:\(\d+\))?)*"
        r"(?:\s+of\s+(?:the\s+)?[A-Z][A-Za-z\s,]+?(?:Act|Code|Rules|Constitution)(?:,\s*\d{4})?)?"
    ),
    # Named Act with year: Indian Contract Act, 1872 / Arbitration and Conciliation Act, 1996
    re.compile(
        r"\b(?:Indian\s+Contract\s+Act|Arbitration\s+and\s+Conciliation\s+Act|Limitation\s+Act|"
        r"Transfer\s+of\s+Property\s+Act|Registration\s+Act|Industrial\s+Disputes\s+Act|"
        r"Code\s+of\s+Civil\s+Procedure|Constitution\s+of\s+India)(?:,\s*\d{4})?\b"
    ),
    # Hindi statutory section references: धारा 74 / धारा ७४ / संविदा अधिनियम
    re.compile(r"(?:धारा|अनुच्छेद)\s*[\d\u0966-\u096f]+[A-Za-zक-ह]?(?:\([\d\u0966-\u096f]+\))?"),
)

# Tokens that spaCy en_core_web_sm sometimes mislabels as ORG/PERSON in synthetic legal docs
SPACY_NOISE_REGEX = re.compile(
    r"^(?:INR|Rs\.?|PO-\d{4}-\d+|INV-\d{4}-\d+|OCR-\d{4}-\d+|P\d+|R\d+|B\d+|M\d+|S\d+|"
    r"A-CEDAR-\d+|SYNTHETIC.*)$",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class EntityMention:
    """Extracted entity anchored to its exact source document and character offsets."""

    entity_id: str
    label: str
    text: str
    normalized_value: str
    start_char: int
    end_char: int
    document_id: str
    version_id: str
    page_number: int | None
    extraction_method: str
    confidence: float
    language: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _overlaps(start: int, end: int, occupied: list[tuple[int, int]]) -> bool:
    for o_start, o_end in occupied:
        if start < o_end and end > o_start:
            return True
    return False


_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def _normalize_amount(raw: str) -> str:
    cleaned = re.sub(r"\s+", " ", raw).strip()
    ascii_num = cleaned.translate(_DEVANAGARI_DIGITS)
    digits = re.sub(r"[^\d.]", "", ascii_num)
    if "INR" in cleaned.upper() or "RS" in cleaned.upper() or "₹" in cleaned or "रुप" in cleaned or "रु" in cleaned:
        return f"INR {digits}" if digits else cleaned
    return cleaned


class LegalEntityExtractor:
    """Hybrid legal NER combining deterministic regex rules with lazy-loaded spaCy."""

    def __init__(self, spacy_model: str = "en_core_web_sm", use_spacy: bool = True) -> None:
        self.spacy_model = spacy_model
        self.use_spacy = use_spacy
        self._nlp: Any = None

    def _get_nlp(self) -> Any:
        if not self.use_spacy:
            return None
        if self._nlp is None:
            import spacy

            logger.info("Lazy-loading spaCy model: %s", self.spacy_model)
            self._nlp = spacy.load(self.spacy_model)
        return self._nlp

    def unload(self) -> None:
        """Release spaCy pipeline from memory when needed."""
        self._nlp = None

    def extract(
        self,
        text: str,
        document_id: str,
        version_id: str = "v1",
        page_number: int | None = 1,
        language: str = "en",
    ) -> list[EntityMention]:
        """Extract PERSON, ORGANIZATION, DATE, AMOUNT, and LEGAL_REFERENCE entities."""
        if not text:
            return []

        mentions: list[EntityMention] = []
        occupied_spans: list[tuple[int, int]] = []
        counter = 0

        def add_mention(
            label: str,
            start: int,
            end: int,
            method: str,
            confidence: float,
            norm: str | None = None,
        ) -> None:
            nonlocal counter
            # Verify exact slice preservation
            span_text = text[start:end]
            if not span_text.strip():
                return
            counter += 1
            mentions.append(
                EntityMention(
                    entity_id=f"{document_id}:{version_id}:p{page_number or 0}:e{counter:04d}",
                    label=label,
                    text=span_text,
                    normalized_value=norm or re.sub(r"\s+", " ", span_text).strip(),
                    start_char=start,
                    end_char=end,
                    document_id=document_id,
                    version_id=version_id,
                    page_number=page_number,
                    extraction_method=method,
                    confidence=confidence,
                    language=language,
                )
            )
            occupied_spans.append((start, end))

        # 1. Deterministic AMOUNT extraction (highest priority; prevents spaCy ORG overrides)
        for pattern in AMOUNT_PATTERNS:
            for match in pattern.finditer(text):
                start, end = match.span()
                if not _overlaps(start, end, occupied_spans):
                    add_mention("AMOUNT", start, end, "regex_rule", 0.99, _normalize_amount(match.group(0)))

        # 2. Deterministic DATE extraction
        for pattern in DATE_PATTERNS:
            for match in pattern.finditer(text):
                start, end = match.span()
                if not _overlaps(start, end, occupied_spans):
                    add_mention("DATE", start, end, "regex_rule", 0.98)

        # 3. Deterministic LEGAL_REFERENCE extraction
        for pattern in LEGAL_REF_PATTERNS:
            for match in pattern.finditer(text):
                start, end = match.span()
                if not _overlaps(start, end, occupied_spans):
                    add_mention("LEGAL_REFERENCE", start, end, "regex_rule", 0.95)

        # 4. spaCy PERSON & ORGANIZATION (for English text; never overrides deterministic spans)
        if language == "en":
            nlp = self._get_nlp()
            if nlp is not None:
                doc = nlp(text)
                for ent in doc.ents:
                    if ent.label_ not in ("PERSON", "ORG"):
                        continue
                    start, end = ent.start_char, ent.end_char
                    raw_ent = text[start:end]
                    if _overlaps(start, end, occupied_spans):
                        continue
                    if SPACY_NOISE_REGEX.match(raw_ent.strip()):
                        continue
                    # Extra guard: never classify numeric/currency fragments as ORG
                    if re.search(r"\b(?:INR|Rs\.?)\b", raw_ent, flags=re.IGNORECASE):
                        continue
                    mapped_label = "ORGANIZATION" if ent.label_ == "ORG" else "PERSON"
                    add_mention(mapped_label, start, end, f"spacy_{self.spacy_model}", 0.85)

        mentions.sort(key=lambda m: (m.start_char, m.end_char))
        return mentions
