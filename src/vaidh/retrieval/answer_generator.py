"""Evidence-grounded extractive answer synthesis with citations and abstention."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from vaidh.retrieval.filters import RetrievalResult
from vaidh.retrieval.sparse import tokenize_legal_text

SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\bs)(?<!\bno)(?<!\bcl)(?<!\bco)(?<=[.?!])\s+(?=[A-Z0-9(\"])"
)

LIMITING_CUES: tuple[str, ...] = (
    "however",
    "not exceeding",
    "provided that",
    "exception",
    "unless",
    "voluntary",
    "free choice",
    "no coercion",
    "binding and valid",
    "barred",
    "refuse",
    "cannot be",
    "not liable",
    "subject to",
    "on the other hand",
    "conversely",
    "rare and exceptional",
    "time-barred",
    "ex facie",
)


@dataclass(frozen=True)
class CitedStatement:
    """Single answer sentence anchored to a retrieved source passage."""

    sentence: str
    role: str  # "supporting" or "limiting_or_opposing"
    chunk_id: str
    document_id: str
    title: str
    offset_start: int
    offset_end: int
    page_numbers: list[int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GroundedAnswer:
    """Structured 3-5 sentence cited answer or explicit abstention."""

    query: str
    method: str
    abstained: bool
    abstention_reason: str | None
    answer_text: str
    statements: list[CitedStatement] = field(default_factory=list)
    used_chunk_ids: list[str] = field(default_factory=list)
    used_document_ids: list[str] = field(default_factory=list)
    synthesis_method: str = "extractive_sentence_selection_with_limiting_contrast"

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "method": self.method,
            "abstained": self.abstained,
            "abstention_reason": self.abstention_reason,
            "answer_text": self.answer_text,
            "statements": [s.to_dict() for s in self.statements],
            "used_chunk_ids": self.used_chunk_ids,
            "used_document_ids": self.used_document_ids,
            "synthesis_method": self.synthesis_method,
        }


def _clean_sentence(text: str) -> str:
    flat = re.sub(r"\s+", " ", text).strip()
    return flat


def _is_usable_sentence(sent: str) -> bool:
    if len(sent) < 45 or len(sent) > 520:
        return False
    alpha_chars = sum(1 for ch in sent if ch.isalpha())
    if alpha_chars < 25:
        return False
    return True


def _is_limiting_sentence(sent: str) -> bool:
    low = sent.lower()
    return any(cue in low for cue in LIMITING_CUES)


def _sentence_overlap_score(query_tokens: set[str], sentence: str, passage_rank: int) -> tuple[float, int]:
    sent_tokens = set(tokenize_legal_text(sentence))
    if not sent_tokens or not query_tokens:
        return 0.0, 0
    overlap = query_tokens & sent_tokens
    recall_q = len(overlap) / max(1, len(query_tokens))
    # Slight boost for earlier retrieval ranks and concise declarative sentences
    rank_bonus = 0.15 / passage_rank
    return recall_q + rank_bonus, len(overlap)


class EvidenceAnswerGenerator:
    """Deterministic extractive synthesis producing 3-5 cited sentences or abstaining."""

    def __init__(
        self,
        min_query_token_overlap: int = 2,
        min_score_for_bm25: float = 1.5,
        min_score_for_dense: float = 0.65,
        min_score_for_hybrid: float = 0.008,
        min_sentences: int = 3,
        max_sentences: int = 5,
    ) -> None:
        self.min_query_token_overlap = min_query_token_overlap
        self.min_score_for_bm25 = min_score_for_bm25
        self.min_score_for_dense = min_score_for_dense
        self.min_score_for_hybrid = min_score_for_hybrid
        self.min_sentences = min_sentences
        self.max_sentences = max_sentences

    def _passes_retrieval_confidence(self, results: list[RetrievalResult]) -> tuple[bool, str | None]:
        if not results:
            return False, "No passages matched the query and active filters."

        top = results[0]
        if top.method == "bm25" and top.score < self.min_score_for_bm25:
            return False, f"Insufficient lexical match (top BM25 score={top.score:.3f} < {self.min_score_for_bm25})."
        if top.method == "dense" and top.score < self.min_score_for_dense:
            return False, f"Insufficient semantic similarity (top dense cosine={top.score:.3f} < {self.min_score_for_dense})."
        if top.method.startswith("hybrid"):
            if top.score < self.min_score_for_hybrid:
                return False, f"Insufficient hybrid evidence score (top RRF={top.score:.4f} < {self.min_score_for_hybrid})."
            dense_scores = [
                float(r.metadata["dense_score"])
                for r in results[:5]
                if r.metadata.get("dense_score") is not None
            ]
            if dense_scores and max(dense_scores) < self.min_score_for_dense:
                return False, (
                    f"Insufficient semantic grounding in retrieved corpus "
                    f"(max dense cosine={max(dense_scores):.3f} < {self.min_score_for_dense})."
                )
        return True, None

    def generate(self, query: str, results: list[RetrievalResult], method_label: str | None = None) -> GroundedAnswer:
        """Synthesize a cited 3-5 sentence extractive answer or explicitly abstain."""
        used_method = method_label or (results[0].method if results else "none")
        confident, reason = self._passes_retrieval_confidence(results)
        if not confident:
            return GroundedAnswer(
                query=query,
                method=used_method,
                abstained=True,
                abstention_reason=reason,
                answer_text=f"Insufficient evidence in the supplied sources to answer this question. ({reason})",
            )

        q_tokens = set(tokenize_legal_text(query))
        candidates: list[dict[str, Any]] = []
        seen_norm: set[str] = set()

        for res in results[:8]:
            raw_sents = SENTENCE_SPLIT_RE.split(res.text)
            for s in raw_sents:
                cleaned = _clean_sentence(s)
                if not _is_usable_sentence(cleaned):
                    continue
                norm_key = cleaned.lower()[:120]
                if norm_key in seen_norm:
                    continue
                seen_norm.add(norm_key)

                score, overlap_count = _sentence_overlap_score(q_tokens, cleaned, res.rank)
                candidates.append(
                    {
                        "sentence": cleaned,
                        "score": score,
                        "overlap_count": overlap_count,
                        "is_limiting": _is_limiting_sentence(cleaned),
                        "result": res,
                    }
                )

        # Require at least one candidate with genuine lexical grounding to avoid off-topic synthesis
        strong_candidates = [c for c in candidates if c["overlap_count"] >= self.min_query_token_overlap]
        if not strong_candidates:
            reason_msg = (
                "Retrieved passages lack sufficient overlapping legal terms with the query "
                f"(required >= {self.min_query_token_overlap} overlapping query terms)."
            )
            return GroundedAnswer(
                query=query,
                method=used_method,
                abstained=True,
                abstention_reason=reason_msg,
                answer_text=f"Insufficient evidence in the supplied sources to answer this question. ({reason_msg})",
            )

        candidates.sort(key=lambda c: (-c["score"], c["result"].rank))
        selected: list[dict[str, Any]] = []
        selected_keys: set[str] = set()

        # Encourage diversity across distinct documents while prioritizing highest-scoring grounded sentences
        doc_counts: dict[str, int] = {}
        for cand in candidates:
            if len(selected) >= self.max_sentences - 1:
                break
            if cand["overlap_count"] < 1:
                continue
            doc_id = cand["result"].document_id
            if doc_counts.get(doc_id, 0) >= 2 and len(candidates) > self.max_sentences:
                continue
            key = cand["sentence"].lower()[:120]
            if key in selected_keys:
                continue
            selected.append(cand)
            selected_keys.add(key)
            doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1

        # Explicitly include a limiting/contrary/nuancing sentence if retrieved and not yet included
        has_limiting = any(c["is_limiting"] for c in selected)
        if not has_limiting:
            for cand in candidates:
                if cand["is_limiting"] and cand["overlap_count"] >= 1:
                    key = cand["sentence"].lower()[:120]
                    if key not in selected_keys:
                        selected.append(cand)
                        selected_keys.add(key)
                        break

        # Top up up to max_sentences (target 3-5 sentences when evidence allows)
        for cand in candidates:
            if len(selected) >= self.max_sentences:
                break
            if cand["overlap_count"] < 1:
                continue
            key = cand["sentence"].lower()[:120]
            if key not in selected_keys:
                selected.append(cand)
                selected_keys.add(key)

        if len(selected) < 2:
            # Allow 2nd sentence from top result even if overlap is 1 to stay grounded without fabricating
            for cand in candidates:
                if len(selected) >= self.min_sentences:
                    break
                key = cand["sentence"].lower()[:120]
                if key not in selected_keys:
                    selected.append(cand)
                    selected_keys.add(key)

        statements: list[CitedStatement] = []
        answer_lines: list[str] = []
        used_chunk_ids: list[str] = []
        used_doc_ids: list[str] = []

        for item in selected[: self.max_sentences]:
            res: RetrievalResult = item["result"]
            role = "limiting_or_opposing" if item["is_limiting"] else "supporting"
            stmt = CitedStatement(
                sentence=item["sentence"],
                role=role,
                chunk_id=res.chunk_id,
                document_id=res.document_id,
                title=res.title,
                offset_start=res.offset_start,
                offset_end=res.offset_end,
                page_numbers=res.page_numbers,
            )
            statements.append(stmt)
            tag = f"[{res.document_id} | {res.chunk_id}]"
            prefix = "Limiting/qualifying point: " if role == "limiting_or_opposing" else ""
            answer_lines.append(f"{prefix}{item['sentence']} {tag}")
            if res.chunk_id not in used_chunk_ids:
                used_chunk_ids.append(res.chunk_id)
            if res.document_id not in used_doc_ids:
                used_doc_ids.append(res.document_id)

        return GroundedAnswer(
            query=query,
            method=used_method,
            abstained=False,
            abstention_reason=None,
            answer_text=" ".join(answer_lines),
            statements=statements,
            used_chunk_ids=used_chunk_ids,
            used_document_ids=used_doc_ids,
        )
