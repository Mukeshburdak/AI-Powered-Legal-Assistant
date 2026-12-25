"""Leakage-safe Task 3 relevance-pair dataset builder and validator."""

from __future__ import annotations

import json
import logging
import pathlib
from dataclasses import asdict, dataclass
from typing import Any

from vaidh.config.settings import VaidhSettings
from vaidh.retrieval.sparse import BM25Retriever, tokenize_legal_text

logger = logging.getLogger("vaidh.reranker.dataset")

ANNOTATION_PROVENANCE = "agent_authored_and_programmatically_verified"


@dataclass(frozen=True)
class CuratedQuestionSpec:
    """One verified question anchored to a specific train-split positive chunk."""

    question_id: str
    split_role: str  # "train" or "validation"
    document_id: str
    case_family_id: str
    positive_chunk_id: str
    question: str
    positive_rationale: str


# 20 distinct questions across 10 train-split case families (7 train families = 14 Qs; 3 held-out val families = 6 Qs)
CURATED_QUESTION_SPECS: tuple[CuratedQuestionSpec, ...] = (
    # --- Train Family 1: Khardah Company Ltd vs Raymon & Co. ---
    CuratedQuestionSpec(
        "T01", "train", "sc-f779aac6b4d00d4a", "family-5051b78ed81fd246", "sc-f779aac6b4d00d4a__c0011",
        "When does an arbitration clause become unenforceable if one party contends the underlying contract is void ab initio or was never entered into?",
        "Directly quotes Viscount Simon's rule that an arbitration clause cannot operate where a party denies entering into the contract or contends the contract is void ab initio for illegality.",
    ),
    CuratedQuestionSpec(
        "T02", "train", "sc-f779aac6b4d00d4a", "family-5051b78ed81fd246", "sc-f779aac6b4d00d4a__c0034",
        "Can a seller assign the right to receive payment for goods after performing delivery obligations even if the contract restricts assigning other clauses?",
        "Explains that under Clause 3, once the seller performs obligations and delivers shipping documents, the right to receive price can be assigned to a transferee as their own right.",
    ),
    # --- Train Family 2: M/S Deep Industries Ltd. vs ONGC ---
    CuratedQuestionSpec(
        "T03", "train", "sc-2a0201a6338e4e2f", "family-8d7e404719b57e7b", "sc-2a0201a6338e4e2f__c0008",
        "When can a High Court exercise Article 227 supervisory jurisdiction over a first appellate court order dismissing an arbitration appeal?",
        "Discusses Article 227 maintainability against a first appellate order in arbitration proceedings and explains that Article 227 power is exercised sparingly for patent lack of jurisdiction.",
    ),
    CuratedQuestionSpec(
        "T04", "train", "sc-2a0201a6338e4e2f", "family-8d7e404719b57e7b", "sc-2a0201a6338e4e2f__c0024",
        "Was putting a contractor on holiday via a show cause notice after termination a consequence of the contract rather than an independent administrative order?",
        "States that the two-year ban notice emanated directly from termination of the agreement under the contract rather than an independent executive order.",
    ),
    # --- Train Family 3: Bombay Stock Exchange vs Jaya I. Shah ---
    CuratedQuestionSpec(
        "T05", "train", "sc-71a194b827fe7b96", "family-76883bf2854a2208", "sc-71a194b827fe7b96__c0025",
        "What time limit and arbitrator appointment rule do Stock Exchange Bye-laws prescribe for making an arbitral award?",
        "Quotes Bye-laws 249(a) and 254 specifying appointment of two Exchange members and a four-month award period unless extended with party consent or Governing Body/President approval.",
    ),
    CuratedQuestionSpec(
        "T06", "train", "sc-71a194b827fe7b96", "family-76883bf2854a2208", "sc-71a194b827fe7b96__c0037",
        "Does the Stock Exchange Defaulters Committee hold a defaulter member's assets as absolute owner or as a trustee for creditor members?",
        "Explicitly holds under Bye-laws 326, 340, and 342 that vesting in the Defaulters Committee is not absolute and the Committee acts merely as a trustee for creditor members.",
    ),
    # --- Train Family 4: M.P. Oil Extraction vs State of M.P. ---
    CuratedQuestionSpec(
        "T07", "train", "sc-6bad088d09bc41c0", "family-d5356be440a2bd08", "sc-6bad088d09bc41c0__c0014",
        "Why did the appellants challenge the State Government's sal seed supply agreement as creating unjust competition?",
        "Sets out the appellants' challenge that minimal royalty rates gave the favoured respondents assured sal seed supply below auction price, causing unjust competition.",
    ),
    CuratedQuestionSpec(
        "T08", "train", "sc-6bad088d09bc41c0", "family-d5356be440a2bd08", "sc-6bad088d09bc41c0__c0028",
        "When can a court invalidate a discretionary renewal of a government contract under Article 14 judicial review?",
        "Explains that once the renewal clause is valid, discretionary renewal cannot be invalidated under Article 14 unless irrelevant considerations or perverse/unreasonable criteria are shown.",
    ),
    # --- Train Family 5: Arjan Singh vs Punit Ahluwalia ---
    CuratedQuestionSpec(
        "T09", "train", "sc-4b46818ade686364", "family-702198830cce9d5d", "sc-4b46818ade686364__c0008",
        "What consequence follows if a plaintiff fails to pay the balance sale consideration within the period stipulated in a specific performance decree?",
        "States that failure to pay the balance Rs. 24.75 lacs by 31.3.2003 disentitles the plaintiff to execution of the sale deed and presumes lack of funds.",
    ),
    CuratedQuestionSpec(
        "T10", "train", "sc-4b46818ade686364", "family-702198830cce9d5d", "sc-4b46818ade686364__c0016",
        "How should a court treat an alienation or sale deed executed in defiance of a restraint order while a suit is pending?",
        "Quotes Surjit Singh v. Harbans Singh holding that an alienation made in defiance of a restraint order during a pending lis may be treated as having not taken place for the court's purposes.",
    ),
    # --- Train Family 6: Laxmidas Dahyabhai Kabarwala vs Nanabhai ---
    CuratedQuestionSpec(
        "T11", "train", "sc-1efc9b85b708eafe", "family-8222d07868ebbbaa", "sc-1efc9b85b708eafe__c0015",
        "Why did the Supreme Court note that the right to make a counter-claim is statutory and outside Order VIII Rule 6 CPC in that suit?",
        "Explains that while a right to make a counter-claim is statutory and the case fell outside Order VIII Rule 6 CPC, the adverse finding on maintainability had already become final without appeal.",
    ),
    CuratedQuestionSpec(
        "T12", "train", "sc-1efc9b85b708eafe", "family-8222d07868ebbbaa", "sc-1efc9b85b708eafe__c0030",
        "Can the legal consequence of a defendant's pleading be discounted merely because the statutory court fee paid for the relief was a small sum?",
        "Holds that where a party has paid the court fee required by statute for the relief sought, its legal consequence cannot be discounted merely because the pecuniary fee was small.",
    ),
    # --- Train Family 7: State Of Uttar Pradesh vs Anand Swarup ---
    CuratedQuestionSpec(
        "T13", "train", "sc-f28f8bd84b889bdf", "family-7d68891e3ba6244c", "sc-f28f8bd84b889bdf__c0010",
        "Did the U.P. Government Premises Rent Recovery and Eviction Act apply where premises were allotted before the Act was passed?",
        "Rejects the High Court's view that pre-Act allotment barred applying the U.P. Government Premises (Rent Recovery and Eviction) Act, 1952 and quotes Section 2(r).",
    ),
    CuratedQuestionSpec(
        "T14", "train", "sc-f28f8bd84b889bdf", "family-7d68891e3ba6244c", "sc-f28f8bd84b889bdf__c0015",
        "What two statutory conditions permit recovery of arrears of rent under Sections 4 and 6 of the U.P. Government Premises Act?",
        "States both conditions for Sections 4 and 6 (including that rent due must be on account of occupation of government premises) and notes Section 12's recovery procedure for unauthorised occupiers.",
    ),
    # --- Held-out Validation Family 8: A.L. Kalara vs Project & Equipment Corp. ---
    CuratedQuestionSpec(
        "V01", "validation", "sc-2b81e6d39b3451b3", "family-c05fc5abaaa2c70a", "sc-2b81e6d39b3451b3__c0019",
        "Is a dismissed employee justified in accepting alternative employment during prolonged litigation and still receiving partial back wages?",
        "Holds the employee was justified in taking alternative employment to survive litigation and awarded 50% back wages for the remaining unemployed period.",
    ),
    CuratedQuestionSpec(
        "V02", "validation", "sc-2b81e6d39b3451b3", "family-c05fc5abaaa2c70a", "sc-2b81e6d39b3451b3__c0057",
        "Does failure to repay a House Building Advance within the sanctioned period automatically constitute misconduct under Rule 4(1)(iii)?",
        "Explains that House Building Advance is a loan transaction with its own repayment consequences and does not constitute misconduct unless the 1975 Rules explicitly make breach a misconduct.",
    ),
    # --- Held-out Validation Family 9: Tata Iron & Steel Co. vs Workmen ---
    CuratedQuestionSpec(
        "V03", "validation", "sc-dafc4b9835ab75c3", "family-c5ff09c38146696d", "sc-dafc4b9835ab75c3__c0009",
        "When does closing collieries after a change in weekly rest days constitute an illegal lock-out under Section 24 of the Industrial Disputes Act?",
        "Explains that deliberate closure of collieries (a public utility service) on Sept 25-26 without Section 22 notice constituted an illegal lock-out under Section 24.",
    ),
    CuratedQuestionSpec(
        "V04", "validation", "sc-dafc4b9835ab75c3", "family-c5ff09c38146696d", "sc-dafc4b9835ab75c3__c0018",
        "Which Fourth Schedule entries were argued to be relevant when staggering weekly rest days due to power shortage?",
        "Lists Fourth Schedule entries 4 (hours of work and rest intervals), 5 (leave with wages and holidays), and 8 (customary concession/usage) regarding staggering weekly rest days.",
    ),
    # --- Held-out Validation Family 10: Pushpendra Kumar Sinha vs State of Jharkhand ---
    CuratedQuestionSpec(
        "V05", "validation", "sc-b054af6aaabcea54", "family-95ff66ae716a19d3", "sc-b054af6aaabcea54__c0007",
        "Why could the appellant officer not be faulted for lacking power to refer a JSEB work-contract dispute to arbitration or concealing the earlier Chairman's instruction?",
        "Details that the appellant only followed superior instructions, lacked power to refer the JSEB-RPCL dispute to arbitration, and did not conceal the Chairman's verbal termination instruction.",
    ),
    CuratedQuestionSpec(
        "V06", "validation", "sc-b054af6aaabcea54", "family-95ff66ae716a19d3", "sc-b054af6aaabcea54__c0022",
        "Can an officer be criminally prosecuted for releasing payment of an arbitral award from an existing loan account without a circular prohibiting it?",
        "Holds that absent any circular or guideline restricting payment of an arbitral award from the existing loan account, releasing the payment cannot ground criminal prosecution.",
    ),
)


@dataclass(frozen=True)
class RelevancePairRow:
    """One verified question-passage relevance training/validation example."""

    pair_id: str
    question_id: str
    split_role: str
    question: str
    document_id: str
    case_family_id: str
    chunk_id: str
    offset_start: int
    offset_end: int
    exact_passage: str
    label: int
    negative_type: str  # "positive", "hard_negative", "easy_negative"
    rationale: str
    annotation_provenance: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_public_eval_exclusions(settings: VaidhSettings) -> tuple[set[str], list[str]]:
    """Load public_eval/dev/shared_public_reference doc IDs and Q01-Q10 reference texts."""
    excluded_doc_ids: set[str] = set()
    with settings.paths.splits_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                row = json.loads(line)
                if row["split"] != "train":
                    excluded_doc_ids.add(row["document_id"])

    ref_snippets: list[str] = []
    with settings.paths.retrieval_references_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                row = json.loads(line)
                for p in row["relevant_passages"]:
                    excluded_doc_ids.add(p["document_id"])
                    ref_snippets.append(p["exact_text"][:100].lower())
    return excluded_doc_ids, ref_snippets


def build_reranker_dataset(settings: VaidhSettings) -> list[RelevancePairRow]:
    """Construct >= 60 checked pairs (80 total) strictly from train-split case families."""
    bm25 = BM25Retriever.load(settings.paths.indexes_dir / "bm25_index.pkl")
    chunks_by_id = {c["chunk_id"]: c for c in bm25.chunks}
    docs_by_id: dict[str, dict[str, Any]] = {}
    with settings.paths.clean_corpus_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rec = json.loads(line)
                docs_by_id[rec["document_id"]] = rec

    excluded_doc_ids, ref_snippets = _load_public_eval_exclusions(settings)
    all_curated_families = {spec.case_family_id for spec in CURATED_QUESTION_SPECS}
    val_families = {spec.case_family_id for spec in CURATED_QUESTION_SPECS if spec.split_role == "validation"}
    train_families = {spec.case_family_id for spec in CURATED_QUESTION_SPECS if spec.split_role == "train"}

    # Pre-filter candidate train chunks that are strictly split=='train', outside curated positive families,
    # and never quote any public_eval reference snippet.
    safe_negative_chunks: list[dict[str, Any]] = []
    for c in bm25.chunks:
        if c["split"] != "train":
            continue
        if c["document_id"] in excluded_doc_ids or c["case_family_id"] in all_curated_families:
            continue
        low = c["text"].lower()
        if any(snip in low for snip in ref_snippets):
            continue
        if len(c["text"].strip()) >= 300:
            safe_negative_chunks.append(c)

    # Sort safe negative docs deterministically for easy-negative sampling
    safe_neg_docs_ordered = sorted({c["document_id"] for c in safe_negative_chunks})
    first_chunk_by_doc: dict[str, dict[str, Any]] = {}
    for c in safe_negative_chunks:
        if c["document_id"] not in first_chunk_by_doc and c["chunk_index"] >= 2:
            first_chunk_by_doc[c["document_id"]] = c

    rows: list[RelevancePairRow] = []
    used_neg_chunks_global: set[str] = set()
    pair_counter = 0

    for q_idx, spec in enumerate(CURATED_QUESTION_SPECS):
        pos_chunk = chunks_by_id[spec.positive_chunk_id]
        src_doc = docs_by_id[pos_chunk["document_id"]]
        pos_text = src_doc["text"][int(pos_chunk["offset_start"]):int(pos_chunk["offset_end"])]
        assert pos_text == pos_chunk["text"]

        pair_counter += 1
        rows.append(
            RelevancePairRow(
                pair_id=f"P{pair_counter:03d}",
                question_id=spec.question_id,
                split_role=spec.split_role,
                question=spec.question,
                document_id=pos_chunk["document_id"],
                case_family_id=pos_chunk["case_family_id"],
                chunk_id=pos_chunk["chunk_id"],
                offset_start=int(pos_chunk["offset_start"]),
                offset_end=int(pos_chunk["offset_end"]),
                exact_passage=pos_text,
                label=1,
                negative_type="positive",
                rationale=spec.positive_rationale,
                annotation_provenance=ANNOTATION_PROVENANCE,
            )
        )

        # Mine 2 BM25 hard negatives from OTHER train-split case families (never val/public_eval)
        q_tokens = set(tokenize_legal_text(spec.question))
        bm25_hits = bm25.search(spec.question, top_k=60)
        hard_negs: list[tuple[dict[str, Any], list[str]]] = []
        used_docs_this_q: set[str] = {spec.document_id}

        for hit in bm25_hits:
            if hit.split != "train":
                continue
            if hit.document_id in excluded_doc_ids or hit.case_family_id in all_curated_families:
                continue
            if hit.document_id in used_docs_this_q or hit.chunk_id in used_neg_chunks_global:
                continue
            low = hit.text.lower()
            if any(snip in low for snip in ref_snippets):
                continue
            shared = sorted(q_tokens & set(tokenize_legal_text(hit.text)))
            if len(shared) < 2:
                continue
            c_obj = chunks_by_id[hit.chunk_id]
            hard_negs.append((c_obj, shared))
            used_docs_this_q.add(hit.document_id)
            used_neg_chunks_global.add(hit.chunk_id)
            if len(hard_negs) >= 2:
                break

        assert len(hard_negs) == 2, f"Expected 2 hard negatives for {spec.question_id}, got {len(hard_negs)}"

        for neg_chunk, shared_terms in hard_negs:
            neg_doc = docs_by_id[neg_chunk["document_id"]]
            neg_text = neg_doc["text"][int(neg_chunk["offset_start"]):int(neg_chunk["offset_end"])]
            assert neg_text == neg_chunk["text"]
            pair_counter += 1
            rows.append(
                RelevancePairRow(
                    pair_id=f"P{pair_counter:03d}",
                    question_id=spec.question_id,
                    split_role=spec.split_role,
                    question=spec.question,
                    document_id=neg_chunk["document_id"],
                    case_family_id=neg_chunk["case_family_id"],
                    chunk_id=neg_chunk["chunk_id"],
                    offset_start=int(neg_chunk["offset_start"]),
                    offset_end=int(neg_chunk["offset_end"]),
                    exact_passage=neg_text,
                    label=0,
                    negative_type="hard_negative",
                    rationale=(
                        f"Hard negative from unrelated train case '{neg_doc['title']}': "
                        f"shares lexical terms ({', '.join(shared_terms[:5])}) but addresses a different dispute and legal issue."
                    ),
                    annotation_provenance=ANNOTATION_PROVENANCE,
                )
            )

        # Select 1 easy/distant negative from an unrelated train case family (minimal lexical overlap)
        easy_chunk: dict[str, Any] | None = None
        for offset_step in range(len(safe_neg_docs_ordered)):
            cand_doc_id = safe_neg_docs_ordered[(q_idx * 7 + 100 + offset_step) % len(safe_neg_docs_ordered)]
            if cand_doc_id in used_docs_this_q or cand_doc_id not in first_chunk_by_doc:
                continue
            cand_chunk = first_chunk_by_doc[cand_doc_id]
            if cand_chunk["chunk_id"] in used_neg_chunks_global:
                continue
            overlap = q_tokens & set(tokenize_legal_text(cand_chunk["text"]))
            if len(overlap) <= 2:
                easy_chunk = cand_chunk
                used_docs_this_q.add(cand_doc_id)
                used_neg_chunks_global.add(cand_chunk["chunk_id"])
                break

        assert easy_chunk is not None, f"Could not find easy negative for {spec.question_id}"
        easy_doc = docs_by_id[easy_chunk["document_id"]]
        easy_text = easy_doc["text"][int(easy_chunk["offset_start"]):int(easy_chunk["offset_end"])]
        assert easy_text == easy_chunk["text"]
        pair_counter += 1
        rows.append(
            RelevancePairRow(
                pair_id=f"P{pair_counter:03d}",
                question_id=spec.question_id,
                split_role=spec.split_role,
                question=spec.question,
                document_id=easy_chunk["document_id"],
                case_family_id=easy_chunk["case_family_id"],
                chunk_id=easy_chunk["chunk_id"],
                offset_start=int(easy_chunk["offset_start"]),
                offset_end=int(easy_chunk["offset_end"]),
                exact_passage=easy_text,
                label=0,
                negative_type="easy_negative",
                rationale=(
                    f"Topically unrelated train case '{easy_doc['title']}': "
                    "does not discuss the question's facts, statute, or legal principle."
                ),
                annotation_provenance=ANNOTATION_PROVENANCE,
            )
        )

    assert len(train_families & val_families) == 0
    return rows


def validate_reranker_dataset(
    rows: list[RelevancePairRow | dict[str, Any]],
    settings: VaidhSettings,
) -> dict[str, Any]:
    """Verify source offsets, zero leakage, family counts, and split integrity."""
    row_dicts = [r.to_dict() if isinstance(r, RelevancePairRow) else dict(r) for r in rows]

    splits_map = {
        r["document_id"]: r["split"]
        for r in (json.loads(l) for l in settings.paths.splits_path.open("r", encoding="utf-8") if l.strip())
    }
    docs_by_id = {
        r["document_id"]: r
        for r in (json.loads(l) for l in settings.paths.clean_corpus_path.open("r", encoding="utf-8") if l.strip())
    }
    public_queries = [
        json.loads(l)["question"].strip().lower()
        for l in settings.paths.retrieval_queries_path.open("r", encoding="utf-8")
        if l.strip()
    ]
    excluded_doc_ids, ref_snippets = _load_public_eval_exclusions(settings)

    seen_pairs: set[tuple[str, str]] = set()
    seen_passages_per_q: dict[str, list[tuple[str, int, int]]] = {}
    q_labels: dict[str, set[int]] = {}
    q_roles: dict[str, str] = {}
    train_pos_families: set[str] = set()
    val_pos_families: set[str] = set()

    for r in row_dicts:
        doc_id = r["document_id"]
        qid = r["question_id"]
        cid = r["chunk_id"]
        s0, s1 = int(r["offset_start"]), int(r["offset_end"])
        label = int(r["label"])

        if splits_map.get(doc_id) != "train":
            raise ValueError(f"Non-train split document in Task 3 dataset: {doc_id} ({splits_map.get(doc_id)})")
        if doc_id in excluded_doc_ids:
            raise ValueError(f"Excluded public/dev document leaked into Task 3 dataset: {doc_id}")
        if r["question"].strip().lower() in public_queries:
            raise ValueError(f"Public evaluation question leaked into Task 3 dataset: {qid}")

        low_passage = r["exact_passage"].lower()
        if any(snip in low_passage for snip in ref_snippets):
            raise ValueError(f"Public reference passage text leaked into Task 3 row {r['pair_id']}")

        src_text = docs_by_id[doc_id]["text"]
        if src_text[s0:s1] != r["exact_passage"]:
            raise ValueError(f"Offset mismatch in {r['pair_id']} ({doc_id} [{s0}:{s1}])")

        if (qid, cid) in seen_pairs:
            raise ValueError(f"Duplicate question-chunk pair: {(qid, cid)}")
        seen_pairs.add((qid, cid))

        for prev_doc, p0, p1 in seen_passages_per_q.get(qid, []):
            if prev_doc == doc_id and s0 < p1 and s1 > p0:
                raise ValueError(f"Overlapping passages within question {qid}: {doc_id} [{s0}:{s1}] vs [{p0}:{p1}]")
        seen_passages_per_q.setdefault(qid, []).append((doc_id, s0, s1))

        if label not in (0, 1):
            raise ValueError(f"Invalid label {label} in {r['pair_id']}")
        q_labels.setdefault(qid, set()).add(label)
        q_roles[qid] = r["split_role"]

        if label == 1:
            if r["split_role"] == "train":
                train_pos_families.add(r["case_family_id"])
            elif r["split_role"] == "validation":
                val_pos_families.add(r["case_family_id"])
            else:
                raise ValueError(f"Invalid split_role: {r['split_role']}")

    # Also verify no negative in validation belongs to train_pos_families and vice versa
    val_all_families = {r["case_family_id"] for r in row_dicts if r["split_role"] == "validation"}
    train_all_families = {r["case_family_id"] for r in row_dicts if r["split_role"] == "train"}
    if train_pos_families & val_all_families:
        raise ValueError(f"Case family overlap between train positives and validation: {train_pos_families & val_all_families}")
    if val_pos_families & train_all_families:
        raise ValueError(f"Case family overlap between val positives and train: {val_pos_families & train_all_families}")

    for qid, lbls in q_labels.items():
        if lbls != {0, 1}:
            raise ValueError(f"Question {qid} missing both positive and negative passages: {lbls}")

    train_qs = [q for q, role in q_roles.items() if role == "train"]
    val_qs = [q for q, role in q_roles.items() if role == "validation"]

    if len(row_dicts) < 60:
        raise ValueError(f"Need >= 60 pairs, got {len(row_dicts)}")
    if len(q_labels) < 10:
        raise ValueError(f"Need >= 10 distinct questions, got {len(q_labels)}")
    if len(train_pos_families) < 5:
        raise ValueError(f"Need >= 5 train case families, got {len(train_pos_families)}")
    if len(val_qs) < 3 or len(val_pos_families) < 2:
        raise ValueError(f"Validation needs >= 3 questions from >= 2 families, got {len(val_qs)} Qs / {len(val_pos_families)} families")

    hard_neg_count = sum(1 for r in row_dicts if r["negative_type"] == "hard_negative")
    easy_neg_count = sum(1 for r in row_dicts if r["negative_type"] == "easy_negative")
    pos_count = sum(1 for r in row_dicts if r["label"] == 1)

    return {
        "valid": True,
        "total_pairs": len(row_dicts),
        "positive_pairs": pos_count,
        "hard_negative_pairs": hard_neg_count,
        "easy_negative_pairs": easy_neg_count,
        "distinct_questions": len(q_labels),
        "train_questions": len(train_qs),
        "validation_questions": len(val_qs),
        "train_positive_case_families": sorted(train_pos_families),
        "validation_positive_case_families": sorted(val_pos_families),
        "train_val_family_overlap": sorted(train_pos_families & val_pos_families),
        "annotation_provenance": ANNOTATION_PROVENANCE,
    }


def save_reranker_dataset_artifacts(
    rows: list[RelevancePairRow],
    validation_summary: dict[str, Any],
    settings: VaidhSettings,
) -> dict[str, pathlib.Path]:
    """Write relevance JSONL, train/val manifests, and human-reviewable Markdown report."""
    ann_dir = settings.paths.annotations_dir
    ann_dir.mkdir(parents=True, exist_ok=True)

    pairs_path = ann_dir / "task3_relevance_pairs.jsonl"
    with pairs_path.open("w", encoding="utf-8") as handle:
        for r in rows:
            handle.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")

    train_rows = [r.to_dict() for r in rows if r.split_role == "train"]
    val_rows = [r.to_dict() for r in rows if r.split_role == "validation"]

    train_manifest_path = ann_dir / "task3_train_manifest.json"
    train_manifest_path.write_text(
        json.dumps(
            {
                "split_role": "train",
                "pair_count": len(train_rows),
                "question_ids": sorted({r["question_id"] for r in train_rows}),
                "positive_case_families": validation_summary["train_positive_case_families"],
                "pair_ids": [r["pair_id"] for r in train_rows],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    val_manifest_path = ann_dir / "task3_val_manifest.json"
    val_manifest_path.write_text(
        json.dumps(
            {
                "split_role": "validation",
                "pair_count": len(val_rows),
                "question_ids": sorted({r["question_id"] for r in val_rows}),
                "positive_case_families": validation_summary["validation_positive_case_families"],
                "pair_ids": [r["pair_id"] for r in val_rows],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Human-reviewable Markdown summary
    review_path = ann_dir / "task3_annotations_review.md"
    lines = [
        "# Task 3 Checked Relevance Pairs (Reviewable Export)",
        "",
        f"- **Annotation Provenance:** `{ANNOTATION_PROVENANCE}` (agent-authored questions/rationales from inspected `train`-split Supreme Court judgments, paired with BM25-mined hard negatives and programmatically verified for exact source offsets and zero leakage).",
        f"- **Total Pairs:** `{validation_summary['total_pairs']}` (`{validation_summary['positive_pairs']}` positive, `{validation_summary['hard_negative_pairs']}` hard negative, `{validation_summary['easy_negative_pairs']}` easy negative)",
        f"- **Questions:** `{validation_summary['distinct_questions']}` (`{validation_summary['train_questions']}` train / `{validation_summary['validation_questions']}` held-out validation)",
        f"- **Train Case Families (`{len(validation_summary['train_positive_case_families'])}`):** {', '.join(validation_summary['train_positive_case_families'])}",
        f"- **Validation Case Families (`{len(validation_summary['validation_positive_case_families'])}`):** {', '.join(validation_summary['validation_positive_case_families'])}",
        "",
        "| Pair ID | QID | Split | Label | Type | Document / Offsets | Passage Snippet | Rationale |",
        "| :--- | :--- | :--- | :---: | :--- | :--- | :--- | :--- |",
    ]
    for r in rows:
        snip = r.exact_passage.replace("\n", " ").replace("|", "/")[:140]
        rat = r.rationale.replace("\n", " ").replace("|", "/")
        lines.append(
            f"| {r.pair_id} | {r.question_id} | {r.split_role} | {r.label} | {r.negative_type} | "
            f"`{r.document_id}` [{r.offset_start}:{r.offset_end}] | {snip}... | {rat} |"
        )
    review_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "pairs_jsonl": pairs_path,
        "train_manifest": train_manifest_path,
        "val_manifest": val_manifest_path,
        "review_markdown": review_path,
    }
