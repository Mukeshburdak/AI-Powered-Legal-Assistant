"""Comprehensive pytest suite for Task 3: Reranker Dataset, Ablation, Leakage & Evaluation."""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vaidh.config import get_settings
from vaidh.evaluation import load_jsonl, score_query_document_level, score_query_passage_level
from vaidh.reranker import (
    ANNOTATION_PROVENANCE,
    CrossEncoderReranker,
    load_fixed_hybrid_pools,
    validate_reranker_dataset,
)
from vaidh.retrieval import RetrievalResult


@pytest.fixture(scope="module")
def settings():
    return get_settings(PROJECT_ROOT)


@pytest.fixture(scope="module")
def relevance_rows(settings):
    path = settings.paths.annotations_dir / "task3_relevance_pairs.jsonl"
    assert path.exists(), "Run scripts/run_task3.py first to generate Task 3 annotations."
    return load_jsonl(path)


# ---------------------------------------------------------------------------
# 1. Annotation Schema, Offsets, Positive/Hard-Negative & Minimum Counts
# ---------------------------------------------------------------------------
def test_annotation_schema_offsets_and_counts(settings, relevance_rows):
    summary = validate_reranker_dataset(relevance_rows, settings)
    assert summary["valid"] is True
    assert summary["total_pairs"] >= 60
    assert summary["distinct_questions"] >= 10
    assert len(summary["train_positive_case_families"]) >= 5
    assert summary["validation_questions"] >= 3
    assert len(summary["validation_positive_case_families"]) >= 2
    assert summary["positive_pairs"] >= 20
    assert summary["hard_negative_pairs"] >= 20
    assert summary["annotation_provenance"] == ANNOTATION_PROVENANCE

    required_keys = {
        "pair_id", "question_id", "split_role", "question", "document_id",
        "case_family_id", "chunk_id", "offset_start", "offset_end",
        "exact_passage", "label", "negative_type", "rationale", "annotation_provenance",
    }
    for row in relevance_rows:
        assert required_keys.issubset(row.keys())
        assert len(row["rationale"].strip()) >= 15


# ---------------------------------------------------------------------------
# 2. Train/Validation Family Separation & Q01-Q10 Exclusion (Zero Leakage)
# ---------------------------------------------------------------------------
def test_train_val_family_separation_and_public_exclusion(settings, relevance_rows):
    train_manifest = json.loads((settings.paths.annotations_dir / "task3_train_manifest.json").read_text(encoding="utf-8"))
    val_manifest = json.loads((settings.paths.annotations_dir / "task3_val_manifest.json").read_text(encoding="utf-8"))

    train_fams = set(train_manifest["positive_case_families"])
    val_fams = set(val_manifest["positive_case_families"])
    assert len(train_fams & val_fams) == 0
    assert set(train_manifest["question_ids"]).isdisjoint(set(val_manifest["question_ids"]))

    splits_map = {
        r["document_id"]: r["split"]
        for r in load_jsonl(settings.paths.splits_path)
    }
    ref_docs = {
        p["document_id"]
        for row in load_jsonl(settings.paths.retrieval_references_path)
        for p in row["relevant_passages"]
    }
    public_qs = {q["question"].strip().lower() for q in load_jsonl(settings.paths.retrieval_queries_path)}

    for r in relevance_rows:
        assert splits_map[r["document_id"]] == "train"
        assert r["document_id"] not in ref_docs
        assert r["question"].strip().lower() not in public_qs


# ---------------------------------------------------------------------------
# 3. Fixed Candidate Pool Identity Across All Rerankers
# ---------------------------------------------------------------------------
def test_fixed_candidate_pool_identity_across_rerankers(settings):
    pool_path = settings.paths.workspace_eval_dir / "task3_fixed_candidate_pools.jsonl"
    preds_path = settings.paths.workspace_eval_dir / "task3_predictions.jsonl"
    assert pool_path.exists() and preds_path.exists()

    pools = load_fixed_hybrid_pools(pool_path)
    assert len(pools) == 10
    for qid, cands in pools.items():
        assert 1 <= len(cands) <= 20

    preds = load_jsonl(preds_path)
    by_method_q: dict[tuple[str, str], list[str]] = {}
    for row in preds:
        by_method_q.setdefault((row["method"], row["query_id"]), []).append(row["chunk_id"])

    methods = (
        "hybrid_baseline",
        "pretrained_cross_encoder",
        "finetuned_with_hard_negatives",
        "finetuned_without_hard_negatives",
    )
    for qid, cands in pools.items():
        expected_ids = sorted(c.chunk_id for c in cands)
        for m in methods:
            assert sorted(by_method_q[(m, qid)]) == expected_ids


# ---------------------------------------------------------------------------
# 4. Frozen Checkpoint Loading & Deterministic Inference
# ---------------------------------------------------------------------------
def test_frozen_checkpoint_loading_and_deterministic_inference(settings):
    ckpt_with_hn = settings.paths.models_dir / "reranker_with_hard_neg"
    ckpt_without_hn = settings.paths.models_dir / "reranker_without_hard_neg"
    assert (ckpt_with_hn / "training_metadata.json").exists()
    assert (ckpt_without_hn / "training_metadata.json").exists()

    pools = load_fixed_hybrid_pools(settings.paths.workspace_eval_dir / "task3_fixed_candidate_pools.jsonl")
    q01_pool = pools["Q01"][:6]
    query = "What limit does Section 74 place on compensation for a contractual penalty?"

    reranker = CrossEncoderReranker(ckpt_with_hn, method_label="finetuned_with_hard_negatives")
    run1 = reranker.rerank(query, q01_pool)
    run2 = reranker.rerank(query, q01_pool)
    reranker.unload()

    assert [r.chunk_id for r in run1] == [r.chunk_id for r in run2]
    assert [r.score for r in run1] == [r.score for r in run2]
    assert [r.rank for r in run1] == list(range(1, len(q01_pool) + 1))


# ---------------------------------------------------------------------------
# 5. Recall@5 and MRR@5 Calculations & Task 3 Report Integrity
# ---------------------------------------------------------------------------
def test_recall_and_mrr_calculations_and_report_outputs(settings):
    def _dummy(doc_id: str, rank: int, start: int = 0, end: int = 300) -> RetrievalResult:
        return RetrievalResult(
            chunk_id=f"{doc_id}__c{rank}",
            document_id=doc_id,
            case_family_id="fam",
            document_type="judgment",
            title="t",
            court="Supreme Court of India",
            decision_date="2000-01-01",
            language="en",
            split="public_eval",
            offset_start=start,
            offset_end=end,
            text="x" * (end - start),
            text_sha256="sha1",
            page_numbers=[],
            score=1.0 / rank,
            method="test",
            rank=rank,
        )

    # Doc A relevant at rank 2 (first 5 deduped docs: X, B, Y, C, Z -> B, C relevant of A,B,C)
    results = [_dummy("X", 1), _dummy("B", 2), _dummy("B", 3), _dummy("Y", 4), _dummy("C", 5), _dummy("Z", 6), _dummy("A", 7)]
    refs = [
        {"document_id": "A", "text_sha256": "sha1", "offset_start": 0, "offset_end": 200},
        {"document_id": "B", "text_sha256": "sha1", "offset_start": 0, "offset_end": 200},
        {"document_id": "C", "text_sha256": "sha1", "offset_start": 0, "offset_end": 200},
    ]
    doc_scores = score_query_document_level(results, refs, k=5)
    assert doc_scores["recall@5"] == round(2 / 3, 6)
    assert doc_scores["mrr@5"] == 0.5

    pass_scores = score_query_passage_level(results, refs, k=5)
    assert pass_scores["matched_reference_count"] == 2
    assert pass_scores["recall@5"] == round(2 / 3, 6)
    assert pass_scores["mrr@5"] == 0.5

    report_path = settings.paths.workspace_eval_dir / "task3_report.json"
    metrics_path = settings.paths.workspace_eval_dir / "task3_metrics.json"
    ablation_path = settings.paths.workspace_eval_dir / "task3_training_and_ablation.json"
    assert report_path.exists() and metrics_path.exists() and ablation_path.exists()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert set(report["aggregate_public_eval_metrics"].keys()) == {
        "hybrid_baseline",
        "pretrained_cross_encoder",
        "finetuned_with_hard_negatives",
        "finetuned_without_hard_negatives",
    }
