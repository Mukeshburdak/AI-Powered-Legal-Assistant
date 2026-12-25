"""Task 3 orchestration: dataset build, ablation, frozen training, and fixed-pool evaluation."""

from __future__ import annotations

import json
import logging
import pathlib
import time
from typing import Any

import psutil

from vaidh.config.settings import VaidhSettings
from vaidh.evaluation import evaluate_retrieval_method, load_jsonl
from vaidh.reranker.dataset import (
    build_reranker_dataset,
    save_reranker_dataset_artifacts,
    validate_reranker_dataset,
)
from vaidh.reranker.model import (
    CrossEncoderReranker,
    RerankerTrainConfig,
    compute_grouped_mrr_at_k,
    train_cross_encoder_reranker,
)
from vaidh.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RetrievalResult,
    SearchFilters,
    derive_question_from_extracted_json,
)

logger = logging.getLogger("vaidh.reranker.pipeline")


def _row_to_retrieval_result(row: dict[str, Any]) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=row["chunk_id"],
        document_id=row["document_id"],
        case_family_id=row["case_family_id"],
        document_type=row["document_type"],
        title=row.get("title", ""),
        court=row.get("court"),
        decision_date=row.get("decision_date"),
        language=row.get("language", "en"),
        split=row.get("split", "unknown"),
        offset_start=int(row["offset_start"]),
        offset_end=int(row["offset_end"]),
        text=row["text"],
        text_sha256=row["text_sha256"],
        page_numbers=list(row.get("page_numbers", [])),
        score=float(row["score"]),
        method=row["method"],
        rank=int(row["rank"]),
        metadata=dict(row.get("metadata", {})),
    )


def build_fixed_hybrid_pools(
    settings: VaidhSettings,
    max_candidates: int = 20,
) -> tuple[list[dict[str, Any]], dict[str, list[RetrievalResult]], pathlib.Path]:
    """Generate and persist one fixed <=20-candidate Hybrid pool per Q01-Q10 before reranking."""
    bm25 = BM25Retriever.load(settings.paths.indexes_dir / "bm25_index.pkl")
    dense = DenseRetriever.load(
        settings.paths.indexes_dir,
        config=settings.retrieval,
        cache_dir=settings.paths.models_dir / "hf",
    )
    hybrid = HybridRetriever(bm25, dense, config=settings.retrieval)

    raw_queries = load_jsonl(settings.paths.retrieval_queries_path)
    derived_q10 = derive_question_from_extracted_json(settings.paths.extracted_dir / "matter-a-petition_v1.json")

    eval_queries: list[dict[str, Any]] = []
    pools_by_qid: dict[str, list[RetrievalResult]] = {}

    pool_path = settings.paths.workspace_eval_dir / "task3_fixed_candidate_pools.jsonl"
    pool_path.parent.mkdir(parents=True, exist_ok=True)

    with pool_path.open("w", encoding="utf-8") as handle:
        for q in raw_queries:
            q_copy = dict(q)
            if q_copy["input_type"] == "petition":
                q_copy["supplied_prompt"] = q_copy["question"]
                q_copy["question"] = derived_q10
            eval_queries.append(q_copy)

            qid = q_copy["query_id"]
            filters = SearchFilters.from_query_row(q_copy)
            # Keep candidate_pool_k >= 40 internally, return up to max_candidates=20 fixed candidates
            pool = hybrid.search(query=q_copy["question"], top_k=max_candidates, filters=filters)
            pools_by_qid[qid] = pool
            for cand in pool:
                handle.write(
                    json.dumps({"query_id": qid, "question": q_copy["question"], **cand.to_dict()}, ensure_ascii=False)
                    + "\n"
                )

    dense.unload_model()
    return eval_queries, pools_by_qid, pool_path


def load_fixed_hybrid_pools(pool_path: pathlib.Path) -> dict[str, list[RetrievalResult]]:
    """Reload previously frozen Q01-Q10 candidate pools."""
    pools: dict[str, list[RetrievalResult]] = {}
    for row in load_jsonl(pool_path):
        qid = row["query_id"]
        pools.setdefault(qid, []).append(_row_to_retrieval_result(row))
    for qid in pools:
        pools[qid].sort(key=lambda r: r.rank)
    return pools


def run_task3_pipeline(settings: VaidhSettings) -> dict[str, Any]:
    """Execute full Task 3 workflow: dataset -> val ablation -> frozen train -> fixed-pool eval."""
    settings.paths.ensure_workspace_dirs()
    t_total = time.perf_counter()
    proc = psutil.Process()
    hf_cache = settings.paths.models_dir / "hf"

    # 1. Build and validate >= 60 checked pairs (80 pairs, 20 questions, 10 train-split case families)
    rows = build_reranker_dataset(settings)
    dataset_validation = validate_reranker_dataset(rows, settings)
    dataset_paths = save_reranker_dataset_artifacts(rows, dataset_validation, settings)

    all_dicts = [r.to_dict() for r in rows]
    train_all = [r for r in all_dicts if r["split_role"] == "train"]
    val_all = [r for r in all_dicts if r["split_role"] == "validation"]

    # Ablation Choice: Training with hard negatives vs without hard negatives (all else fixed)
    train_with_hn = list(train_all)
    train_without_hn = [r for r in train_all if r["negative_type"] != "hard_negative"]

    # Held-out validation evaluation includes pretrained zero-shot + both ablation models
    cfg = RerankerTrainConfig()

    # Pretrained zero-shot validation MRR@5
    pretrained_reranker = CrossEncoderReranker(
        cfg.base_model_name,
        method_label="pretrained_cross_encoder",
        max_length=cfg.max_length,
        cache_dir=hf_cache,
    )
    val_pairs_tups = [(r["question"], r["exact_passage"]) for r in val_all]
    pretrained_val_scores = pretrained_reranker.score_pairs(val_pairs_tups)
    pretrained_val_mrr5 = compute_grouped_mrr_at_k(val_all, pretrained_val_scores, k=5)
    pretrained_reranker.unload()

    # Train ablation runs on train split only, select on validation MRR@5
    val_run_with_hn = train_cross_encoder_reranker(
        train_rows=train_with_hn,
        config=cfg,
        output_dir=settings.paths.models_dir / "ablation_val_with_hard_neg",
        cache_dir=hf_cache,
        val_rows=val_all,
    )
    val_run_without_hn = train_cross_encoder_reranker(
        train_rows=train_without_hn,
        config=cfg,
        output_dir=settings.paths.models_dir / "ablation_val_without_hard_neg",
        cache_dir=hf_cache,
        val_rows=val_all,
    )

    mrr_val_with_hn = float(val_run_with_hn["final_val_mrr@5"])
    mrr_val_without_hn = float(val_run_without_hn["final_val_mrr@5"])
    if mrr_val_with_hn >= mrr_val_without_hn:
        preferred_config_name = "finetuned_with_hard_negatives"
        selection_reason = (
            f"Selected 'with_hard_negatives' on held-out validation MRR@5 "
            f"({mrr_val_with_hn:.4f} >= {mrr_val_without_hn:.4f}; pretrained zero-shot={pretrained_val_mrr5:.4f})."
        )
    else:
        preferred_config_name = "finetuned_without_hard_negatives"
        selection_reason = (
            f"Selected 'without_hard_negatives' on held-out validation MRR@5 "
            f"({mrr_val_without_hn:.4f} > {mrr_val_with_hn:.4f}; pretrained zero-shot={pretrained_val_mrr5:.4f})."
        )

    # 2. Retrain both ablation configurations on ALL created pairs (train+val, strictly excluding Q01-Q10)
    #    and freeze both checkpoints before public evaluation.
    full_with_hn = list(all_dicts)
    full_without_hn = [r for r in all_dicts if r["negative_type"] != "hard_negative"]

    frozen_with_hn_dir = settings.paths.models_dir / "reranker_with_hard_neg"
    frozen_without_hn_dir = settings.paths.models_dir / "reranker_without_hard_neg"

    final_train_with_hn = train_cross_encoder_reranker(
        train_rows=full_with_hn,
        config=cfg,
        output_dir=frozen_with_hn_dir,
        cache_dir=hf_cache,
        val_rows=None,
    )
    final_train_without_hn = train_cross_encoder_reranker(
        train_rows=full_without_hn,
        config=cfg,
        output_dir=frozen_without_hn_dir,
        cache_dir=hf_cache,
        val_rows=None,
    )

    ablation_log = {
        "ablation_variable": "Inclusion vs exclusion of BM25-mined hard negatives during fine-tuning (all hyperparameters/seed fixed)",
        "validation_pair_count": len(val_all),
        "validation_results": {
            "pretrained_zero_shot_mrr@5": pretrained_val_mrr5,
            "with_hard_negatives": val_run_with_hn,
            "without_hard_negatives": val_run_without_hn,
        },
        "preferred_configuration": preferred_config_name,
        "selection_reason": selection_reason,
        "frozen_final_training": {
            "with_hard_negatives": final_train_with_hn,
            "without_hard_negatives": final_train_without_hn,
        },
    }
    ablation_path = settings.paths.workspace_eval_dir / "task3_training_and_ablation.json"
    ablation_path.write_text(json.dumps(ablation_log, indent=2), encoding="utf-8")

    # 3. Generate one fixed Hybrid candidate pool (<=20 passages) per Q01-Q10
    eval_queries, pools_by_qid, pool_path = build_fixed_hybrid_pools(settings, max_candidates=20)
    raw_refs = load_jsonl(settings.paths.retrieval_references_path)
    refs_by_qid = {r["query_id"]: r["relevant_passages"] for r in raw_refs}

    # 4. Score identical candidate pools across Original Hybrid, Pretrained Baseline, and both Frozen Fine-Tuned Models
    rerankers: dict[str, CrossEncoderReranker] = {
        "pretrained_cross_encoder": CrossEncoderReranker(
            cfg.base_model_name,
            method_label="pretrained_cross_encoder",
            max_length=cfg.max_length,
            cache_dir=hf_cache,
        ),
        "finetuned_with_hard_negatives": CrossEncoderReranker(
            frozen_with_hn_dir,
            method_label="finetuned_with_hard_negatives",
            max_length=cfg.max_length,
        ),
        "finetuned_without_hard_negatives": CrossEncoderReranker(
            frozen_without_hn_dir,
            method_label="finetuned_without_hard_negatives",
            max_length=cfg.max_length,
        ),
    }

    results_by_method: dict[str, dict[str, list[RetrievalResult]]] = {
        "hybrid_baseline": {qid: list(pool) for qid, pool in pools_by_qid.items()}
    }
    inference_timings_sec: dict[str, float] = {}

    preds_path = settings.paths.workspace_eval_dir / "task3_predictions.jsonl"
    with preds_path.open("w", encoding="utf-8") as pred_handle:
        # Write Hybrid baseline top-20 order first
        for q in eval_queries:
            qid = q["query_id"]
            for hit in results_by_method["hybrid_baseline"][qid]:
                pred_handle.write(
                    json.dumps(
                        {
                            "query_id": qid,
                            "method": "hybrid_baseline",
                            "rank": hit.rank,
                            "score": hit.score,
                            "chunk_id": hit.chunk_id,
                            "document_id": hit.document_id,
                            "offset_start": hit.offset_start,
                            "offset_end": hit.offset_end,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        # Evaluate each reranker on the exact same pool
        for method_name, reranker in rerankers.items():
            t_inf = time.perf_counter()
            results_by_method[method_name] = {}
            for q in eval_queries:
                qid = q["query_id"]
                reranked = reranker.rerank(q["question"], pools_by_qid[qid])
                results_by_method[method_name][qid] = reranked
                for hit in reranked:
                    pred_handle.write(
                        json.dumps(
                            {
                                "query_id": qid,
                                "method": method_name,
                                "rank": hit.rank,
                                "score": hit.score,
                                "chunk_id": hit.chunk_id,
                                "document_id": hit.document_id,
                                "offset_start": hit.offset_start,
                                "offset_end": hit.offset_end,
                                "original_hybrid_rank": hit.metadata.get("original_hybrid_rank"),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            inference_timings_sec[method_name] = round(time.perf_counter() - t_inf, 4)
            reranker.unload()

    # 5. Compute Recall@5 and MRR@5 (both Document-level and Passage-level, identical Task 2 rules)
    method_order = [
        "hybrid_baseline",
        "pretrained_cross_encoder",
        "finetuned_with_hard_negatives",
        "finetuned_without_hard_negatives",
    ]
    eval_by_method: dict[str, Any] = {}
    per_query_comparison: dict[str, Any] = {
        q["query_id"]: {
            "question": q["question"],
            "candidate_pool_size": len(pools_by_qid[q["query_id"]]),
            "methods": {},
        }
        for q in eval_queries
    }

    for m_name in method_order:
        ev = evaluate_retrieval_method(
            method_name=m_name,
            queries=eval_queries,
            results_by_qid=results_by_method[m_name],
            references_by_qid=refs_by_qid,
            k=5,
        )
        eval_by_method[m_name] = ev
        for pq in ev["per_query"]:
            qid = pq["query_id"]
            per_query_comparison[qid]["methods"][m_name] = {
                "document_level": pq["document_level"],
                "passage_level": pq["passage_level"],
            }

    metrics_payload = {
        "candidate_pool_policy": {
            "generator": "Task 2 HybridRetriever (BM25 + Dense RRF)",
            "max_candidates_per_query": 20,
            "pool_sizes": {qid: len(pool) for qid, pool in pools_by_qid.items()},
            "pool_file": str(pool_path),
        },
        "evaluation_definitions": {
            "document_level": "Match document_id, deduplicated before taking top-5.",
            "passage_level": "Same document_id and sha256, overlap >= min(100 chars, 20% of reference span), counted once per reference.",
        },
        "aggregate_metrics": {m: eval_by_method[m]["aggregate"] for m in method_order},
        "per_query_metrics": per_query_comparison,
        "inference_timings_sec": inference_timings_sec,
    }
    metrics_path = settings.paths.workspace_eval_dir / "task3_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    total_runtime_sec = round(time.perf_counter() - t_total, 3)
    rss_mib = round(proc.memory_info().rss / (1024 ** 2), 2)

    report = {
        "dataset_summary": dataset_validation,
        "dataset_artifacts": {k: str(v) for k, v in dataset_paths.items()},
        "ablation_summary": {
            "base_model": cfg.base_model_name,
            "seed": cfg.seed,
            "epochs": cfg.epochs,
            "learning_rate": cfg.learning_rate,
            "validation_pretrained_mrr@5": pretrained_val_mrr5,
            "validation_with_hard_negatives_mrr@5": mrr_val_with_hn,
            "validation_without_hard_negatives_mrr@5": mrr_val_without_hn,
            "preferred_configuration": preferred_config_name,
            "selection_reason": selection_reason,
            "frozen_checkpoints": {
                "with_hard_negatives": {
                    "dir": str(frozen_with_hn_dir),
                    "final_train_loss": final_train_with_hn["final_train_loss"],
                    "duration_sec": final_train_with_hn["duration_sec"],
                    "sha256": final_train_with_hn["checkpoint_sha256"],
                },
                "without_hard_negatives": {
                    "dir": str(frozen_without_hn_dir),
                    "final_train_loss": final_train_without_hn["final_train_loss"],
                    "duration_sec": final_train_without_hn["duration_sec"],
                    "sha256": final_train_without_hn["checkpoint_sha256"],
                },
            },
        },
        "candidate_pool_sizes": metrics_payload["candidate_pool_policy"]["pool_sizes"],
        "aggregate_public_eval_metrics": metrics_payload["aggregate_metrics"],
        "inference_timings_sec": inference_timings_sec,
        "total_runtime_sec": total_runtime_sec,
        "process_rss_mib": rss_mib,
        "artifacts": {
            "training_and_ablation_log": str(ablation_path),
            "fixed_candidate_pools": str(pool_path),
            "predictions_jsonl": str(preds_path),
            "metrics_json": str(metrics_path),
        },
    }
    report_path = settings.paths.workspace_eval_dir / "task3_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved Task 3 report to %s", report_path)
    return report
