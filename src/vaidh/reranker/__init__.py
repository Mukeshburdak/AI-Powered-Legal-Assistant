"""Task 3 passage relevance dataset, training, ablation, and reranking."""

from vaidh.reranker.dataset import (
    ANNOTATION_PROVENANCE,
    CURATED_QUESTION_SPECS,
    CuratedQuestionSpec,
    RelevancePairRow,
    build_reranker_dataset,
    save_reranker_dataset_artifacts,
    validate_reranker_dataset,
)
from vaidh.reranker.model import (
    DEFAULT_CROSS_ENCODER_MODEL,
    CrossEncoderReranker,
    RerankerTrainConfig,
    compute_grouped_mrr_at_k,
    set_deterministic_seed,
    train_cross_encoder_reranker,
)
from vaidh.reranker.pipeline import (
    build_fixed_hybrid_pools,
    load_fixed_hybrid_pools,
    run_task3_pipeline,
)

__all__ = [
    "ANNOTATION_PROVENANCE",
    "CURATED_QUESTION_SPECS",
    "CrossEncoderReranker",
    "CuratedQuestionSpec",
    "DEFAULT_CROSS_ENCODER_MODEL",
    "RelevancePairRow",
    "RerankerTrainConfig",
    "build_fixed_hybrid_pools",
    "build_reranker_dataset",
    "compute_grouped_mrr_at_k",
    "load_fixed_hybrid_pools",
    "run_task3_pipeline",
    "save_reranker_dataset_artifacts",
    "set_deterministic_seed",
    "train_cross_encoder_reranker",
    "validate_reranker_dataset",
]
