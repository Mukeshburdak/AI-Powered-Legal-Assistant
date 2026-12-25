"""Dynamic client document comparison and claim verification."""

from vaidh.verification.claim_checker import ClaimVerificationResult, ClaimVerifier, evaluate_claim_checks
from vaidh.verification.comparator import (
    ExtractedFieldEvidence,
    compare_client_a_documents,
    extract_payment_fields_from_text,
    save_client_comparison_artifacts,
)
from vaidh.verification.failure_sim import FailureSimulationRecord, run_controlled_failure_simulations
from vaidh.verification.matter_search import MatterScopedService

__all__ = [
    "ClaimVerificationResult",
    "ClaimVerifier",
    "ExtractedFieldEvidence",
    "FailureSimulationRecord",
    "MatterScopedService",
    "compare_client_a_documents",
    "evaluate_claim_checks",
    "extract_payment_fields_from_text",
    "run_controlled_failure_simulations",
    "save_client_comparison_artifacts",
]
